# Adapted from Temporal Straightening (Wang, Bounou, Zhou, Balestriero, Rudner, LeCun, Ren;
# arXiv:2603.12231; https://github.com/agentic-learning-ai-lab/temporal-straightening:
# models/dino.py, models/proprio.py, models/visual_world_model.py), MIT licence,
# Copyright (c) 2025 gaoyuezhou; itself adapted from DINO-WM
# (https://github.com/gaoyuezhou/dino_wm).
# Changes: the model is DINO-WM (jepath/methods/dino_wm.py) plus the parts below; the backbone
# freezes itself; the three upstream optimizers are one AdamW with three parameter groups; the
# per-token curvature, VCReg, the decoder and every option the paper's runs did not use are
# removed.
"""Temporal Straightening (TS), the baseline of the TS rows (Wang et al., 2026).

TS is DINO-WM (:mod:`jepath.methods.dino_wm`) with four changes to the model:

* a convolutional **projector** maps the frozen DINOv2 tokens to 8 channels: on the 14 x 14 token
  grid, a 3 x 3 convolution to 192 channels, LayerNorm, ReLU, a 3 x 3 convolution to 8 channels,
  LayerNorm. A token is then 8 + 10 + 10 = 28 channels wide (DINO-WM: 404);
* the pose and action embeddings end with a LayerNorm;
* an **aggregation head** pools each frame into one 128-dimensional vector (its 196 x 8 tokens
  flattened, an MLP 1568 -> 512 -> 512 -> 128, LayerNorm). It is read only by the loss;
* the loss adds a **curvature** term to DINO-WM's prediction loss. Along the 4 pooled frames of a
  clip, ``v1 = p[t] - p[t - 1]`` and ``v2 = p[t + 1] - p[t]`` give two pairs of consecutive steps;
  the term is the mean of ``1 - cos(v1, v2)`` over the pairs of the batch whose two steps are both
  longer than 1e-6 (zero when no step moves: idle agents give static clips) and is weighted 0.1.
  Its gradient reaches the aggregation head and the projector only.

It trains on 95% of the training episodes (the other 5% validate) and z-scores the poses with
their statistics (``configs/methods/ts.yaml``). On a CUDA device, training follows the paper's
recipe: bf16 autocast for the networks (encoder with projector, predictor, embeddings), float32
for the aggregation head and the curvature; on a CPU it is float32 throughout. Planning is
float32 and identical to DINO-WM's: 3 context frames with their true poses, the image cost on
the last imagined frame, with goal tokens (196 x 8) from the checkpoint's own projector.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn

from jepath.methods.dino_wm import ConvEmbedding, DinoWM
from jepath.optim import build_optimizer

#: Steps of the pooled trajectory not longer than this are left out of the curvature.
STATIC_STEP = 1e-6
#: ``eps`` of the cosine similarity in the curvature.
COSINE_EPS = 1e-6


class ChannelProjector(nn.Module):
    """Trained head on the backbone tokens: ``(B, P, D)`` -> ``(B, P, out_dim)``.

    The ``P`` tokens are laid out on their square grid; two 3 x 3 convolutions (padding 1), each
    followed by a LayerNorm over the channels, with a ReLU between them. Parameter names follow
    the upstream implementation.
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.conv_layers = nn.ModuleList(
            [
                nn.Conv2d(in_dim, hidden_dim, kernel_size=3, stride=1, padding=1),
                nn.Conv2d(hidden_dim, out_dim, kernel_size=3, stride=1, padding=1),
            ]
        )
        self.layer_norm_layers = nn.ModuleList([nn.LayerNorm(hidden_dim), nn.LayerNorm(out_dim)])

    def forward(self, tokens: Tensor) -> Tensor:
        side = math.isqrt(tokens.shape[1])
        x = rearrange(tokens, "b (h w) d -> b d h w", h=side).contiguous()
        for i, (conv, norm) in enumerate(zip(self.conv_layers, self.layer_norm_layers)):
            # The LayerNorm runs on a channel-last view and the next convolution reads the result
            # in that memory layout, as upstream: another layout selects another kernel.
            x = rearrange(norm(rearrange(conv(x), "b d h w -> b h w d")), "b h w d -> b d h w")
            if i == 0:
                x = torch.relu(x)
        return rearrange(x, "b d h w -> b (h w) d")


class AggregationHead(nn.Module):
    """One vector per frame for the curvature: ``(B, P, D)`` tokens -> ``(B, out_dim)``.

    The tokens are flattened token after token (index ``p * D + d``), then an MLP with two ReLU
    hidden layers and a LayerNorm.
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, tokens: Tensor) -> Tensor:
        return self.norm(self.mlp(rearrange(tokens, "b p d -> b (p d)")))


class NormedConvEmbedding(ConvEmbedding):
    """DINO-WM's embedding followed by a LayerNorm: ``(B, T, C) -> (B, T, E)``."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(super().forward(x))


class TemporalStraightening(DinoWM):
    """The TS world model (``method: ts``); see the module docstring.

    Built from the same configuration keys as :class:`DinoWM`, plus ``model.projector``
    (``hidden_dim``, ``out_dim``), ``model.aggregation_head`` (``hidden_dim``, ``out_dim``),
    ``loss.curvature_weight`` and ``optim.head_lr`` / ``optim.head_weight_decay``.
    """

    name = "ts"
    provides = frozenset({"latents"})
    #: The paper's recipe trains the networks under bf16 autocast on a CUDA device.
    bf16_autocast = True

    def __init__(self, cfg: Mapping[str, Any], stats: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(cfg, stats)
        model = cfg["model"]
        self.projector = ChannelProjector(
            self.encoder.embed_dim, int(model["projector"]["hidden_dim"]), self.visual_dim
        )
        head = model["aggregation_head"]
        self.agg_head = AggregationHead(
            self.encoder.num_patches * self.visual_dim,
            int(head["hidden_dim"]),
            int(head["out_dim"]),
        )
        self.curvature_weight = float(cfg["loss"]["curvature_weight"])

    def visual_token_dim(self) -> int:
        """Channels of the projector's output (8)."""
        return int(self.cfg["model"]["projector"]["out_dim"])

    def make_embedding(self, in_dim: int, out_dim: int) -> nn.Module:
        return NormedConvEmbedding(in_dim, out_dim)

    def encode_visual(self, frames: Tensor) -> Tensor:
        """``(B, 3, S, S)`` transformed frames -> ``(B, N, visual_dim)``: backbone, projector."""
        return self.projector(super().encode_visual(frames))

    # ------------------------------------------------------------------ training
    def curvature(self, visual: Tensor) -> Tensor:
        """Curvature of the pooled trajectories of ``(B, T, N, visual_dim)`` tokens, ``T >= 3``.

        Mean of ``1 - cos`` between consecutive steps of the pooled frames, over the step pairs
        whose two steps are longer than :data:`STATIC_STEP`; a zero connected to the graph when
        there is none (a mean over nothing would be NaN).
        """
        batch = visual.shape[0]
        pooled = self.agg_head(rearrange(visual, "b t n d -> (b t) n d"))
        pooled = rearrange(pooled, "(b t) e -> b t e", b=batch)
        v1 = pooled[:, 1:-1] - pooled[:, :-2]
        v2 = pooled[:, 2:] - pooled[:, 1:-1]
        bend = 1.0 - F.cosine_similarity(v1, v2, dim=-1, eps=COSINE_EPS)
        moving = (v1.norm(dim=-1) > STATIC_STEP) & (v2.norm(dim=-1) > STATIC_STEP)
        bend = bend[moving]
        if bend.numel() == 0:
            return (v1.sum() + v2.sum()) * 0.0
        return bend.mean()

    def training_step(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        """DINO-WM's prediction loss plus ``curvature_weight`` x the curvature of the clip.

        The paper's runs computed each network (encoder with projector, predictor, embeddings) under
        CUDA bf16 autocast and everything else in float32. One autocast region over the prediction
        loss computes the same thing: each network ends with a LayerNorm, which CUDA autocast runs
        in float32, and every other operation of the region takes float32 inputs and stays in
        float32. The aggregation head and the curvature run after it, in float32. CPU autocast
        keeps LayerNorm in bf16, so on a CPU the model trains in float32.
        """
        bf16 = self.bf16_autocast and self.device.type == "cuda"
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            z = self.encode_window(batch)
            loss_prediction, logs = self.prediction_loss(z)
        curvature = self.curvature(z[..., : self.visual_dim])
        loss = loss_prediction + curvature * self.curvature_weight
        return loss, {
            **logs,
            "loss_prediction": loss_prediction.detach(),
            "curvature": curvature.detach(),
        }

    def configure_optimizers(self, cfg: Mapping[str, Any]) -> list[torch.optim.Optimizer]:
        """One AdamW, three groups: the predictor; the action and pose embeddings; the projector and
        the aggregation head at ``optim.head_lr`` and ``optim.head_weight_decay``.

        AdamW updates every tensor on its own, so the groups give each tensor the update of the
        three optimizers of the original code (the heads': Adam, i.e. AdamW without weight decay).
        """
        optim = cfg["optim"]
        groups = [
            {"params": list(self.predictor.parameters())},
            {"params": [*self.action_encoder.parameters(), *self.proprio_encoder.parameters()]},
            {
                "params": [*self.projector.parameters(), *self.agg_head.parameters()],
                "lr": float(optim["head_lr"]),
                "weight_decay": float(optim["head_weight_decay"]),
            },
        ]
        return [build_optimizer(groups, optim)]
