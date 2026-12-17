# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the LICENSE file in this directory
# (Creative Commons Attribution-NonCommercial 4.0 International).
# --------------------------------------------------------
# From facebookresearch/nwm (https://github.com/facebookresearch/nwm, commit 3f6cd8e), models.py.
# References:
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------
# Modified by the JEPath authors: the continuous (dx, dy, dyaw) action embedder is replaced by
# the discrete action embedder of jepath.nn.action_embed; the CDiT-M/2 size is added; the other
# sizes but CDiT-Ti/2 and unused helpers are removed. Attribute names, construction order and
# initialisation are upstream's, so state dicts and same-seed initialisations are
# interchangeable with it.
"""Conditional Diffusion Transformer (CDiT) of the Navigation World Model (NWM).

The denoiser predicts the noise (and the interpolation of its variance) of the latent of the
next frame, given the latents of the ``context_size`` previous frames, the diffusion timestep,
the action and the time elapsed between the last context frame and the generated one.
"""

from __future__ import annotations

import math

import torch
from timm.models.vision_transformer import Attention, Mlp, PatchEmbed
from torch import Tensor, nn

from jepath.nn.action_embed import DiscreteActionEmbedder


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: Tensor, dim: int, max_period: int = 10000) -> Tensor:
        """Sinusoidal embeddings ``(N, dim)`` of ``N`` (possibly fractional) timesteps.

        From https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py.
        """
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t.float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: Tensor) -> Tensor:
        return self.mlp(self.timestep_embedding(t, self.frequency_embedding_size))


class CDiTBlock(nn.Module):
    """A DiT block with adaLN-Zero conditioning and cross-attention on the context frames."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm_cond = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.cttn = nn.MultiheadAttention(
            hidden_size, num_heads=num_heads, add_bias_kv=True, bias=True, batch_first=True
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 11 * hidden_size, bias=True)
        )
        self.norm3 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(
            in_features=hidden_size,
            hidden_features=int(hidden_size * mlp_ratio),
            act_layer=lambda: nn.GELU(approximate="tanh"),
            drop=0,
        )

    def forward(self, x: Tensor, c: Tensor, x_cond: Tensor) -> Tensor:
        (
            shift_msa, scale_msa, gate_msa,
            shift_ca_xcond, scale_ca_xcond, shift_ca_x, scale_ca_x, gate_ca_x,
            shift_mlp, scale_mlp, gate_mlp,
        ) = self.adaLN_modulation(c).chunk(11, dim=1)  # fmt: skip
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x_cond_norm = modulate(self.norm_cond(x_cond), shift_ca_xcond, scale_ca_xcond)
        query = modulate(self.norm2(x), shift_ca_x, scale_ca_x)
        x = (
            x
            + gate_ca_x.unsqueeze(1)
            * self.cttn(query=query, key=x_cond_norm, value=x_cond_norm, need_weights=False)[0]
        )
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm3(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    """The final layer of DiT."""

    def __init__(self, hidden_size: int, patch_size: int, out_channels: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        return self.linear(modulate(self.norm_final(x), shift, scale))


class CDiT(nn.Module):
    """Diffusion model with a Transformer backbone, conditioned on context frames and actions.

    Args:
        input_size: side of the square latent grid.
        context_size: number of context frames.
        patch_size: side of a patch, in latent cells.
        in_channels: latent channels.
        hidden_size, depth, num_heads, mlp_ratio: transformer width, blocks, heads, MLP ratio.
        learn_sigma: also predict the interpolation of the variance (doubles the output).
        num_actions: size of the action table; index ``num_actions`` is the padding.
        max_action_horizon: longest action sequence the embedder accepts.
    """

    def __init__(
        self,
        input_size: int,
        context_size: int,
        patch_size: int,
        in_channels: int,
        hidden_size: int,
        depth: int,
        num_heads: int,
        num_actions: int,
        max_action_horizon: int,
        mlp_ratio: float = 4.0,
        learn_sigma: bool = True,
    ) -> None:
        super().__init__()
        self.context_size = context_size
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = DiscreteActionEmbedder(hidden_size, num_actions, max_action_horizon)
        num_patches = self.x_embedder.num_patches
        # One learned position embedding per context frame and one for the predicted frame.
        self.pos_embed = nn.Parameter(
            torch.zeros(self.context_size + 1, num_patches, hidden_size), requires_grad=True
        )
        self.blocks = nn.ModuleList(
            [CDiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.time_embedder = TimestepEmbedder(hidden_size)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        def _basic_init(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)
        nn.init.normal_(self.pos_embed, std=0.02)

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        nn.init.normal_(self.y_embedder.action_emb.weight, std=0.02)
        nn.init.normal_(self.y_embedder.step_emb, std=0.02)
        with torch.no_grad():
            # Restore the zero row of the padding index that normal_ just overwrote.
            self.y_embedder.action_emb.weight[self.y_embedder.pad_idx].zero_()

        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        nn.init.normal_(self.time_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x: Tensor) -> Tensor:
        """``(N, T, patch_size**2 * C)`` tokens -> ``(N, C, H, W)``."""
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]
        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(shape=(x.shape[0], c, h * p, h * p))

    def forward(self, x: Tensor, t: Tensor, y: Tensor, x_cond: Tensor, rel_t: Tensor) -> Tensor:
        """Denoiser output for the noisy latent ``x``.

        Args:
            x: ``(N, C, H, W)`` noisy latent of the predicted frame.
            t: ``(N,)`` diffusion timestep.
            y: ``(N, L)`` int64 actions, padded with ``num_actions``.
            x_cond: ``(N, context_size, C, H, W)`` latents of the context frames.
            rel_t: ``(N,)`` time between the last context frame and the predicted one
                (one frame = 1 / 128).

        Returns:
            ``(N, out_channels, H, W)``.
        """
        x = self.x_embedder(x) + self.pos_embed[self.context_size :]
        x_cond = (
            self.x_embedder(x_cond.flatten(0, 1)).unflatten(0, (x_cond.shape[0], x_cond.shape[1]))
            + self.pos_embed[: self.context_size]
        )
        x_cond = x_cond.flatten(1, 2)  # (N, context_size * T, D)
        t = self.t_embedder(t[..., None])
        y = self.y_embedder(y)
        time_emb = self.time_embedder(rel_t[..., None])
        c = t + time_emb + y
        for block in self.blocks:
            x = block(x, c, x_cond)
        x = self.final_layer(x, c)
        return self.unpatchify(x)


def CDiT_M_2(**kwargs) -> CDiT:
    """CDiT-M/2: depth 12, width 512, 8 heads, patch 2 (a width between upstream's S and B)."""
    return CDiT(depth=12, hidden_size=512, patch_size=2, num_heads=8, **kwargs)


def CDiT_Ti_2(**kwargs) -> CDiT:
    """CDiT-Ti/2: depth 2, width 64, 2 heads, patch 2 (for tests)."""
    return CDiT(depth=2, hidden_size=64, patch_size=2, num_heads=2, **kwargs)


CDiT_models = {"CDiT-M/2": CDiT_M_2, "CDiT-Ti/2": CDiT_Ti_2}
