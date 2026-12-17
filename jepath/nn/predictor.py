# Portions of this file are adapted from the action-conditioned predictor of V-JEPA 2
# (https://github.com/facebookresearch/vjepa2): the block-causal attention mask, the attention
# and MLP layers, the transformer block and the weight initialisation.
# Copyright (c) Meta Platforms, Inc. and affiliates. Released under the MIT License.
# Changes: actions condition the blocks through adaptive layer norm with zero-initialised
# modulation (AdaLN-Zero, after DiT, Peebles and Xie 2023) instead of action tokens; one slot
# per frame is read by a linear head; rotary embeddings, drop-path and tubelets are removed.
"""Causal AdaLN-Zero transformer: the latent predictor shared by JEPath and JEPA-WM.

The predictor reads the tokens of ``T`` encoded frames and predicts, at every frame ``t``, the
tokens of frame ``t + 1`` from frames ``0..t`` and from the actions executed from them:

* attention is block causal: every token of frame ``t`` attends to every token of frames ``<= t``.
  There is no positional embedding, so a sequence may be longer than in training (a plan feeds
  up to 13 frames to a model trained on the 9 input frames of 10-frame clips);
* the action executed FROM a frame modulates the two layer norms and the two residual branches of
  every block, for all the tokens of that frame (AdaLN-Zero: a freshly initialised block is the
  identity);
* one token per frame, the *slot*, is read by a linear head after the final layer norm:

  - ``slot="cls"`` (JEPath): the first token of each frame is the encoder's CLS token. It comes
    in with the frame and is predicted like every other token; the head reads the agent's
    ego-motion from its post-norm feature;
  - ``slot="pose"`` (JEPA-WM): a token that embeds the agent's pose is prepended to each frame,
    read by the head, then removed, so the output holds the frame's own tokens only.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import Tensor, nn

from jepath.nn.kv_cache import KVCache

#: Hidden width of the block MLPs, as a multiple of the transformer width.
MLP_RATIO = 4
#: Standard deviation of the truncated-normal weight initialisation.
INIT_STD = 0.02


def block_causal_mask(num_frames: int, frame_tokens: int, device: torch.device) -> Tensor:
    """Attention mask ``(N, N)`` bool with ``N = num_frames * frame_tokens``.

    ``mask[i, j]`` is True when token ``i`` may attend to token ``j``, i.e. when the frame of
    ``j`` is not later than the frame of ``i``.
    """
    frame = torch.arange(num_frames, device=device).repeat_interleave(frame_tokens)
    return frame[:, None] >= frame[None, :]


class Attention(nn.Module):
    """Multi-head self-attention, optionally attending to a key / value cache as well."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(
        self, x: Tensor, mask: Optional[Tensor], cache: Optional[KVCache], layer: int
    ) -> Tensor:
        """``x`` ``(B, N, dim)``; ``mask`` ``(N, N_keys)`` bool, or ``None`` to attend to all keys.

        With a cache, the keys and values of ``x`` are appended to those stored for ``layer`` and
        the queries of ``x`` attend to all of them.
        """
        q, k, v = rearrange(self.qkv(x), "b n (three h d) -> three b h n d", three=3, h=self.heads)
        if cache is not None:
            k, v = cache.update(layer, k, v)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(rearrange(x, "b h n d -> b n (h d)"))


class MLP(nn.Module):
    """Two-layer perceptron with a GELU."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class AdaLNBlock(nn.Module):
    """Pre-norm transformer block whose norms and residual branches are modulated by the action.

    The conditioning vector of a token gives six vectors: a scale and a shift for each of the two
    layer norms, and a gate for each of the two residual branches.
    """

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(dim, MLP_RATIO * dim)
        self.modulation = nn.Linear(dim, 6 * dim)

    def forward(
        self, x: Tensor, cond: Tensor, mask: Optional[Tensor], cache: Optional[KVCache], layer: int
    ) -> Tensor:
        """``x`` and ``cond`` are ``(B, N, dim)``: one conditioning vector per token."""
        scale1, shift1, gate1, scale2, shift2, gate2 = self.modulation(F.silu(cond)).chunk(6, -1)
        # Plain out-of-place expressions in this order: under bf16 autocast the layer norm returns
        # float32, and another grouping of the same operations rounds differently.
        y = (1 + scale1) * self.norm1(x) + shift1
        x = x + gate1 * self.attn(y, mask, cache, layer)
        y = (1 + scale2) * self.norm2(x) + shift2
        x = x + gate2 * self.mlp(y)
        return x


class CausalAdaLNPredictor(nn.Module):
    """Block-causal, action-conditioned transformer over frame tokens.

    Args:
        input_dim: width of the encoder tokens (384 for DINOv2 ViT-S/14).
        width: width of the transformer.
        depth: number of blocks.
        heads: attention heads per block.
        frame_tokens: tokens per frame in the input and the output (353 = CLS + 16 x 22 patches
            for JEPath, 352 patches for JEPA-WM).
        num_actions: size of the action table.
        slot: ``"cls"`` or ``"pose"`` (see the module docstring).
        head_dim: output width of the head that reads the slot.
        pose_dim: input width of the pose embedding (``slot="pose"`` only).
        fp32_head: evaluate the head in float32 even under mixed precision.
    """

    def __init__(
        self,
        *,
        input_dim: int,
        width: int,
        depth: int,
        heads: int,
        frame_tokens: int,
        num_actions: int,
        slot: Literal["cls", "pose"],
        head_dim: int,
        pose_dim: Optional[int] = None,
        fp32_head: bool = False,
    ) -> None:
        super().__init__()
        if slot not in ("cls", "pose"):
            raise ValueError(f"slot must be 'cls' or 'pose', got {slot!r}")
        if (slot == "pose") != (pose_dim is not None):
            raise ValueError("pose_dim is given if and only if slot='pose'")
        self.width = width
        self.frame_tokens = frame_tokens
        self.num_actions = num_actions
        self.slot = slot
        self.fp32_head = fp32_head
        #: Tokens per frame inside the transformer (the prepended pose token included).
        self.stride = frame_tokens + (1 if slot == "pose" else 0)

        # Creation and registration order fix the initial weights drawn for a given seed.
        self.embed = nn.Linear(input_dim, width)
        self.action_embed = nn.Linear(num_actions, width)
        if slot == "pose":
            self.pose_embed = nn.Linear(pose_dim, width)
        self.head = nn.Linear(width, head_dim)
        self.blocks = nn.ModuleList([AdaLNBlock(width, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.proj = nn.Linear(width, input_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        """Truncated-normal weights, depth-scaled residual branches, zero modulation."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=INIT_STD)
                nn.init.zeros_(module.bias)
        with torch.no_grad():
            for depth, block in enumerate(self.blocks, start=1):
                block.attn.proj.weight.div_(math.sqrt(2.0 * depth))
                block.mlp.fc2.weight.div_(math.sqrt(2.0 * depth))
        for block in self.blocks:
            # AdaLN-Zero: scales, shifts and gates start at zero, so every block is the identity.
            nn.init.zeros_(block.modulation.weight)
            nn.init.zeros_(block.modulation.bias)

    def make_cache(self) -> KVCache:
        """A fresh key / value cache for one autoregressive rollout."""
        return KVCache(num_layers=len(self.blocks), frame_tokens=self.stride)

    def embed_poses(self, poses: Tensor) -> Tensor:
        """Normalised poses ``(B, T, pose_dim)`` -> pose tokens ``(B, T, 1, width)``."""
        if self.slot != "pose":
            raise ValueError("only a predictor with slot='pose' embeds poses")
        # Contiguous input: the embedding is then one fused matrix product with bias, the call the
        # trained model made (its pose channels came out of an indexing op, always contiguous).
        return rearrange(self.pose_embed(poses.contiguous()), "b t d -> b t 1 d")

    def forward(
        self,
        tokens: Tensor,
        actions: Tensor,
        *,
        pose_tokens: Optional[Tensor] = None,
        cache: Optional[KVCache] = None,
    ) -> tuple[Tensor, Tensor]:
        """Predict the next frame at every frame.

        Args:
            tokens: ``(B, T * frame_tokens, input_dim)`` encoder tokens of ``T`` frames.
            actions: ``(B, T)`` int64; ``actions[:, t]`` is the action executed from frame ``t``.
            pose_tokens: ``(B, T, 1, width)`` pose token of each frame (``slot="pose"`` only):
                :meth:`embed_poses` of the frame's pose, or the head output predicted for the
                frame when the model runs on its own predictions. During training, embed the poses
                inside the same autocast region as this call.
            cache: key / value cache of a rollout (evaluation mode only). The inputs then hold
                the frames that are not cached yet, and so do the outputs.

        Returns:
            ``(B, T * frame_tokens, input_dim)`` predicted tokens, frame ``t`` of the output being
            the prediction of frame ``t + 1``, and ``(B, T, head_dim)`` head outputs, entry ``t``
            describing the same transition.
        """
        if cache is not None and self.training:
            raise RuntimeError("the key / value cache is inference only: call .eval() first")
        if tokens.shape[1] % self.frame_tokens != 0:
            raise ValueError(
                f"got {tokens.shape[1]} tokens, not a multiple of {self.frame_tokens} per frame"
            )
        batch, num_frames = tokens.shape[0], tokens.shape[1] // self.frame_tokens
        if tuple(actions.shape) != (batch, num_frames):
            raise ValueError(f"actions must be {(batch, num_frames)}, got {tuple(actions.shape)}")

        x = self.embed(tokens)
        if self.slot == "pose":
            expected = (batch, num_frames, 1, self.width)
            if pose_tokens is None or tuple(pose_tokens.shape) != expected:
                found = None if pose_tokens is None else tuple(pose_tokens.shape)
                raise ValueError(f"pose_tokens must be {expected}, got {found}")
            x = rearrange(x, "b (t n) d -> b t n d", t=num_frames)
            x = torch.cat([pose_tokens.to(x.dtype), x], dim=2)
            x = rearrange(x, "b t n d -> b (t n) d")
        elif pose_tokens is not None:
            raise ValueError("a predictor with slot='cls' takes no pose token")

        # One conditioning vector per token, the modulation being evaluated on all of them: one
        # evaluation per frame followed by a broadcast is equal on paper but not bit for bit.
        cond = self.action_embed(F.one_hot(actions.long(), self.num_actions).float())
        cond = repeat(cond, "b t d -> b (t n) d", n=self.stride)

        cached_frames = cache.frames if cache is not None else 0
        if cached_frames > 0 and num_frames == 1:
            mask = None  # the newest frame attends to every cached frame and to itself
        else:
            mask = block_causal_mask(cached_frames + num_frames, self.stride, x.device)
            mask = mask[-num_frames * self.stride :]

        for layer, block in enumerate(self.blocks):
            x = block(x, cond, mask, cache, layer)
        x = rearrange(self.norm(x), "b (t n) d -> b t n d", n=self.stride)

        # The slot is token 0 of each frame. Contiguous, so the head is one fused matrix product
        # with bias, as in the trained model.
        slot = x[:, :, 0].contiguous()
        if self.fp32_head:
            with torch.autocast(device_type=slot.device.type, enabled=False):
                head = self.head(slot.float())
        else:
            head = self.head(slot)
        if self.slot == "pose":
            x = x[:, :, 1:]
        return self.proj(rearrange(x, "b t n d -> b (t n) d")), head
