# Adapted from the predictor of DINO-WM (https://github.com/gaoyuezhou/dino_wm, models/vit.py),
# MIT licence, Copyright (c) 2025 gaoyuezhou, itself adapted from lucidrains/vit-pytorch
# (https://github.com/lucidrains/vit-pytorch), MIT licence, Copyright (c) 2020 Phil Wang.
# Changes: the causal mask is a non-persistent buffer of each attention layer (no module-level
# globals, no device fixed at construction); the unused pooling and input-dropout options are
# removed (the input dropout had rate 0); the attention output projection is always present
# (upstream skips it for a single head as wide as the token); shapes are documented.
"""Block-causal Vision Transformer: the predictor of DINO-WM and Temporal Straightening.

The input is a window of ``T`` frames of ``P`` tokens each, flattened frame after frame to
``T * P`` tokens. A token of frame ``i`` attends to every token of the frames ``<= i``, so the
output tokens at the positions of frame ``i`` predict frame ``i + 1`` from the frames up to ``i``.

Parameter names follow the upstream implementation (``pos_embedding``,
``transformer.layers.{i}.0`` for the attention and ``.1`` for the feed-forward sub-block,
``transformer.norm``), so the upstream checkpoints load without renaming.
"""

from __future__ import annotations

import torch
from einops import rearrange, repeat
from torch import Tensor, nn


def block_causal_mask(num_patches: int, num_frames: int) -> Tensor:
    """Boolean ``(T * P, T * P)`` mask, True where attention is NOT allowed.

    Row ``r`` (a token of frame ``r // P``) may attend to column ``c`` iff ``c // P <= r // P``.
    """
    frame = repeat(torch.arange(num_frames), "t -> (t p)", p=num_patches)
    return frame[None, :] > frame[:, None]


class FeedForward(nn.Module):
    """Pre-norm MLP sub-block: LayerNorm, Linear, GELU, dropout, Linear, dropout."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        """``(B, n, dim) -> (B, n, dim)``."""
        return self.net(x)


class CausalAttention(nn.Module):
    """Pre-norm multi-head self-attention under a block-causal mask.

    The inner width is ``heads * dim_head`` whatever the token width ``dim``. Dropout is applied
    to the attention weights and to the output projection.
    """

    def __init__(
        self, dim: int, mask: Tensor, heads: int = 8, dim_head: int = 64, dropout: float = 0.0
    ) -> None:
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head**-0.5
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
        # Not a parameter and not stored in checkpoints; it follows the module across devices.
        self.register_buffer("blocked", mask[None, None], persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        """``(B, n, dim) -> (B, n, dim)`` with ``n`` at most the side of the mask."""
        n = x.shape[1]
        x = self.norm(x)
        q, k, v = (
            rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in self.to_qkv(x).chunk(3, -1)
        )
        # Explicit matmul / masked_fill / softmax rather than scaled_dot_product_attention: this
        # sequence keeps the outputs, and so the planner's candidate rankings, bit-identical to
        # those of the implementation the paper checkpoints were trained and evaluated with.
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        dots = dots.masked_fill(self.blocked[:, :, :n, :n], float("-inf"))
        attn = self.dropout(self.attend(dots))
        out = rearrange(torch.matmul(attn, v), "b h n d -> b n (h d)")
        return self.to_out(out)


class Transformer(nn.Module):
    """``depth`` residual (attention, feed-forward) pairs followed by a LayerNorm."""

    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        mask: Tensor,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList(
            nn.ModuleList(
                [
                    CausalAttention(dim, mask, heads=heads, dim_head=dim_head, dropout=dropout),
                    FeedForward(dim, mlp_dim, dropout=dropout),
                ]
            )
            for _ in range(depth)
        )

    def forward(self, x: Tensor) -> Tensor:
        """``(B, n, dim) -> (B, n, dim)``."""
        for attention, feed_forward in self.layers:
            x = attention(x) + x
            x = feed_forward(x) + x
        return self.norm(x)


class CausalViTPredictor(nn.Module):
    """Predict the tokens of the next frame at every frame of a window.

    Args:
        num_patches: tokens per frame ``P``.
        num_frames: longest window ``T`` (the learned position embedding covers ``T * P``
            tokens; a shorter window uses its first entries).
        dim: token width.
        depth, heads, dim_head, mlp_dim: transformer size (inner attention width
            ``heads * dim_head``, feed-forward width ``mlp_dim``).
        dropout: rate applied to the attention weights, the attention output and both layers of
            the feed-forward block; active in training mode only.
    """

    def __init__(
        self,
        *,
        num_patches: int,
        num_frames: int,
        dim: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        dim_head: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_patches = num_patches
        self.num_frames = num_frames
        # Drawn before the transformer weights, as upstream does: a build from the same seed
        # initialises every tensor to the same values.
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames * num_patches, dim))
        mask = block_causal_mask(num_patches, num_frames)
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, mask, dropout)

    def forward(self, x: Tensor) -> Tensor:
        """``(B, t * P, dim) -> (B, t * P, dim)`` for a window of ``t <= num_frames`` frames."""
        n = x.shape[1]
        if n > self.pos_embedding.shape[1]:
            raise ValueError(
                f"the predictor handles at most {self.num_frames} frames of {self.num_patches} "
                f"tokens ({self.pos_embedding.shape[1]} tokens), got {n} tokens"
            )
        return self.transformer(x + self.pos_embedding[:, :n])
