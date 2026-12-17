# From 20robo/raenwm (https://github.com/20robo/raenwm, commit 0219ce4), models.py, MIT licence,
# Copyright (c) 2026 Zhang Mingkun; that file is itself derived from facebookresearch/nwm
# (Copyright (c) Meta Platforms, Inc. and affiliates, CC BY-NC 4.0), so this file is distributed
# under CC BY-NC 4.0 as well (see README.md and the LICENSE files of this directory and of
# ../nwm). RMSNorm, NormAttention, SwiGLUFFN and the rotary embedding come from the RAE
# repository (https://github.com/bytetriper/RAE, src/stage2/models/model_utils.py, MIT licence,
# Copyright (c) 2025 Boyang Zheng), which took them from LightningDiT and EVA (MIT licences).
# References: GLIDE https://github.com/openai/glide-text2im, MAE
# https://github.com/facebookresearch/mae/blob/main/models_mae.py
#
# Modified by the JEPath authors: the continuous action embedder is replaced by the discrete
# action embedder of jepath.nn.action_embed; only the CDiT-M/2 and CDiT-Ti/2 sizes are kept;
# options the paper's model does not use (low-rank adaLN, query-key normalisation, dropout,
# the unfused attention path, a learned variance) are removed. Attribute names, construction
# order and initialisation are the original's, so state dicts and same-seed initialisations
# are interchangeable with it.
"""CDiT with a DDT head, the denoiser of RAE-NWM.

A flow-matching velocity model over the 768 x 16 x 16 latents of a frozen DINOv2-B encoder: a
CDiT backbone (RMSNorm, rotary self-attention on the noisy frame, cross-attention on the context
frames, adaLN-Zero conditioning on time, action and elapsed time) followed by a wide head (DDT)
that re-embeds the noisy latent and attends to it, conditioned token-wise on the backbone output.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from timm.models.vision_transformer import PatchEmbed
from torch import Tensor, nn

from jepath.nn.action_embed import DiscreteActionEmbedder


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    """adaLN modulation with one ``(B, D)`` shift and scale per sample."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def ddt_modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    """adaLN modulation with a ``(B, L, D)`` shift and scale per token."""
    return x * (1 + scale) + shift


# --------------------------------------------------------------------------- building blocks
class GaussianFourierEmbedding(nn.Module):
    """Random Fourier features of a scalar in [0, 1] followed by an MLP.

    ``W`` is drawn once at construction and frozen (it is part of the state dict).
    """

    def __init__(self, hidden_size: int, embedding_size: int = 256, scale: float = 1.0) -> None:
        super().__init__()
        self.embedding_size = embedding_size
        self.scale = scale
        self.W = nn.Parameter(torch.normal(0, self.scale, (embedding_size,)), requires_grad=False)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_size * 2, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )

    def forward(self, t: Tensor) -> Tensor:
        """``t`` ``(B,)`` or ``(B, 1)`` -> ``(B, hidden_size)``."""
        if t.dim() == 1:
            t = t.unsqueeze(1)
        t_proj = t * self.W[None, :] * 2 * torch.pi  # float32 even under autocast
        return self.mlp(torch.cat([torch.sin(t_proj), torch.cos(t_proj)], dim=-1))


class RMSNorm(nn.Module):
    """Root-mean-square normalisation with a learned gain, computed in float32."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x32 = x.float()
        normed = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return normed.type_as(x) * self.weight


def rotate_half(x: Tensor) -> Tensor:
    x = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return rearrange(x, "... d r -> ... (d r)")


class VisionRotaryEmbeddingFast(nn.Module):
    """2-D rotary position embedding of a square ``pt_seq_len x pt_seq_len`` token grid.

    The first half of each head's channels rotates with the row, the second with the column.
    """

    def __init__(self, dim: int, pt_seq_len: int = 16, theta: float = 10000) -> None:
        super().__init__()
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
        t = torch.arange(pt_seq_len) / pt_seq_len * pt_seq_len
        freqs = t[:, None] * freqs[None, :]
        freqs = repeat(freqs, "... n -> ... (n r)", r=2)  # (S, dim)
        side, width = freqs.shape
        freqs = torch.cat(
            (
                freqs[:, None, :].expand(side, side, width),
                freqs[None, :, :].expand(side, side, width),
            ),
            dim=-1,
        )
        self.register_buffer("freqs_cos", freqs.cos().view(-1, freqs.shape[-1]))
        self.register_buffer("freqs_sin", freqs.sin().view(-1, freqs.shape[-1]))

    def forward(self, t: Tensor) -> Tensor:
        """``t`` ``(B, heads, L, head_dim)`` with ``L`` the grid size; float32 output."""
        return t * self.freqs_cos + rotate_half(t) * self.freqs_sin


class SwiGLUFFN(nn.Module):
    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(in_features, 2 * hidden_features, bias=True)
        self.w3 = nn.Linear(hidden_features, in_features, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class NormAttention(nn.Module):
    """Multi-head self-attention with rotary embeddings (the attention of LightningDiT)."""

    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, rope: Optional[VisionRotaryEmbeddingFast] = None) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if rope is not None:
            q = rope(q)
            k = rope(k)
        # The rotary buffers are float32: cast q and k back to the dtype of v.
        x = F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


# --------------------------------------------------------------------------- blocks
class CDiTBlock(nn.Module):
    """Backbone block: rotary self-attention, cross-attention on the context, SwiGLU MLP."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = RMSNorm(hidden_size)
        self.attn = NormAttention(hidden_size, num_heads=num_heads, qkv_bias=True)
        self.norm2 = RMSNorm(hidden_size)
        self.norm_cond = RMSNorm(hidden_size)
        self.cttn = nn.MultiheadAttention(
            hidden_size, num_heads=num_heads, add_bias_kv=True, bias=True, batch_first=True
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 11 * hidden_size, bias=True)
        )
        self.norm3 = RMSNorm(hidden_size)
        self.mlp = SwiGLUFFN(hidden_size, int(2 / 3 * int(hidden_size * mlp_ratio)))

    def forward(
        self, x: Tensor, c: Tensor, x_cond: Tensor, rope: VisionRotaryEmbeddingFast
    ) -> Tensor:
        (
            shift_msa, scale_msa, gate_msa,
            shift_ca_xcond, scale_ca_xcond, shift_ca_x, scale_ca_x, gate_ca_x,
            shift_mlp, scale_mlp, gate_mlp,
        ) = self.adaLN_modulation(c).chunk(11, dim=1)  # fmt: skip
        attn_in = modulate(self.norm1(x), shift_msa, scale_msa)
        x = x + gate_msa.unsqueeze(1) * self.attn(attn_in, rope=rope)
        x_cond_norm = modulate(self.norm_cond(x_cond), shift_ca_xcond, scale_ca_xcond)
        query = modulate(self.norm2(x), shift_ca_x, scale_ca_x)
        x = (
            x
            + gate_ca_x.unsqueeze(1)
            * self.cttn(query=query, key=x_cond_norm, value=x_cond_norm, need_weights=False)[0]
        )
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm3(x), shift_mlp, scale_mlp))
        return x


class DDTHeadBlock(nn.Module):
    """Head block: rotary self-attention and SwiGLU MLP, modulated token-wise."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = RMSNorm(hidden_size)
        self.norm2 = RMSNorm(hidden_size)
        self.attn = NormAttention(hidden_size, num_heads=num_heads, qkv_bias=True)
        self.mlp = SwiGLUFFN(hidden_size, int(2 / 3 * int(hidden_size * mlp_ratio)))
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x: Tensor, c: Tensor, rope: VisionRotaryEmbeddingFast) -> Tensor:
        """``x``, ``c``: ``(B, L, D)``; ``c`` conditions every token separately."""
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(
            c
        ).chunk(6, dim=-1)
        x = x + self.attn(ddt_modulate(self.norm1(x), shift_msa, scale_msa), rope=rope) * gate_msa
        x = x + self.mlp(ddt_modulate(self.norm2(x), shift_mlp, scale_mlp)) * gate_mlp
        return x


class DDTFinalLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        return self.linear(ddt_modulate(self.norm_final(x), shift, scale))


# --------------------------------------------------------------------------- the model
class CDiT(nn.Module):
    """Flow-matching velocity model: CDiT backbone + DDT head, patch size 1.

    Args:
        input_size: side of the square latent grid (16).
        context_size: number of context frames (4).
        in_channels: latent channels (768).
        hidden_size, depth, num_heads, mlp_ratio: backbone width, blocks, heads, MLP ratio.
        head_width, head_depth, head_num_heads: the DDT head.
        num_actions: size of the action table; index ``num_actions`` is the padding.
        max_action_horizon: longest action sequence the embedder accepts.
    """

    def __init__(
        self,
        input_size: int,
        context_size: int,
        in_channels: int,
        hidden_size: int,
        depth: int,
        num_heads: int,
        head_width: int,
        head_depth: int,
        head_num_heads: int,
        num_actions: int,
        max_action_horizon: int,
        mlp_ratio: float = 4.0,
        patch_size: int = 1,
    ) -> None:
        super().__init__()
        if patch_size != 1:
            raise ValueError("this CDiT supports patch_size 1 only (one token per latent cell)")
        self.context_size = context_size
        self.in_channels = in_channels
        self.head_width = head_width
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.head_depth = head_depth
        self.head_num_heads = head_num_heads

        # Backbone.
        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.t_embedder = GaussianFourierEmbedding(hidden_size)  # flow time in [0, 1]
        self.y_embedder = DiscreteActionEmbedder(hidden_size, num_actions, max_action_horizon)
        self.time_embedder = GaussianFourierEmbedding(hidden_size)  # elapsed time rel_t
        self.dyn_fuse = nn.Sequential(
            nn.SiLU(),
            nn.Linear(2 * hidden_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.dyn_gate = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, hidden_size, bias=True))
        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(
            torch.zeros(self.context_size + 1, num_patches, hidden_size), requires_grad=False
        )
        self.blocks = nn.ModuleList(
            [CDiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        grid = int(num_patches**0.5)
        self.feat_rope = VisionRotaryEmbeddingFast(
            dim=hidden_size // num_heads // 2, pt_seq_len=grid
        )

        # Head: re-embeds the raw noisy latent and is conditioned token-wise on the backbone.
        self.x_embedder_head = PatchEmbed(
            input_size, patch_size, in_channels, head_width, bias=True
        )
        self.head_projector = nn.Linear(hidden_size, head_width, bias=True)
        # Built (and stored in the state dict) by the original model but never used in forward.
        self.head_cond_projector = nn.Linear(hidden_size, head_width, bias=True)
        self.final_cond_proj = nn.Linear(hidden_size, head_width, bias=True)
        self.head_blocks = nn.ModuleList(
            [
                DDTHeadBlock(head_width, head_num_heads, mlp_ratio=mlp_ratio)
                for _ in range(head_depth)
            ]
        )
        self.head_feat_rope = VisionRotaryEmbeddingFast(
            dim=head_width // head_num_heads // 2, pt_seq_len=grid
        )
        self.final_layer = DDTFinalLayer(head_width, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        def _basic_init(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Frozen 2-D sin-cos position embedding, the same grid for every frame.
        grid_size = int(self.x_embedder.num_patches**0.5)
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], grid_size)
        pos_embed = torch.from_numpy(pos_embed).float().unsqueeze(0)
        self.pos_embed.data.copy_(pos_embed.repeat(self.context_size + 1, 1, 1))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        for embedder in (self.x_embedder, self.x_embedder_head):
            w = embedder.proj.weight.data
            nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
            nn.init.constant_(embedder.proj.bias, 0)

        nn.init.normal_(self.y_embedder.action_emb.weight, std=0.02)
        nn.init.normal_(self.y_embedder.step_emb, std=0.02)
        with torch.no_grad():
            # Restore the zero row of the padding index that normal_ just overwrote.
            self.y_embedder.action_emb.weight[self.y_embedder.pad_idx].zero_()

        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        nn.init.normal_(self.time_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers:
        for block in [*self.blocks, *self.head_blocks]:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x: Tensor) -> Tensor:
        """``(N, H * W, C)`` tokens -> ``(N, C, H, W)``."""
        side = int(x.shape[1] ** 0.5)
        assert side * side == x.shape[1], f"{x.shape[1]} tokens do not form a square grid"
        x = x.reshape(x.shape[0], side, side, 1, 1, self.out_channels)
        return x.permute(0, 5, 3, 4, 1, 2).reshape(x.shape[0], self.out_channels, side, side)

    def forward(self, x: Tensor, t: Tensor, y: Tensor, x_cond: Tensor, rel_t: Tensor) -> Tensor:
        """Predicted velocity at the noisy latent ``x``.

        Args:
            x: ``(N, C, H, W)`` point on the path from data (``t = 0``) to noise (``t = 1``).
            t: ``(N,)`` flow time.
            y: ``(N, L)`` int64 actions, padded with ``num_actions``.
            x_cond: ``(N, context_size, C, H, W)`` latents of the context frames.
            rel_t: ``(N,)`` time between the last context frame and the predicted one
                (one frame = 1 / 128).

        Returns:
            ``(N, C, H, W)``.
        """
        x_tok = self.x_embedder(x) + self.pos_embed[self.context_size :]
        x_cond_tok = (
            self.x_embedder(x_cond.flatten(0, 1)).unflatten(0, (x_cond.shape[0], x_cond.shape[1]))
            + self.pos_embed[: self.context_size]
        )
        x_cond_tok = x_cond_tok.flatten(1, 2)  # (N, context_size * T, D)

        t_emb = self.t_embedder(t[..., None])
        y_emb = self.y_embedder(y)
        span_emb = self.time_embedder(rel_t[..., None])
        c_dyn = self.dyn_fuse(torch.cat([y_emb, span_emb], dim=-1))
        c = t_emb + torch.sigmoid(self.dyn_gate(t_emb)) * c_dyn

        z = x_tok
        for block in self.blocks:
            z = block(z, c, x_cond_tok, rope=self.feat_rope)
        z = F.silu(z + t_emb[:, None, :])
        z_head = self.head_projector(z)  # (N, T, head_width)

        x_head = self.x_embedder_head(x)
        for block in self.head_blocks:
            x_head = block(x_head, z_head, rope=self.head_feat_rope)
        return self.unpatchify(self.final_layer(x_head, z_head))


# --------------------------------------------------------------------------- sin-cos embedding
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py
def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int) -> np.ndarray:
    """``(grid_size * grid_size, embed_dim)`` float64 2-D sin-cos embedding."""
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_size, grid_size])
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    """``(M, embed_dim)`` sin-cos embedding of the positions ``pos`` (any shape, M values)."""
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    out = np.einsum("m,d->md", pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def CDiT_M_2(**kwargs) -> CDiT:
    """CDiT-M/2 of RAE-NWM: depth 12, width 512, 8 heads, patch size 1."""
    return CDiT(depth=12, hidden_size=512, num_heads=8, patch_size=1, **kwargs)


def CDiT_Ti_2(**kwargs) -> CDiT:
    """CDiT-Ti/2 of RAE-NWM: depth 2, width 64, 4 heads, patch size 1 (for tests)."""
    return CDiT(depth=2, hidden_size=64, num_heads=4, patch_size=1, **kwargs)


CDiT_models = {"CDiT-M/2": CDiT_M_2, "CDiT-Ti/2": CDiT_Ti_2}
