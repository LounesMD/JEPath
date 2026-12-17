# Adapted from the encoder wrapper of DINO-WM (https://github.com/gaoyuezhou/dino_wm,
# models/dino.py), MIT licence, Copyright (c) 2025 gaoyuezhou. The resampling of the position
# embedding restates ``interpolate_pos_encoding`` of DINOv2
# (https://github.com/facebookresearch/dinov2), Apache-2.0, Copyright (c) Meta Platforms, Inc.
# Changes: the weights are loaded through timm, the module freezes itself, shapes are documented.
"""Frozen DINOv2 patch encoder at a fixed input size: the encoder of DINO-WM and TS.

DINOv2 was trained with a 37 x 37 grid of position embeddings (518-pixel images, patch 14). For
another input size the official implementation resamples that grid bicubically, without
antialiasing, with a ``+ 0.1`` offset on the scale factor. timm resamples it differently
(antialiased, no offset), which changes the patch tokens by about 17% in relative L2 norm on
PDoom frames at 196 pixels. This module loads the public weights through timm and resamples the
grid with DINOv2's rule instead, as the paper's DINO-WM and TS models were trained.
"""

from __future__ import annotations

import math

import timm
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn

#: DINOv2's offset on the scale factor of the position-grid resampling (``interpolate_offset``).
DINOV2_INTERPOLATE_OFFSET = 0.1


class FrozenDinoV2Patches(nn.Module):
    """DINOv2 ViT without registers: images to final-norm patch tokens, never trained.

    The module stays in eval mode and its parameters do not require gradients. It is rebuilt
    from the public weights wherever it is used and is not stored in checkpoints.

    Args:
        name: timm model name; the pretrained weights come from the Hugging Face hub.
        image_size: side of the square input in pixels, a multiple of the patch size.
        pretrained: load the public weights (``False`` gives random weights, for tests).

    Attributes:
        embed_dim: token width ``D`` (384 for ViT-S).
        patch_size: patch side in pixels (14).
        grid_size: patches per side, ``image_size // patch_size``.
        num_patches: tokens per image, ``grid_size ** 2``.
    """

    def __init__(
        self,
        name: str = "vit_small_patch14_dinov2.lvd142m",
        image_size: int = 196,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        # The native model is built only to read its original position embedding; the one timm
        # resamples for `image_size` is overwritten below. Both builds draw from the torch RNG
        # (random init before the weights are loaded), in this order, as upstream does.
        native = timm.create_model(name, pretrained=pretrained, num_classes=0)
        self.model = timm.create_model(
            name, pretrained=pretrained, num_classes=0, img_size=image_size
        )
        self.image_size = image_size
        self.patch_size = int(self.model.patch_embed.patch_size[0])
        if image_size % self.patch_size:
            raise ValueError(f"image_size {image_size} is not a multiple of {self.patch_size}")
        self.grid_size = image_size // self.patch_size
        self.num_patches = self.grid_size**2
        self.embed_dim = int(self.model.num_features)
        self.num_prefix_tokens = int(self.model.num_prefix_tokens)

        pos_embed = native.pos_embed.detach()  # (1, prefix + M * M, D)
        prefix = pos_embed[:, : native.num_prefix_tokens]
        grid = pos_embed[:, native.num_prefix_tokens :]
        native_side = int(math.sqrt(grid.shape[1]))
        # A scale factor, not an output size, sets the sampling grid: this is the `+ 0.1` of
        # DINOv2's interpolate_pos_encoding.
        scale = float(self.grid_size + DINOV2_INTERPOLATE_OFFSET) / native_side
        grid = rearrange(grid, "1 (h w) d -> 1 d h w", h=native_side)
        grid = F.interpolate(grid, scale_factor=(scale, scale), mode="bicubic", antialias=False)
        if grid.shape[-2:] != (self.grid_size, self.grid_size):
            raise RuntimeError(f"position grid resampled to {tuple(grid.shape[-2:])}")
        grid = rearrange(grid, "1 d h w -> 1 (h w) d")
        with torch.no_grad():
            self.model.pos_embed.copy_(torch.cat([prefix, grid], dim=1))

        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "FrozenDinoV2Patches":
        """Stay in eval mode whatever the mode of the model that owns the encoder.

        The backbone has no stochastic layer, so its outputs do not depend on the mode anyway.
        """
        return super().train(False)

    def forward(self, x: Tensor) -> Tensor:
        """``(B, 3, image_size, image_size)`` normalised images -> ``(B, num_patches, D)``."""
        if x.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"the encoder was built for {self.image_size}-pixel inputs (its position "
                f"embedding is fixed), got {tuple(x.shape[-2:])}"
            )
        tokens = self.model.forward_features(x)  # (B, prefix + P, D), final norm applied
        return tokens[:, self.num_prefix_tokens :]
