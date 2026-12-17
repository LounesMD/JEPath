"""Frozen DINOv2 encoder shared by JEPath and JEPA-WM.

The backbone is the ViT-S/14 with four register tokens published with DINOv2 (Apache-2.0),
loaded through timm. It is never trained and never stored in a checkpoint: it is rebuilt from the
public weights, and a checkpoint keeps a fingerprint of the weights it was trained with.

Frames reach it already preprocessed: ``jepath.data.transforms.imagenet_center_crop`` (centre
crop of the 240 x 320 frame to 224 x 308, ImageNet normalisation).
"""

from __future__ import annotations

import timm
import torch
from torch import Tensor, nn

#: timm name of the pretrained backbone.
DINOV2_VITS14_REG = "timm/vit_small_patch14_reg4_dinov2.lvd142m"


class FrozenDinoV2(nn.Module):
    """DINOv2 ViT-S/14 that maps a frame to its patch tokens, optionally preceded by the CLS token.

    Args:
        with_cls: return ``[CLS, patches]`` instead of the patches alone.
        image_size: ``(height, width)`` of the frames, multiples of the patch size.
        pretrained: load the public weights (``False`` gives a random backbone for offline tests).
        name: timm model name.
    """

    def __init__(
        self,
        *,
        with_cls: bool,
        image_size: tuple[int, int] = (224, 308),
        pretrained: bool = True,
        name: str = DINOV2_VITS14_REG,
    ) -> None:
        super().__init__()
        self.with_cls = with_cls
        # The position embedding is resampled to the frame's patch grid at every call.
        self.backbone = timm.create_model(name, pretrained=pretrained, dynamic_img_size=True)
        self.backbone.requires_grad_(False)
        self.backbone.eval()

        patch = self.backbone.patch_embed.patch_size[0]
        height, width = image_size
        if height % patch or width % patch:
            raise ValueError(f"image_size {image_size} is not a multiple of the patch size {patch}")
        self.image_size = (height, width)
        self.embed_dim: int = self.backbone.embed_dim
        #: Patch grid ``(rows, columns)``: (16, 22) for 224 x 308 frames.
        self.grid_size = (height // patch, width // patch)
        #: Tokens returned per frame: the patches, plus the CLS token when ``with_cls``.
        self.tokens_per_frame = self.grid_size[0] * self.grid_size[1] + int(with_cls)

    def train(self, mode: bool = True) -> "FrozenDinoV2":
        """The frozen backbone always stays in evaluation mode (it has no dropout anyway)."""
        return super().train(False)

    @torch.no_grad()
    def forward(self, frames: Tensor) -> Tensor:
        """``(B, 3, H, W)`` normalised frames -> ``(B, tokens_per_frame, embed_dim)``.

        The register tokens are dropped. The output is float32 even under bf16 autocast: the
        blocks then run in bf16 but the final layer norm returns float32.

        The memory layout of ``frames`` changes the last bits of the output: on a GPU the
        patch-embedding convolution picks another kernel for channels-last tensors (on PDoom
        frames, up to 8e-5 apart in float32, 1e-2 with TF32 matrix products, 0.2 under bf16
        autocast). The methods therefore encode training and evaluation clips contiguous, and
        live observations in the channels-last layout of the ``(H, W, 3)`` arrays they come
        from, as the paper's runs did.
        """
        features = self.backbone.forward_features(frames)
        patches = features[:, self.backbone.num_prefix_tokens :]
        if self.with_cls:
            return torch.cat([features[:, :1], patches], dim=1)
        return patches
