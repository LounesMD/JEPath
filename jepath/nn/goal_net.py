# `RandomShift` is adapted from `RandomShiftsAug` of DrQ-v2
# (https://github.com/facebookresearch/drqv2, drqv2.py), MIT licence, Copyright (c) Facebook, Inc.
# and its affiliates. Changes: the shift is
# normalised per axis, so the frames need not be square, and it is drawn in [-pad, pad] around a
# base grid built from the pixel centres of the unpadded frame.
"""Networks of the goal-conditioned policies (GCIQL, Blind-GCIQL, GCBC).

Every network of the family (actor, critics, value function) is a :class:`GoalNet`: a small
convolutional encoder of one frame whose feature is concatenated with a goal vector and fed to an
MLP. The networks share nothing; each owns its encoder. :class:`RandomShift` is the training-time
image augmentation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def frames_to_float(frames: Tensor) -> Tensor:
    """uint8 frames ``(B, H, W, 3)`` -> float32 ``(B, 3, H, W)`` in [0, 1]."""
    # One expression on purpose: the result keeps the channels-last memory layout of the input,
    # and the convolution kernels picked for that layout are the ones the paper's policies were
    # evaluated with (a contiguous copy changes the logits in the third decimal).
    return frames.permute(0, 3, 1, 2).float().div_(255.0)


class PixelEncoder(nn.Module):
    """Four stride-2 convolutions, a linear projection, LayerNorm and tanh.

    Input ``(B, 3, H, W)`` float32 in [0, 1]; output ``(B, feature_dim)`` in (-1, 1).

    Args:
        frame_size: ``(H, W)`` of the input frames.
        width: channels of the first convolution (doubled by each of the next three).
        feature_dim: size of the output feature.
    """

    def __init__(self, frame_size: tuple[int, int], width: int, feature_dim: int) -> None:
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(3, width, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, 2 * width, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * width, 4 * width, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(4 * width, 8 * width, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        # Each convolution halves the frame, rounding up: 48 x 64 -> 3 x 4.
        rows, cols = (-(-side // 16) for side in frame_size)
        self.proj = nn.Linear(8 * width * rows * cols, feature_dim)
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, frames: Tensor) -> Tensor:
        return torch.tanh(self.norm(self.proj(self.convs(frames).flatten(1))))


class GoalNet(nn.Module):
    """``MLP([encoder(frame), goal vector])``: logits or values, with no output activation.

    Args:
        out_dim: number of outputs (one per action for the actor and the critics, 1 for the
            value function).
        vector_dim: size of the goal vector.
        frame_size: ``(H, W)`` of the input frames.
        width: channels of the first convolution.
        feature_dim: size of the frame feature.
        hidden_dim: width of the two hidden layers of the MLP.
    """

    def __init__(
        self,
        out_dim: int,
        vector_dim: int,
        frame_size: tuple[int, int],
        width: int,
        feature_dim: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.encoder = PixelEncoder(frame_size, width, feature_dim)
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim + vector_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, frames: Tensor, vector: Tensor) -> Tensor:
        """``frames`` ``(B, 3, H, W)`` float32 in [0, 1], ``vector`` ``(B, vector_dim)`` ->
        ``(B, out_dim)``."""
        return self.mlp(torch.cat([self.encoder(frames), vector], dim=-1))


class RandomShift:
    """Random translation of each image by up to ``pad`` pixels along each axis.

    The image is replicate-padded by ``pad`` and re-sampled bilinearly on a grid shifted by a
    whole number of pixels, drawn uniformly in ``[-pad, pad]`` per image and per axis from the
    global random generator of the input's device (one draw per call). The result equals an
    integer crop of the padded image only up to float32 interpolation error (about 1e-5).
    """

    def __init__(self, pad: int) -> None:
        self.pad = int(pad)

    def __call__(self, images: Tensor) -> Tensor:
        """``images`` ``(B, C, H, W)`` float -> the shifted images, same shape."""
        n, _, h, w = images.shape
        pad = self.pad
        padded = F.pad(images, (pad, pad, pad, pad), mode="replicate")
        padded_h, padded_w = h + 2 * pad, w + 2 * pad
        # Pixel centres of the unshifted frame in the [-1, 1] coordinates of `grid_sample`. The
        # operation order is the paper's: the interpolation error depends on it.
        dtype, device = images.dtype, images.device
        xs = (torch.arange(w, device=device, dtype=dtype) + pad + 0.5) * 2 / padded_w - 1
        ys = (torch.arange(h, device=device, dtype=dtype) + pad + 0.5) * 2 / padded_h - 1
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([grid_x, grid_y], dim=-1)[None].expand(n, h, w, 2)
        # Channel 0 of the draw shifts horizontally, channel 1 vertically.
        shift = torch.randint(-pad, pad + 1, size=(n, 1, 1, 2), device=device).to(dtype)
        shift = shift * torch.tensor([2.0 / padded_w, 2.0 / padded_h], device=device, dtype=dtype)
        return F.grid_sample(padded, grid + shift, padding_mode="zeros", align_corners=False)
