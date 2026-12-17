# The resize + centre crop + [-1, 1] chain of `unit_resize_crop` reproduces `default_transform` of
# DINO-WM (https://github.com/gaoyuezhou/dino_wm, datasets/img_transforms.py), MIT licence,
# Copyright (c) 2025 gaoyuezhou. Changes: written as one tensor function with the operations of
# the torchvision pipeline spelled out (bilinear, antialias, banker's-rounded crop offset).
"""Frame transforms: uint8 frames -> the tensors a model consumes.

Every method of the paper sees the 320 x 240 frames of the dataset (and of the simulator at
planning time) through one of these functions. They are shared by the dataloader workers and by
the planners, so a frame is preprocessed identically during training and during planning. The
order of the floating-point operations is part of each recipe: two chains that are equal on paper
can differ in the last bit, and the paper checkpoints were trained on these exact ones.

Conventions:

* input: ``(..., 3, H, W)`` uint8 RGB; the functions that rescale to [0, 1] also accept a float
  tensor already in [0, 1] and then skip that step;
* output size: ``size = (height, width)`` of the result;
* the functions are pure and device-agnostic: they run where their input lives. WHERE they run
  is part of the recipe (an antialiased bilinear resize differs between CPU and CUDA by a few
  1e-6): the dataloader calls them on the CPU for every method; at planning time JEPath and
  JEPA-WM call theirs on the CPU, DINO-WM, TS, NWM and RAE-NWM on the model's device. A uint8
  input is divided by 255 on the CPU (see :func:`unit_resize_crop`); NWM's planner divided on
  the GPU, so it passes frames already in [0, 1].

Registry (:data:`FRAME_TRANSFORMS`, the values of ``DataSpec.frame_transform``), key: users ->
chain.

* ``imagenet_center_crop``: JEPath, JEPA-WM, on both views -> centre crop 224 x 308, ImageNet
  mean / std.
* ``unit_resize_crop``: DINO-WM, TS on first-person frames -> short side to 224, centre crop,
  range [-1, 1].
* ``unit_square_resize``: DINO-WM, TS on top-down frames; NWM and RAE-NWM training; RAE-NWM
  planning -> squash to 224 x 224, range [-1, 1]. NWM planned with ``antialias=False``.
* ``area_downsample``: GCIQL, GCBC -> exact 5 x 5 box mean to 48 x 64, uint8.
"""

from __future__ import annotations

from functools import partial
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from einops import pack, reduce, unpack
from torch import Tensor

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

FrameTransform = Callable[[Tensor], Tensor]


def _check_frames(frames: Tensor) -> None:
    if frames.ndim < 3 or frames.shape[-3] != 3:
        raise ValueError(f"expected (..., 3, H, W) frames, got shape {tuple(frames.shape)}")


def center_crop_box(height: int, width: int, size: tuple[int, int]) -> tuple[int, int]:
    """``(top, left)`` of a centred ``size`` crop of a ``height x width`` image.

    torchvision's rule: ``round((height - h) / 2)`` with Python's round-half-to-even. Unlike
    torchvision (which zero-pads), a crop larger than the image is refused.
    """
    h, w = size
    if height < h or width < w:
        raise ValueError(f"cannot crop {h}x{w} out of a {height}x{width} frame")
    return int(round((height - h) / 2.0)), int(round((width - w) / 2.0))


def _resize(x: Tensor, size: tuple[int, int], antialias: bool) -> Tensor:
    """Bilinear resize of ``(..., 3, H, W)`` float frames (``torch.nn.functional.interpolate``)."""
    flat, packed = pack([x], "* c h w")
    out = F.interpolate(flat, size=size, mode="bilinear", align_corners=False, antialias=antialias)
    return unpack(out, packed, "* c h w")[0]


def imagenet_center_crop(frames: Tensor, size: tuple[int, int] = (224, 308)) -> Tensor:
    """JEPath / JEPA-WM input: centre crop, then ImageNet normalisation.

    Args:
        frames: ``(..., 3, H, W)`` uint8.
        size: ``(h, w)`` of the crop (``(224, 308)``: 16 x 22 patches of 14 pixels).

    Returns:
        ``(..., 3, h, w)`` float32, ``(x / 255 - mean) / std`` per channel.
    """
    _check_frames(frames)
    if frames.dtype != torch.uint8:
        raise TypeError(f"imagenet_center_crop expects uint8 frames, got {frames.dtype}")
    top, left = center_crop_box(frames.shape[-2], frames.shape[-1], size)
    x = frames[..., top : top + size[0], left : left + size[1]]
    # mul(1 / 255), not / 255: torchvision's uint8 -> float conversion, which the paper's runs
    # used; the two differ in the last bit.
    x = x.float().mul(1.0 / 255.0)
    mean = torch.tensor(IMAGENET_MEAN, dtype=x.dtype, device=x.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=x.dtype, device=x.device).view(3, 1, 1)
    return (x - mean) / std


def _unit_range(frames: Tensor) -> Tensor:
    """uint8 -> float32 in [0, 1] by true division on the CPU; a float input is returned as is."""
    _check_frames(frames)
    if frames.dtype == torch.uint8:
        # Divided on the CPU even for frames on a GPU: CUDA divides by a scalar by multiplying with
        # its reciprocal, which is one ulp off for 126 of the 256 levels. The training data and
        # the planning runs of DINO-WM, TS and RAE-NWM divided on the CPU.
        return (frames.cpu() / 255.0).to(frames.device)
    if not frames.is_floating_point():
        raise TypeError(f"expected uint8 or float frames, got {frames.dtype}")
    return frames


def unit_resize_crop(frames: Tensor, size: tuple[int, int] = (224, 224)) -> Tensor:
    """DINO-WM / TS first-person input: short side to ``size``, centre crop, range [-1, 1].

    The short side is resized to the crop side (bilinear, antialiased), the long side to
    ``int(side * long / short)`` (240 x 320 -> 224 x 298), then the centre square is kept
    (columns 37..260) and mapped to [-1, 1] by ``(x - 0.5) / 0.5``.

    A uint8 input is divided by 255 on the CPU whatever its device (the dataloader and the
    paper's planning runs did so), then the rest runs on the input's device.

    Args:
        frames: ``(..., 3, H, W)`` uint8, or float in [0, 1].
        size: square output size ``(s, s)``.

    Returns:
        ``(..., 3, s, s)`` float32 in [-1, 1].
    """
    if size[0] != size[1]:
        raise ValueError(f"unit_resize_crop produces a square, got size {size}")
    x = _unit_range(frames)
    side = size[0]
    height, width = x.shape[-2], x.shape[-1]
    if height <= width:
        resized = (side, int(side * width / height))
    else:
        resized = (int(side * height / width), side)
    x = _resize(x, resized, antialias=True)
    top, left = center_crop_box(resized[0], resized[1], size)
    x = x[..., top : top + side, left : left + side]
    return (x - 0.5) / 0.5


def unit_square_resize(
    frames: Tensor, size: tuple[int, int] = (224, 224), antialias: bool = True
) -> Tensor:
    """Squash the whole frame to ``size`` (no crop, aspect ratio not kept), range [-1, 1].

    The DINO-WM / TS top-down input (``antialias=True``), and the NWM / RAE-NWM input: their
    ``x * 2 - 1`` equals ``(x - 0.5) / 0.5`` bit for bit, since both are the rounding of the
    exact value ``2x - 1``. NWM planned with ``antialias=False``.

    Args:
        frames: ``(..., 3, H, W)`` uint8, or float in [0, 1].
        size: ``(h, w)`` of the output.
        antialias: antialiased bilinear resize (``torch.nn.functional.interpolate``).

    Returns:
        ``(..., 3, h, w)`` float32 in [-1, 1].
    """
    x = _resize(_unit_range(frames), tuple(size), antialias=antialias)
    return (x - 0.5) / 0.5


def area_downsample(frames: Tensor, size: tuple[int, int] = (48, 64)) -> Tensor:
    """Exact box-mean downsampling by an integer factor, rounded to nearest (uint8 -> uint8).

    The policies' observation: 240 x 320 -> 48 x 64 is the mean of each 5 x 5 block,
    ``(sum + 12) // 25``. With an odd block area no tie can occur, and the result equals OpenCV's
    ``INTER_AREA`` resize used to build the policies' training data.

    Args:
        frames: ``(..., 3, H, W)`` uint8 with ``H``, ``W`` integer multiples of ``size``.
        size: ``(h, w)`` of the output.

    Returns:
        ``(..., 3, h, w)`` uint8.
    """
    _check_frames(frames)
    if frames.dtype != torch.uint8:
        raise TypeError(f"area_downsample expects uint8 frames, got {frames.dtype}")
    height, width = frames.shape[-2], frames.shape[-1]
    h, w = size
    if height % h or width % w or height // h != width // w:
        raise ValueError(f"{height}x{width} -> {h}x{w} is not one integer box size per axis")
    k = height // h
    if k % 2 == 0:
        raise ValueError(f"box size {k} is even: rounding to nearest would have ties")
    sums = reduce(frames.to(torch.int32), "... c (h kh) (w kw) -> ... c h w", "sum", kh=k, kw=k)
    return torch.div(sums + (k * k) // 2, k * k, rounding_mode="floor").to(torch.uint8)


#: Registry used by ``DataSpec.frame_transform``: name -> ``f(frames, size=...)``.
FRAME_TRANSFORMS: dict[str, Callable[..., Tensor]] = {
    "imagenet_center_crop": imagenet_center_crop,
    "unit_resize_crop": unit_resize_crop,
    "unit_square_resize": unit_square_resize,
    "area_downsample": area_downsample,
}


def make_frame_transform(
    name: Optional[str], size: Optional[tuple[int, int]] = None
) -> Optional[FrameTransform]:
    """The registered transform ``name`` with its output ``size`` bound (``None`` -> ``None``).

    The result is picklable, so it can be handed to dataloader worker processes.
    """
    if name is None:
        return None
    if name not in FRAME_TRANSFORMS:
        raise KeyError(f"unknown frame transform {name!r}; available: {sorted(FRAME_TRANSFORMS)}")
    if size is None:
        return FRAME_TRANSFORMS[name]
    return partial(FRAME_TRANSFORMS[name], size=tuple(int(v) for v in size))
