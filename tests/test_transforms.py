"""Frame transforms: shapes, exact arithmetic, and agreement with the torchvision pipelines."""

from __future__ import annotations

import pickle

import pytest
import torch
import torch.nn.functional as F
from torchvision import transforms as T

from jepath.data.transforms import (
    FRAME_TRANSFORMS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    area_downsample,
    center_crop_box,
    imagenet_center_crop,
    make_frame_transform,
    unit_resize_crop,
    unit_square_resize,
)


@pytest.fixture
def frames() -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randint(0, 256, (2, 5, 3, 240, 320), dtype=torch.uint8, generator=generator)


def test_center_crop_box_rule():
    assert center_crop_box(240, 320, (224, 308)) == (8, 6)
    assert center_crop_box(224, 298, (224, 224)) == (0, 37)
    # Python's round: half to even, as torchvision.
    assert center_crop_box(241, 320, (224, 308)) == (8, 6)
    assert center_crop_box(243, 320, (224, 308)) == (10, 6)
    with pytest.raises(ValueError):
        center_crop_box(200, 320, (224, 308))


def test_imagenet_center_crop_exact(frames):
    out = imagenet_center_crop(frames)
    assert out.shape == (2, 5, 3, 224, 308) and out.dtype == torch.float32
    x = frames[..., 8:232, 6:314].float().mul(1.0 / 255.0)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    assert torch.equal(out, (x - mean) / std)


def test_imagenet_center_crop_matches_torchvision_v2(frames):
    from torchvision import tv_tensors
    from torchvision.transforms.v2 import functional as TF

    x = TF.to_dtype(tv_tensors.Image(frames[0]), dtype=torch.float32, scale=True)
    x = TF.center_crop(x, output_size=(224, 308))
    x = TF.normalize(x, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    assert torch.equal(imagenet_center_crop(frames[0]), x.as_subclass(torch.Tensor))


def test_imagenet_center_crop_refuses_float_and_small_frames(frames):
    with pytest.raises(TypeError):
        imagenet_center_crop(frames.float())
    with pytest.raises(ValueError):
        imagenet_center_crop(frames[..., :200, :])


def test_unit_resize_crop_matches_torchvision(frames):
    pipeline = T.Compose(
        [T.Resize(224), T.CenterCrop(224), T.Normalize([0.5] * 3, [0.5] * 3)]
    )
    reference = pipeline(frames[0] / 255.0)
    out = unit_resize_crop(frames[0])
    assert out.shape == (5, 3, 224, 224)
    assert torch.equal(out, reference)
    # Leading dimensions and a [0, 1] float input give the same result.
    assert torch.equal(unit_resize_crop(frames)[0], reference)
    assert torch.equal(unit_resize_crop(frames[0] / 255.0), reference)


def test_unit_square_resize_matches_torchvision_and_the_diffusion_form(frames):
    pipeline = T.Compose([T.Resize((224, 224)), T.Normalize([0.5] * 3, [0.5] * 3)])
    x01 = frames[0] / 255.0
    out = unit_square_resize(frames[0])
    assert torch.equal(out, pipeline(x01))
    # NWM / RAE-NWM write the same chain as x * 2 - 1: identical bits.
    resized = F.interpolate(
        x01, size=(224, 224), mode="bilinear", align_corners=False, antialias=True
    )
    assert torch.equal(out, resized * 2.0 - 1.0)
    no_aa = F.interpolate(x01, size=(224, 224), mode="bilinear", align_corners=False)
    assert torch.equal(unit_square_resize(frames[0], antialias=False), no_aa * 2.0 - 1.0)


def test_area_downsample_is_the_rounded_box_mean(frames):
    out = area_downsample(frames)
    assert out.shape == (2, 5, 3, 48, 64) and out.dtype == torch.uint8
    sums = frames.to(torch.int64).unflatten(-2, (48, 5)).unflatten(-1, (64, 5)).sum((-3, -1))
    assert torch.equal(out, ((sums + 12) // 25).to(torch.uint8))


def test_area_downsample_matches_opencv(frames):
    cv2 = pytest.importorskip("cv2")
    image = frames[0, 0].permute(1, 2, 0).contiguous().numpy()
    expected = cv2.resize(image, (64, 48), interpolation=cv2.INTER_AREA)
    assert (area_downsample(frames[0, 0]).permute(1, 2, 0).numpy() == expected).all()


def test_area_downsample_refuses_non_integer_or_even_boxes(frames):
    with pytest.raises(ValueError):
        area_downsample(frames, (50, 64))
    with pytest.raises(ValueError):
        area_downsample(frames, (120, 160))


def test_registry_and_partial_are_picklable(frames):
    assert set(FRAME_TRANSFORMS) == {
        "imagenet_center_crop",
        "unit_resize_crop",
        "unit_square_resize",
        "area_downsample",
    }
    transform = pickle.loads(pickle.dumps(make_frame_transform("imagenet_center_crop", [224, 308])))
    assert torch.equal(transform(frames), imagenet_center_crop(frames))
    assert make_frame_transform(None) is None
    with pytest.raises(KeyError):
        make_frame_transform("bicubic")


@pytest.mark.gpu
def test_uint8_frames_are_divided_on_the_cpu(frames):
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    on_gpu = frames[0].cuda()
    # CUDA's scalar division multiplies by the reciprocal: one ulp off for some levels.
    assert not torch.equal((on_gpu / 255.0).cpu(), frames[0] / 255.0)
    for transform in (unit_resize_crop, unit_square_resize):
        expected = transform((frames[0] / 255.0).cuda())
        assert torch.equal(transform(on_gpu), expected)
