"""Ego-motion targets and their integration (dead reckoning)."""

from __future__ import annotations

import math

import pytest
import torch

from jepath.geometry import ego_motion, integrate_ego_motion, wrap_deg

SIGMA = (21.12, 23.33)


def random_walk(batch: int = 5, steps: int = 12, seed: int = 0) -> torch.Tensor:
    """``(batch, steps, 3)`` float64 poses: random headings and displacements."""
    generator = torch.Generator().manual_seed(seed)
    yaw = torch.cumsum(torch.randn(batch, steps, generator=generator) * 20.0, dim=1) % 360.0
    xy = torch.cumsum(torch.randn(batch, steps, 2, generator=generator) * 40.0, dim=1) + 500.0
    return torch.cat([xy, yaw[..., None]], dim=-1).double()


def test_round_trip():
    poses = random_walk()
    motions = ego_motion(poses, SIGMA)
    assert motions.shape == (5, 11, 4)
    path = integrate_ego_motion(poses[:, 0], motions, SIGMA)
    assert path.shape == (5, 12, 3)
    torch.testing.assert_close(path[..., :2], poses[..., :2], rtol=0, atol=1e-9)
    assert wrap_deg(path[..., 2] - poses[..., 2]).abs().max() < 1e-9


@pytest.mark.parametrize(
    "yaw, step, expected",
    [
        (90.0, (0.0, 10.0), (10.0, 0.0)),  # forward along the heading
        (0.0, (0.0, 10.0), (0.0, 10.0)),  # to the left of the heading: +y in the body frame
        (180.0, (10.0, 0.0), (-10.0, 0.0)),  # backward
    ],
)
def test_body_frame(yaw, step, expected):
    poses = torch.tensor([[[0.0, 0.0, yaw], [step[0], step[1], yaw]]], dtype=torch.float64)
    motion = ego_motion(poses, (1.0, 1.0))[0, 0]
    torch.testing.assert_close(motion, torch.tensor([*expected, 0.0, 1.0], dtype=torch.float64))


def test_turn_and_scale():
    poses = torch.tensor([[[3.0, 4.0, 350.0], [3.0 + 21.12, 4.0, 20.0]]], dtype=torch.float64)
    motion = ego_motion(poses, SIGMA)[0, 0]
    rad = math.radians(30.0)  # 350 -> 20 degrees: +30, across the wrap
    assert motion[2].item() == pytest.approx(math.sin(rad), abs=1e-12)
    assert motion[3].item() == pytest.approx(math.cos(rad), abs=1e-12)
    yaw0 = math.radians(350.0)
    assert motion[0].item() == pytest.approx(math.cos(yaw0), abs=1e-12)  # 21.12 / sigma_x
    assert motion[1].item() == pytest.approx(-math.sin(yaw0) * 21.12 / 23.33, abs=1e-12)


def test_heading_ignores_the_radius():
    """A (sin, cos) prediction off the unit circle keeps its heading: atan2 decoding."""
    poses = random_walk(seed=3)
    motions = ego_motion(poses, SIGMA)
    shrunk = motions.clone()
    shrunk[..., 2:] *= 0.6
    a = integrate_ego_motion(poses[:, 0], motions, SIGMA)
    b = integrate_ego_motion(poses[:, 0], shrunk, SIGMA)
    torch.testing.assert_close(a, b, rtol=0, atol=1e-9)


def test_leading_dimensions_and_zero_motion():
    still = torch.full((2, 3, 6, 3), 7.0)
    motion = ego_motion(still, SIGMA)
    assert motion.shape == (2, 3, 5, 4)
    assert torch.equal(motion, torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(2, 3, 5, 4))


def test_yaw_is_unwrapped():
    anchor = torch.tensor([[0.0, 0.0, 350.0]])
    turn = torch.tensor([math.sin(math.radians(30.0)), math.cos(math.radians(30.0))])
    motions = torch.cat([torch.zeros(1, 3, 2), turn.expand(1, 3, 2)], dim=-1)
    yaw = integrate_ego_motion(anchor, motions, SIGMA)[0, :, 2]
    torch.testing.assert_close(yaw, torch.tensor([350.0, 380.0, 410.0, 440.0]))


def test_wrap_deg():
    angles = torch.tensor([-540.0, -180.0, -1.0, 0.0, 179.0, 180.0, 359.0, 721.0])
    expected = torch.tensor([-180.0, -180.0, -1.0, 0.0, 179.0, -180.0, -1.0, 1.0])
    assert torch.equal(wrap_deg(angles), expected)
