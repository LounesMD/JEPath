"""Pose algebra: ego-motion between consecutive poses, and its integration (dead reckoning).

A pose is ``(x, y, yaw)``: world units and degrees counter-clockwise from +x. The ego-motion of
the step from pose ``t`` to pose ``t + 1`` is expressed in the body frame of the pose being LEFT
(x forward, y to the left)::

    [dx_body / sigma_x, dy_body / sigma_y, sin(dyaw), cos(dyaw)]

``sigma`` is the standard deviation of the per-step body-frame displacement on the training set.
The targets are divided by it but not centred, so zero stays "no motion". It only scales the
regression target: any fixed value round-trips exactly through :func:`integrate_ego_motion`.

These functions are the training target of JEPath, the dead reckoning of its planner and the
odometry evaluation.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor


def ego_motion(poses: Tensor, sigma: Sequence[float]) -> Tensor:
    """Per-step ego-motion of a pose sequence.

    Args:
        poses: ``(..., T, 3)`` float32 world poses ``(x, y, yaw_deg)``.
        sigma: ``(sigma_x, sigma_y)`` scale of the body-frame displacement, world units.

    Returns:
        ``(..., T - 1, 4)``; entry ``t`` describes the step from pose ``t`` to pose ``t + 1``.
    """
    x, y = poses[..., 0], poses[..., 1]
    yaw = torch.deg2rad(poses[..., 2])
    sin, cos = torch.sin(yaw), torch.cos(yaw)

    dx = x[..., 1:] - x[..., :-1]
    dy = y[..., 1:] - y[..., :-1]
    # Rotate the world displacement into the body frame of the pose being left.
    sin0, cos0 = sin[..., :-1], cos[..., :-1]
    dx_body = cos0 * dx + sin0 * dy
    dy_body = -sin0 * dx + cos0 * dy
    # Heading change from the angle-difference identities: no wrap-around to handle.
    sin1, cos1 = sin[..., 1:], cos[..., 1:]
    sin_dyaw = sin1 * cos0 - cos1 * sin0
    cos_dyaw = cos1 * cos0 + sin1 * sin0
    return torch.stack([dx_body / sigma[0], dy_body / sigma[1], sin_dyaw, cos_dyaw], dim=-1)


def integrate_ego_motion(anchor: Tensor, motions: Tensor, sigma: Sequence[float]) -> Tensor:
    """Chain per-step ego-motions from an anchor pose; the inverse of :func:`ego_motion`.

    Args:
        anchor: ``(B, 3)`` world pose ``(x, y, yaw_deg)`` the first step starts from.
        motions: ``(B, T, 4)`` ego-motions, displacement still divided by ``sigma``.
        sigma: the scale the motions were normalised with.

    Returns:
        ``(B, T + 1, 3)`` world poses; ``[:, 0]`` is the anchor. The yaw is cumulative (not
        wrapped to [0, 360)).
    """
    start_x, start_y = anchor[:, 0], anchor[:, 1]
    start_yaw = torch.deg2rad(anchor[:, 2])

    # atan2 ignores the radius, so a (sin, cos) prediction off the unit circle keeps its heading.
    dyaw = torch.atan2(motions[..., 2], motions[..., 3])
    yaw_after = start_yaw[:, None] + torch.cumsum(dyaw, dim=1)
    # Step t is expressed in the body frame of the pose BEFORE the step.
    yaw_before = torch.cat([start_yaw[:, None], yaw_after[:, :-1]], dim=1)

    dx_body = motions[..., 0] * sigma[0]
    dy_body = motions[..., 1] * sigma[1]
    dx = dx_body * torch.cos(yaw_before) - dy_body * torch.sin(yaw_before)
    dy = dx_body * torch.sin(yaw_before) + dy_body * torch.cos(yaw_before)

    x = torch.cat([start_x[:, None], start_x[:, None] + torch.cumsum(dx, dim=1)], dim=1)
    y = torch.cat([start_y[:, None], start_y[:, None] + torch.cumsum(dy, dim=1)], dim=1)
    yaw = torch.rad2deg(torch.cat([start_yaw[:, None], yaw_after], dim=1))
    return torch.stack([x, y, yaw], dim=-1)


def wrap_deg(angle: Tensor) -> Tensor:
    """Wrap angles in degrees to ``[-180, 180)``."""
    return (angle + 180.0) % 360.0 - 180.0
