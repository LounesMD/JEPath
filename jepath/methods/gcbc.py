"""GCBC: goal-conditioned behaviour cloning, and the observation of the whole policy family.

The goal-conditioned policies of the paper (GCBC here, GCIQL and Blind-GCIQL in ``gciql.py``) map
one observation and a goal to an action, with no model of the world and no planning. They are
evaluated greedily, one action per observation, by the same runner as the planners.

Observation (built the same way for training transitions and for live frames, up to the last bit
of the heading, see :func:`observation_vector`):

* the frame, 240 x 320 -> 48 x 64 by an exact 5 x 5 box mean (``area_downsample``), uint8;
* a 6-d vector ``[x_n, y_n, sin(yaw), cos(yaw), gx_n, gy_n]``: the agent's position and the goal
  position under the min-max affine of the training poses (``stats["pose_minmax"]``, stored in the
  checkpoint; ``x_n = (x - offset) / scale`` maps the box to [-1, 1]) and the agent's heading.

Training data are hindsight-relabelled transitions from
:class:`~jepath.data.dataloader.TransitionSampler`: a window of 10 consecutive records of one
episode, its last position is the goal and the state is one of the 9 records before it. Frames are
shifted by up to 4 pixels (:class:`~jepath.nn.goal_net.RandomShift`). GCBC fits the dataset action
with a cross-entropy loss.

``blind`` (a model setting, also an attribute that can be switched on a loaded policy) shows the
policy all-black frames when it ACTS; training is unchanged. The paper's Blind-GCIQL row is the
GCIQL network evaluated this way.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from jepath.data.stats import minmax_affine
from jepath.data.transforms import area_downsample
from jepath.methods.base import Policy
from jepath.nn.goal_net import GoalNet, RandomShift, frames_to_float

#: Size of the goal vector ``[x_n, y_n, sin, cos, gx_n, gy_n]``.
VECTOR_DIM = 6


def pose_affine(stats: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """``(offset, scale)``, float32 ``(2,)`` each, of the pose box ``stats["pose_minmax"]``."""
    offset, scale = minmax_affine(stats)
    return np.asarray(offset, dtype=np.float32), np.asarray(scale, dtype=np.float32)


def goal_vectors(
    poses: np.ndarray, goal_xy: np.ndarray, offset: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    """Goal vectors of a batch of training transitions.

    Args:
        poses: ``(B, 3)`` float32 ``(x, y, yaw)`` in world units and degrees.
        goal_xy: ``(B, 2)`` float32 goal positions, world units.
        offset, scale: float32 ``(2,)`` pose affine (:func:`pose_affine`).

    Returns:
        ``(B, 6)`` float32 ``[x_n, y_n, sin(yaw), cos(yaw), gx_n, gy_n]``.
    """
    # float32 numpy throughout (sine and cosine included): the paper's training vectors.
    yaw = np.deg2rad(poses[:, 2])
    return np.concatenate(
        [
            (poses[:, :2] - offset) / scale,
            np.sin(yaw)[:, None],
            np.cos(yaw)[:, None],
            (goal_xy - offset) / scale,
        ],
        axis=1,
    )


def observation_vector(
    pose: tuple[float, float, float],
    goal_xy: tuple[float, float],
    offset: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """Goal vector of one live observation, ``(6,)`` float32.

    ``pose`` ``(x, y, yaw in degrees)`` and ``goal_xy`` are python floats (the engine's float64
    readings). The positions are rounded to float32 before the affine, as in training; the sine
    and cosine of the heading are computed in float64 and then rounded, as the paper's evaluator
    did (this differs from the training vectors in the last bit, and is what reproduces the
    published trajectories).
    """
    x, y, yaw_deg = pose
    yaw = np.deg2rad(float(yaw_deg))
    position = np.array([x, y], dtype=np.float32)
    goal = np.array(goal_xy, dtype=np.float32)
    heading = np.array([np.sin(yaw), np.cos(yaw)], dtype=np.float32)
    return np.concatenate([(position - offset) / scale, heading, (goal - offset) / scale])


def chosen(values: Tensor, actions: Tensor) -> Tensor:
    """``values[b, actions[b]]``: ``(B, A)`` and ``(B, 1)`` int64 -> ``(B,)``."""
    return values.gather(-1, actions).squeeze(-1)


def adam(params: Any, optim: Mapping[str, Any]) -> torch.optim.Adam:
    """Adam with the ``optim:`` block's learning rate, betas and epsilon (no weight decay)."""
    beta1, beta2 = optim["betas"]
    return torch.optim.Adam(
        params, lr=float(optim["lr"]), betas=(float(beta1), float(beta2)), eps=float(optim["eps"])
    )


class GCBC(Policy):
    """Goal-conditioned behaviour cloning: one :class:`~jepath.nn.goal_net.GoalNet` actor.

    Configuration (``configs/methods/gcbc.yaml``): ``model`` (``num_actions``, ``frame_size``,
    ``width``, ``feature_dim``, ``hidden_dim``, ``blind``), ``loss.augment_pad`` (0 = no shift),
    ``optim`` (``lr``, ``betas``, ``eps``). Statistics: ``pose_minmax``.
    """

    name = "gcbc"

    def __init__(self, cfg: Mapping[str, Any], stats: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(cfg, stats)
        if "pose_minmax" not in self.stats:
            raise KeyError(f"{self.name} needs the pose box stats['pose_minmax']")
        model = cfg["model"]
        self.num_actions = int(model["num_actions"])
        self.frame_size = (int(model["frame_size"][0]), int(model["frame_size"][1]))
        self.blind = bool(model["blind"])
        self.offset, self.scale = pose_affine(self.stats)
        pad = int(cfg["loss"]["augment_pad"])
        self.shift = RandomShift(pad) if pad > 0 else None
        self.actor = self.goal_net(self.num_actions)

    def goal_net(self, out_dim: int) -> GoalNet:
        """A fresh network of the family with ``out_dim`` outputs."""
        model = self.cfg["model"]
        return GoalNet(
            out_dim,
            VECTOR_DIM,
            self.frame_size,
            int(model["width"]),
            int(model["feature_dim"]),
            int(model["hidden_dim"]),
        )

    @property
    def device(self) -> torch.device:
        """Device of the networks."""
        return next(self.actor.parameters()).device

    def checkpoint_stats(self) -> dict[str, Any]:
        """The pose box, the only statistic a policy needs at evaluation."""
        box = self.stats["pose_minmax"]
        return {"pose_minmax": {"min": list(box["min"]), "max": list(box["max"])}}

    # ------------------------------------------------------------------ acting
    def observation(
        self, frame: np.ndarray, pose: tuple[float, float, float], goal_xy: tuple[float, float]
    ) -> tuple[Tensor, Tensor]:
        """Network inputs of one decision, on the policy's device.

        Args:
            frame: ``(240, 320, 3)`` uint8 RGB, the engine's screen.
            pose: ``(x, y, yaw)`` of the agent, python floats (world units, degrees).
            goal_xy: goal position, python floats.

        Returns:
            ``(1, h, w, 3)`` uint8 frame (zeros when :attr:`blind`) and ``(1, 6)`` float32 vector.
        """
        image = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1)
        small = area_downsample(image, self.frame_size).permute(1, 2, 0).contiguous()
        if self.blind:
            small = torch.zeros_like(small)
        vector = observation_vector(pose, goal_xy, self.offset, self.scale)
        return small[None].to(self.device), torch.from_numpy(vector)[None].to(self.device)

    @torch.no_grad()
    def act(
        self, frame: np.ndarray, pose: tuple[float, float, float], goal_xy: tuple[float, float]
    ) -> int:
        """Greedy action for one observation (see :meth:`observation`).

        One observation per forward pass on purpose: inside a batch the convolutions run other
        kernels and the logits move by up to a few 1e-3 (an argmax between two logits that
        close could flip).
        """
        pixels, vector = self.observation(frame, pose, goal_xy)
        logits = self.actor(frames_to_float(pixels), vector)
        return int(logits[0].argmax())

    # ------------------------------------------------------------------ training
    def transition_inputs(self, batch: Mapping[str, Any]) -> dict[str, Tensor]:
        """Network inputs of a :class:`~jepath.data.dataloader.TransitionSampler` batch.

        Returns ``frames`` and ``next_frames`` ``(B, 3, h, w)`` float32 in [0, 1] (shifted when
        the augmentation is on), ``vector`` ``(B, 6)`` float32 and ``action`` ``(B,)`` int64, on
        the device of the batch's frames.
        """
        frames = frames_to_float(batch["frames"])
        next_frames = frames_to_float(batch["next_frames"])
        if self.shift is not None:
            # Both frames are shifted, in this order, also for GCBC, which reads only the first:
            # the paper's runs drew the two shifts of every batch.
            frames, next_frames = self.shift(frames), self.shift(next_frames)
        device = frames.device
        vector = goal_vectors(batch["pose"], batch["goal_pose"][:, :2], self.offset, self.scale)
        return {
            "frames": frames,
            "next_frames": next_frames,
            "vector": torch.from_numpy(vector).to(device),
            "action": torch.from_numpy(batch["action"]).to(device),
        }

    def losses(self, batch: Mapping[str, Any]) -> dict[str, Tensor]:
        """``{"actor": cross-entropy of the actor's logits against the dataset action}``."""
        inputs = self.transition_inputs(batch)
        logits = self.actor(inputs["frames"], inputs["vector"])
        return {"actor": F.cross_entropy(logits, inputs["action"])}

    def configure_optimizers(self, cfg: Mapping[str, Any]) -> dict[str, torch.optim.Optimizer]:
        return {"actor": adam(self.actor.parameters(), cfg["optim"])}

    @torch.no_grad()
    def validation_metrics(self, batch: Mapping[str, Any]) -> dict[str, float]:
        """Diagnostics on held-out transitions (no augmentation): the share of transitions whose
        greedy action is the dataset action."""
        pixels = frames_to_float(batch["frames"])
        vector = goal_vectors(batch["pose"], batch["goal_pose"][:, :2], self.offset, self.scale)
        logits = self.actor(pixels, torch.from_numpy(vector).to(pixels.device))
        agree = logits.argmax(-1).cpu().numpy() == batch["action"]
        return {"action_agreement": float(agree.mean())}
