"""Evaluation options: what the agent is shown or told, never what the engine does.

* **Black frames**: every frame handed to the agent is replaced by an all-black one of the same
  shape (zeros BEFORE the model's own preprocessing). Poses, the goal and the executed
  trajectory are untouched. This probes how much an agent relies on the image; the model was not
  trained without vision.
* **Pose noise**: Gaussian noise on the pose a planner is told at each decision (the anchor its
  imagined motions are integrated from). The engine pose, and with it the recorded trajectory
  and the spawn check, stay exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

#: Third word of the pose-noise seed ``[seed, pair_idx, tag]``: a stream of its own, never shared
#: with the planner's or any other consumer of the run seed.
POSE_NOISE_STREAM = 0x7E57A9


@dataclass(frozen=True)
class Options:
    """Options of an evaluation run (all off by default: the paper's main protocol).

    Attributes:
        black_frames: feed all-black frames to the agent.
        pose_noise_position: standard deviation of the noise on the anchor's x and y, in world
            units.
        pose_noise_yaw: standard deviation of the noise on the anchor's heading, in degrees.
    """

    black_frames: bool = False
    pose_noise_position: float = 0.0
    pose_noise_yaw: float = 0.0

    def __post_init__(self) -> None:
        for name in ("pose_noise_position", "pose_noise_yaw"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be a finite number >= 0, got {value}")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "Options":
        """Build from ``{"black_frames": bool, "pose_noise": {"position": std, "yaw": std}}``."""
        unknown = set(cfg) - {"black_frames", "pose_noise"}
        if unknown:
            raise KeyError(f"unknown evaluation options {sorted(unknown)}")
        noise = cfg["pose_noise"]
        return cls(
            black_frames=bool(cfg["black_frames"]),
            pose_noise_position=float(noise["position"]),
            pose_noise_yaw=float(noise["yaw"]),
        )

    @property
    def pose_noise(self) -> bool:
        """Whether the anchor pose is perturbed."""
        return self.pose_noise_position > 0.0 or self.pose_noise_yaw > 0.0

    def check(self, *, reads_anchor: bool, needs_context_poses: bool, seed: int) -> None:
        """Refuse pose noise where it would do nothing, or only half of what it says.

        Args:
            reads_anchor: the agent integrates imagined motion from the anchor pose.
            needs_context_poses: the agent is also fed the true pose of every context frame.
            seed: run seed (the noise stream is derived from it).
        """
        if not self.pose_noise:
            return
        if not reads_anchor:
            raise ValueError(
                "pose noise perturbs the pose a planner integrates its imagined motion from; "
                "this agent reads no such anchor (a policy, or a cost without position term)"
            )
        if needs_context_poses:
            raise ValueError(
                "pose noise is not defined for a model that is fed the pose of its context "
                "frames: they would stay exact while only the anchor is noisy"
            )
        if seed < 0:
            raise ValueError(f"pose noise derives its random stream from the seed, got {seed} < 0")

    def to_dict(self) -> dict[str, Any]:
        """The options as plain values (stored in the run description)."""
        return {
            "black_frames": self.black_frames,
            "pose_noise": {"position": self.pose_noise_position, "yaw": self.pose_noise_yaw},
        }


class PoseNoise:
    """Noise on the anchor pose of one episode.

    The stream is seeded by ``[seed, pair_idx, POSE_NOISE_STREAM]`` at the start of the episode,
    so a pair's noise does not depend on the pairs run before it, and none of the global random
    streams (python, numpy, torch) is touched.
    """

    def __init__(self, seed: int, pair_idx: int, position_std: float, yaw_std: float) -> None:
        self.position_std = float(position_std)
        self.yaw_std = float(yaw_std)
        self.rng = np.random.default_rng([int(seed), int(pair_idx), POSE_NOISE_STREAM])
        #: One ``(dx, dy, dyaw)`` per call of :meth:`perturb`.
        self.draws: list[tuple[float, float, float]] = []

    def perturb(self, pose: tuple[float, float, float]) -> tuple[float, float, float]:
        """Noisy ``(x, y, yaw)`` for a true pose; the heading stays in ``[0, 360)``.

        x, y and yaw are drawn in that order at every call, also when a standard deviation is 0,
        so two noise levels share the draws of the component they have in common.
        """
        x, y, yaw = (float(v) for v in pose)
        dx = float(self.rng.normal(0.0, self.position_std))
        dy = float(self.rng.normal(0.0, self.position_std))
        dyaw = float(self.rng.normal(0.0, self.yaw_std))
        noisy_yaw = (yaw + dyaw) % 360.0
        if noisy_yaw >= 360.0:  # a tiny negative angle rounds up to 360.0 under the modulo
            noisy_yaw = 0.0
        self.draws.append((dx, dy, dyaw))
        return (x + dx, y + dy, noisy_yaw)

