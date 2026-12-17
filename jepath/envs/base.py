"""The environment interface shared by ViZDoom, DeepMind Lab and ProcTHOR.

An environment is a first-person simulator driven by integer actions from one action table. The
data collector, the pair builder and the evaluation runner only use this interface, so they are
engine-blind. The top-down view is not an engine feature: it is drawn from the walkable mask and
the pose by :class:`jepath.envs.topdown.TopDownRenderer`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NamedTuple, Optional, Protocol, Union, runtime_checkable

import numpy as np


class Pose(NamedTuple):
    """Agent pose: world units, heading in degrees in [0, 360), counter-clockwise from +x."""

    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class SpawnPolicy:
    """What the runner does when replaying the recorded approach does not land on the start pose.

    ``on_miss="raise"`` stops the run (deterministic engines: a miss means the pairs file does not
    describe this map); ``"snap"`` teleports to the exact start pose and goes on.
    """

    tol_units: float = 1.0
    tol_deg: float = 1.0
    on_miss: Literal["raise", "snap"] = "raise"


class RestoreError(RuntimeError):
    """The engine did not land on the pose it was asked to restore."""


@runtime_checkable
class NavEnv(Protocol):
    """A navigation environment.

    Attributes:
        engine: ``"vizdoom"``, ``"dmlab"`` or ``"procthor"``.
        scenario: name of the map, maze or house.
        action_table: ``(num_actions, num_buttons)`` 0/1 array; row ``a`` lists the buttons of
            action ``a``.
        num_actions: number of actions (19 for the navigation table).
        frame_skip: engine sub-steps per action.
        frame_size: ``(height, width)`` of :meth:`frame`.
        spawn_policy: see :class:`SpawnPolicy`.
    """

    engine: str
    scenario: str
    action_table: np.ndarray
    num_actions: int
    frame_skip: int
    frame_size: tuple[int, int]
    spawn_policy: SpawnPolicy

    def reset(self, warmup: Optional[int] = None) -> None:
        """Start a new episode and run the engine's idle warm-up (``warmup`` sub-steps)."""

    def restore(self, x: float, y: float, yaw: float, vx: float = 0.0, vy: float = 0.0) -> Pose:
        """Teleport to a pose with a given velocity; raises :class:`RestoreError` on a miss."""

    def step(self, action: int) -> None:
        """Execute one action (``frame_skip`` engine sub-steps)."""

    def idle(self, substeps: int) -> None:
        """Advance the engine with no input."""

    def pose(self) -> Pose:
        """Current pose."""

    def velocity(self) -> tuple[float, float]:
        """Current planar velocity ``(vx, vy)``, in the engine's own unit: world units per tic
        (ViZDoom), per second of game time (DeepMind Lab); always zero (AI2-THOR)."""

    def state_row(self) -> dict[str, Union[int, float]]:
        """The state variables stored with a dataset frame.

        Keys, in order: ``health, armor, ammo2`` (ints), ``position_x, position_y, position_z,
        angle, pitch, roll`` (floats, as the engine reports them).
        """

    def frame(self) -> np.ndarray:
        """Current first-person view, ``(height, width, 3)`` uint8 RGB (a copy)."""

    def episode_finished(self) -> bool:
        """Whether the engine ended the episode (no frame can be read any more)."""

    def close(self) -> None:
        """Release the engine."""
