"""The data collector: an expert that follows shortest paths in the engine, and its recordings.

Every episode is one route: a random start and a random goal on the walkable mask, the 8-connected
shortest path between them (:func:`jepath.envs.pathfinding.plan_path`), and a closed-loop
pure-pursuit controller that follows that path in the engine until the goal is within reach. Two
controllers, one per use:

* exploration (``Recipe(explore=True)``, the training datasets): the facing direction is decoupled
  from the direction of travel. A random facing target is held for 8 steps; among the moves that
  still carry the agent along the path (within :data:`DIVERSITY_MARGIN` degrees of the best one),
  an action is drawn with weights that favour rarely used actions and moves away from walls.
  Short idle bursts are mixed in, so that the datasets show the agent standing and coasting;
* greedy (``Recipe(explore=False)``, the routes the evaluation pairs are cut from): turn in place
  until facing the path, then always take the move that best follows it.

One ``numpy`` generator, seeded once, drives every random choice of a run, and the usage histogram
that weights the exploration covers every executed action of the run: an episode depends on all
the episodes (and rejected attempts) before it in the same run. A run is therefore reproduced
episode for episode only from its start, with the same seed. A rejected attempt (goal not reached,
stuck too often, teleport refused) is resampled; the RNG calls are kept in their original order,
which is part of the definition of the datasets.

Recording alignment (what the dataset loader relies on): table row ``t`` holds the state read
BEFORE action ``t`` and frame ``t`` is the screen AFTER it. The pose after the last action is in
the route record only.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence, Union

import numpy as np

from jepath.data.routes import POSE_DECIMALS, Route
from jepath.envs.actions import NAV_BUTTONS, NAV_TABLE
from jepath.envs.base import NavEnv, RestoreError
from jepath.envs.masks import WalkableMask
from jepath.envs.pathfinding import (
    plan_path,
    straight_line_clear,
    wall_clearance_cost,
    wall_distance_field,
)

log = logging.getLogger(__name__)

#: Idle engine sub-steps after every episode reset, before the teleport to the start pose (the
#: engines ignore input for a few sub-steps after a new episode).
WARMUP_SUBSTEPS = 16
#: Pure-pursuit lookahead, as a fraction of one action's nominal forward distance.
LOOKAHEAD_STEP_RATIO = 0.9
#: A move whose direction misses the path bearing by more than this (degrees) is not taken: the
#: agent turns in place instead.
MOVE_RESIDUAL_CUTOFF = 25.0
#: Stuck test: less than STUCK_MIN_DISP world units of motion over STUCK_WINDOW actions starts
#: RECOVERY_TURN_STEPS turns in place; more than MAX_RECOVERIES recoveries reject the attempt.
STUCK_WINDOW = 8
STUCK_MIN_DISP = 8.0
RECOVERY_TURN_STEPS = 2
MAX_RECOVERIES = 6
#: Start / goal pairs drawn per attempt before giving up when no pair has a blocked straight line.
MAX_PAIR_DRAWS = 2000
#: Turns held to measure the turn rate at the start of a run (the mean of the second half).
TURN_CALIBRATION_STEPS = 10
#: Additive A* cost per world unit of intrusion into the wall clearance band.
PLAN_CLEARANCE_WEIGHT = 0.05

#: Exploration controller: moves within this many degrees of the best one are candidates.
DIVERSITY_MARGIN = 30.0
#: Exploration controller: candidates whose next position is closer than this to a wall (world
#: units) are down-weighted in proportion, never below WALL_WEIGHT_FLOOR.
EXPLORE_WALL_CLEARANCE = 120.0
WALL_WEIGHT_FLOOR = 0.05
#: Exploration controller: steps a random facing target is held.
FACING_RESAMPLE_STEPS = 8
#: Exploration controller: an idle burst of 1..IDLE_BURST_MAX actions starts with probability
#: IDLE_PROB at each step; an episode opens with IDLE_START_LEN idle actions with probability
#: IDLE_START_PROB.
IDLE_PROB = 0.05
IDLE_BURST_MAX = 3
IDLE_START_PROB = 0.5
IDLE_START_LEN = 2

#: Forward distance of one ViZDoom engine tic (world units), the nominal speed the collector's
#: distances are sized from.
VIZDOOM_UNITS_PER_TIC = 16.66
#: ViZDoom tics per second.
VIZDOOM_TICRATE = 35.0
#: DeepMind Lab forward speed, world units per second of game time. The measured speed is 320;
#: this value, about 1 % higher, sized every distance the DMLab dataset was collected with.
DMLAB_UNITS_PER_SECOND = 324.0


@dataclass(frozen=True)
class Recipe:
    """How the routes of a run are drawn and followed.

    Attributes:
        explore: the exploration controller (training data) instead of the greedy one.
        min_dist: smallest straight-line start-goal distance, world units (``None``: the engine's
            default). Best effort: a start with no walkable cell that far gets the farthest ones.
        plan_wall_clearance: the planned path is pushed away from walls up to this distance,
            world units (``None``: the engine's default; 0: the plain shortest path).
        require_obstacle: keep only start / goal pairs whose straight line is blocked.
    """

    explore: bool
    min_dist: Optional[float] = None
    plan_wall_clearance: Optional[float] = None
    require_obstacle: bool = False


#: The training datasets (PDoom / ADoom, DMLab, ProcTHOR).
TRAINING = Recipe(explore=True, plan_wall_clearance=45.0)


@dataclass(frozen=True)
class EngineSettings:
    """Distances and rates of the collector on one engine, in its world units.

    Attributes:
        step_units: nominal forward distance of one action (sizes the step budget and the
            exploration controller's wall look-ahead).
        lookahead: pure-pursuit lookahead along the path.
        reach_radius: the goal is reached within this distance.
        min_dist: default smallest start-goal distance.
        plan_wall_clearance: default wall clearance of the planned path.
        obstacle_clearance: half-width of the corridor of the blocked-straight-line test (0 on
            ProcTHOR, whose walkable mask already keeps the body clear of the walls).
        start_heading: ``"random"``, or ``"path"`` (a greedy expert starts facing its path).
        fps: frame rate written in the videos (one frame per action).
    """

    step_units: float
    lookahead: float
    reach_radius: float
    min_dist: float
    plan_wall_clearance: float
    obstacle_clearance: float
    start_heading: str
    fps: float


def engine_settings(env: NavEnv) -> EngineSettings:
    """The collector's settings on the engine of ``env`` (and, on ProcTHOR, its house)."""
    skip = env.frame_skip
    if env.engine == "vizdoom":
        substep, fps = VIZDOOM_UNITS_PER_TIC, VIZDOOM_TICRATE / skip
        reach, min_dist, clearance, corridor, heading = 100.0, 1000.0, 0.0, 16.0, "random"
    elif env.engine == "dmlab":
        substep, fps = DMLAB_UNITS_PER_SECOND / env.config.fps, env.config.fps / skip
        reach, min_dist, clearance, corridor, heading = 100.0, 600.0, 40.0, 16.0, "path"
    elif env.engine == "procthor":
        # Sized in the house's own move (40 units), by the rules of an engine that cancels a
        # blocked move instead of sliding along the wall.
        move = env.config.step_m * env.config.units_per_meter
        substep, fps = float(move), float(env.config.fps)
        reach, min_dist = 1.5 * (move * skip), 10.0 * move  # min_dist: not scaled by the skip
        clearance, corridor, heading = 0.5 * env.config.units_per_meter, 0.0, "random"
    else:
        raise ValueError(f"no collector settings for engine {env.engine!r}")
    return EngineSettings(
        step_units=substep * skip,
        lookahead=LOOKAHEAD_STEP_RATIO * substep * skip,
        reach_radius=float(reach),
        min_dist=float(min_dist),
        plan_wall_clearance=float(clearance),
        obstacle_clearance=float(corridor),
        start_heading=heading,
        fps=float(fps),
    )


# ---------------------------------------------------------------------------------- geometry


def wrap_deg(angle: float) -> float:
    """An angle difference wrapped to [-180, 180)."""
    return (angle + 180.0) % 360.0 - 180.0


def wall_distance_at(wall_distance: np.ndarray, mask: WalkableMask, x: float, y: float) -> float:
    """Wall distance (world units) of the mask cell under ``(x, y)``, clamped to the grid."""
    col, row = mask.world_to_pixel(x, y)
    col = max(0, min(mask.w - 1, col))
    row = max(0, min(mask.h - 1, row))
    return float(wall_distance[row, col])


def sample_start(
    rng: np.random.Generator, mask: WalkableMask, rows: np.ndarray, cols: np.ndarray
) -> tuple[float, float]:
    """A uniformly drawn walkable cell (its minimum corner) whose surroundings are free.

    ``rows, cols`` = ``np.where(mask.mask)``: the draw indexes them in that row-major order.
    """
    for _ in range(1000):
        i = int(rng.integers(len(cols)))
        x, y = mask.pixel_to_world(int(cols[i]), int(rows[i]))
        if mask.is_safe(x, y):
            return x, y
    raise RuntimeError(f"{mask.name}: no safe walkable position found in 1000 draws")


def sample_goal(
    rng: np.random.Generator,
    mask: WalkableMask,
    cell_x: np.ndarray,
    cell_y: np.ndarray,
    x0: float,
    y0: float,
    min_dist: float,
) -> tuple[float, float]:
    """A walkable cell at least ``min_dist`` from ``(x0, y0)`` whose surroundings are free.

    The candidates are visited in one random permutation; the first safe one among the first 256
    is returned, else the first candidate. When no cell is that far, every cell is a candidate.

    Args:
        cell_x, cell_y: world coordinates of every walkable cell, in ``np.where`` order.
    """
    d2 = (cell_x - x0) ** 2 + (cell_y - y0) ** 2
    candidates = np.where(d2 >= min_dist * min_dist)[0]
    if len(candidates) == 0:
        candidates = np.arange(len(d2))
    order = rng.permutation(len(candidates))
    fallback = None
    for j in order[:256]:
        index = int(candidates[int(j)])
        x, y = float(cell_x[index]), float(cell_y[index])
        if fallback is None:
            fallback = (x, y)
        if mask.is_safe(x, y):
            return x, y
    return fallback


def path_start_heading(
    polyline: np.ndarray, arc: np.ndarray, x: float, y: float, lookahead: float
) -> float:
    """Heading (degrees in [0, 360)) facing the first point the pure-pursuit controller aims at."""
    window_end = int(np.searchsorted(arc, arc[0] + 2.0 * lookahead))
    window = polyline[0 : window_end + 1]
    progress = int(np.linalg.norm(window - (x, y), axis=1).argmin())
    target = int(np.searchsorted(arc, arc[progress] + lookahead))
    tx, ty = polyline[min(target, len(polyline) - 1)]
    heading = math.degrees(math.atan2(ty - y, tx - x)) % 360.0
    return 0.0 if heading >= 360.0 else heading


# ---------------------------------------------------------------------------------- controllers


@dataclass(frozen=True)
class Primitive:
    """Kinematic reading of one action.

    Attributes:
        action: index into the navigation table.
        move_offset: direction of translation relative to the facing, degrees counter-clockwise
            (0 forward, +90 strafe left), or ``None`` for no translation.
        turn: +1 turn left (counter-clockwise), -1 turn right, 0 none.
    """

    action: int
    move_offset: Optional[float]
    turn: int


def motion_primitives(
    table: np.ndarray = NAV_TABLE, buttons: Sequence[str] = NAV_BUTTONS
) -> list[Primitive]:
    """One :class:`Primitive` per row of the action table."""
    primitives = []
    for action, row in enumerate(table):
        pressed = {name for name, on in zip(buttons, row) if on}
        forward = ("MOVE_FORWARD" in pressed) - ("MOVE_BACKWARD" in pressed)
        left = ("MOVE_LEFT" in pressed) - ("MOVE_RIGHT" in pressed)
        turn = ("TURN_LEFT" in pressed) - ("TURN_RIGHT" in pressed)
        offset = math.degrees(math.atan2(left, forward)) if (forward or left) else None
        primitives.append(Primitive(action, offset, turn))
    return primitives


def turn_in_place(primitives: Sequence[Primitive], sense: int) -> Primitive:
    """The pure turn of a given sense (+1 left, -1 right; 0 is the idle action)."""
    return next(p for p in primitives if p.move_offset is None and p.turn == sense)


def greedy_action(
    primitives: Sequence[Primitive], heading_err: float, deadband: float
) -> Primitive:
    """Greedy pure pursuit: the move closest to the path bearing, turning toward it if needed."""
    want_turn = 0 if abs(heading_err) <= deadband else (1 if heading_err > 0 else -1)
    movers = [p for p in primitives if p.move_offset is not None and p.turn == want_turn]
    best = min(movers, key=lambda p: abs(wrap_deg(heading_err - p.move_offset)))
    if want_turn == 0 or abs(wrap_deg(heading_err - best.move_offset)) <= MOVE_RESIDUAL_CUTOFF:
        return best
    return turn_in_place(primitives, want_turn)


class ExploreController:
    """The exploration controller (see the module docstring).

    Args:
        rng: the run's generator.
        counts: ``(num_actions,)`` int64 usage histogram of the run, updated by the caller.
        deadband: heading error (degrees) below which the facing target counts as reached.
        mask, wall_distance: walkable mask and its wall-distance field.
        step_units: nominal forward distance of one action (the wall look-ahead).
    """

    def __init__(
        self,
        rng: np.random.Generator,
        counts: np.ndarray,
        deadband: float,
        mask: WalkableMask,
        wall_distance: np.ndarray,
        step_units: float,
    ) -> None:
        self.rng = rng
        self.counts = counts
        self.deadband = deadband
        self.mask = mask
        self.wall_distance = wall_distance
        self.step_units = step_units
        self.idle = turn_in_place(motion_primitives(), 0)
        self._facing: Optional[float] = None
        self._countdown = 0
        self._idle_left = 0

    def reset(self) -> None:
        """Start a new episode: clear the facing target, maybe open with idle actions."""
        self._facing = None
        self._countdown = 0
        self._idle_left = 0
        if self.rng.random() < IDLE_START_PROB:
            self._idle_left = IDLE_START_LEN

    def _facing_target(self) -> float:
        if self._facing is None:
            self._facing = float(self.rng.uniform(0.0, 360.0))
            self._countdown = FACING_RESAMPLE_STEPS
        self._countdown -= 1
        if self._countdown <= 0:
            self._facing = float(self.rng.uniform(0.0, 360.0))
            self._countdown = FACING_RESAMPLE_STEPS
        return self._facing

    def _wall_weight(self, x: float, y: float, yaw: float, p: Primitive) -> float:
        angle = math.radians(yaw + p.move_offset)
        nx = x + self.step_units * math.cos(angle)
        ny = y + self.step_units * math.sin(angle)
        d = wall_distance_at(self.wall_distance, self.mask, nx, ny)
        if d >= EXPLORE_WALL_CLEARANCE:
            return 1.0
        return max(WALL_WEIGHT_FLOOR, d / EXPLORE_WALL_CLEARANCE)

    def choose(
        self, primitives: Sequence[Primitive], x: float, y: float, yaw: float, bearing: float
    ) -> Primitive:
        """The next action at pose ``(x, y, yaw)`` with the path ``bearing`` (degrees)."""
        if self._idle_left > 0:
            self._idle_left -= 1
            return self.idle
        if self.rng.random() < IDLE_PROB:
            self._idle_left = int(self.rng.integers(1, IDLE_BURST_MAX + 1)) - 1
            return self.idle

        movers = [p for p in primitives if p.move_offset is not None]

        def residual(p: Primitive) -> float:
            return abs(wrap_deg(bearing - yaw - p.move_offset))

        best = min(residual(p) for p in movers)
        if best > MOVE_RESIDUAL_CUTOFF:
            return turn_in_place(primitives, 1 if wrap_deg(bearing - yaw) > 0 else -1)

        turn_err = wrap_deg(self._facing_target() - yaw)
        want_turn = 0 if abs(turn_err) <= self.deadband else (1 if turn_err > 0 else -1)
        band = [p for p in movers if p.turn == want_turn and residual(p) <= best + DIVERSITY_MARGIN]
        if not band:
            band = [p for p in movers if residual(p) <= best + DIVERSITY_MARGIN]
        # The expression below is kept as is: its float rounding is part of the recorded data.
        weights = np.array(
            [
                self._wall_weight(x, y, yaw, p) / (self.counts[p.action] + 1.0)
                for p in band
            ]
        )
        if not np.isfinite(weights).all() or weights.sum() <= 0.0:
            weights = np.ones(len(band))
        # Drawn even when the band holds one move: the call advances the generator.
        return band[int(self.rng.choice(len(band), p=weights / weights.sum()))]


def calibrate_turn_rate(env: NavEnv, primitives: Sequence[Primitive]) -> float:
    """Degrees turned per action while holding TURN_LEFT (mean over the second half of 10)."""
    action = turn_in_place(primitives, 1).action
    deltas = []
    previous = env.pose().yaw
    for _ in range(TURN_CALIBRATION_STEPS):
        env.step(action)
        current = env.pose().yaw
        deltas.append(abs(wrap_deg(current - previous)))
        previous = current
    rate = float(np.mean(deltas[TURN_CALIBRATION_STEPS // 2 :]))
    if rate <= 0.0:
        raise RuntimeError("turn calibration measured no rotation")
    return rate


# ---------------------------------------------------------------------------------- episodes


@dataclass
class Episode:
    """One accepted episode.

    Attributes:
        index: position of the episode in its run (0, 1, ...).
        route: poses and actions; ``route.poses[0]`` is the start pose (three decimals).
        goal: the goal the expert was sent to, world ``(x, y)``.
        rows: ``T`` state rows (``env.state_row()`` before each action) when recorded.
        frames: ``T`` first-person frames (after each action) when recorded.
    """

    index: int
    route: Route
    goal: tuple[float, float]
    rows: Optional[list[dict]] = None
    frames: Optional[list[np.ndarray]] = None


def follow_path(
    env: NavEnv,
    primitives: Sequence[Primitive],
    polyline: np.ndarray,
    arc: np.ndarray,
    settings: EngineSettings,
    deadband: float,
    max_steps: int,
    counts: np.ndarray,
    explore: Optional[ExploreController],
    record: bool,
) -> tuple[np.ndarray, np.ndarray, bool, list, list]:
    """Follow a planned path with pure pursuit in the engine.

    The agent is projected onto the nearest path vertex within two lookaheads ahead of its last
    projection and steers at the vertex one lookahead further along. The goal test (within
    ``settings.reach_radius``) runs before every action.

    Returns:
        ``(poses, actions, reached, rows, frames)``: ``(T + 1, 3)`` float64 engine poses,
        ``(T,)`` int64 actions, whether the goal was reached, and the recorded rows / frames
        (empty unless ``record``).
    """
    goal = polyline[-1]
    lookahead = settings.lookahead
    poses = [tuple(env.pose())]
    actions: list[int] = []
    rows: list[dict] = []
    frames: list[np.ndarray] = []
    progress = 0
    recovery_left = 0
    aligned = False
    n_recoveries = 0
    last_recovery_step = -STUCK_WINDOW
    last_idle_step = -STUCK_WINDOW
    if explore is not None:
        explore.reset()

    for step in range(max_steps):
        x, y, yaw = poses[-1]
        if math.hypot(x - goal[0], y - goal[1]) <= settings.reach_radius:
            return np.array(poses), np.array(actions, dtype=np.int64), True, rows, frames

        window_end = int(np.searchsorted(arc, arc[progress] + 2.0 * lookahead))
        window = polyline[progress : window_end + 1]
        progress += int(np.linalg.norm(window - (x, y), axis=1).argmin())
        target = int(np.searchsorted(arc, arc[progress] + lookahead))
        tx, ty = polyline[min(target, len(polyline) - 1)]
        bearing = math.degrees(math.atan2(ty - y, tx - x))
        heading_err = wrap_deg(bearing - yaw)

        if explore is not None:
            if recovery_left > 0:
                recovery_left -= 1
                primitive = turn_in_place(primitives, 1 if heading_err > 0 else -1)
            else:
                primitive = explore.choose(primitives, x, y, yaw, bearing)
        elif not aligned and abs(heading_err) > deadband:
            primitive = turn_in_place(primitives, 1 if heading_err > 0 else -1)
        elif recovery_left > 0:
            recovery_left -= 1
            primitive = turn_in_place(primitives, 1 if heading_err > 0 else -1)
        else:
            aligned = True
            primitive = greedy_action(primitives, heading_err, deadband)

        if record:
            rows.append(env.state_row())
        env.step(primitive.action)
        if env.episode_finished():
            raise RuntimeError(f"{env.scenario}: the engine ended the episode mid-route")
        if record:
            frames.append(env.frame())
        actions.append(primitive.action)
        counts[primitive.action] += 1
        poses.append(tuple(env.pose()))
        if primitive.move_offset is None and primitive.turn == 0:
            last_idle_step = step

        # Stuck against a wall: turn in place for a few actions. Windows that contain a recovery
        # or a deliberate idle action are not tested.
        if (
            step - last_recovery_step >= STUCK_WINDOW
            and step - last_idle_step >= STUCK_WINDOW
            and len(poses) > STUCK_WINDOW
        ):
            disp = np.linalg.norm(
                np.asarray(poses[-1][:2]) - np.asarray(poses[-1 - STUCK_WINDOW][:2])
            )
            if disp < STUCK_MIN_DISP:
                n_recoveries += 1
                if n_recoveries > MAX_RECOVERIES:
                    break
                recovery_left = RECOVERY_TURN_STEPS
                last_recovery_step = step

    return np.array(poses), np.array(actions, dtype=np.int64), False, rows, frames


def collect(
    env: NavEnv,
    mask: WalkableMask,
    recipe: Recipe,
    seed: int,
    *,
    record: bool = True,
    max_attempts: Optional[int] = None,
) -> Iterator[Episode]:
    """Collect episodes on one map, in order, for as long as the caller iterates.

    Args:
        env: the map's environment (a fresh one: its first reset is part of the run).
        mask: the map's walkable mask.
        recipe: :data:`TRAINING`, or the routes of an evaluation pair set.
        seed: seed of the run's generator.
        record: read the state rows and first-person frames of each episode.
        max_attempts: raise ``RuntimeError`` after that many attempts (accepted + rejected);
            ``None``: no limit. The limit never changes an episode, it only stops the run.

    Yields:
        The accepted episodes, ``index`` 0, 1, ... An attempt is rejected when the goal is not
        reached within its step budget, when the agent stays stuck, when the teleport to the start
        pose is refused, or when the episode holds no action.
    """
    settings = engine_settings(env)
    min_dist = settings.min_dist if recipe.min_dist is None else float(recipe.min_dist)
    clearance = (
        settings.plan_wall_clearance
        if recipe.plan_wall_clearance is None
        else float(recipe.plan_wall_clearance)
    )
    start_heading = "random" if recipe.explore else settings.start_heading
    if min_dist <= settings.reach_radius:
        raise ValueError(f"min_dist {min_dist:g} must exceed the reach radius")

    rows, cols = np.where(mask.mask)
    cell_x = mask.xmin + cols / mask.ppu
    cell_y = mask.ymin + (mask.h - 1 - rows) / mask.ppu
    wall_distance = wall_distance_field(mask)
    extra_cost = wall_clearance_cost(wall_distance, clearance, PLAN_CLEARANCE_WEIGHT)
    rng = np.random.default_rng(seed)

    env.reset(warmup=WARMUP_SUBSTEPS)
    primitives = motion_primitives(env.action_table)
    deadband = calibrate_turn_rate(env, primitives) / 2.0
    log.info("%s: turn deadband %.1f deg", env.scenario, deadband)
    counts = np.zeros(env.num_actions, dtype=np.int64)
    explore = (
        ExploreController(rng, counts, deadband, mask, wall_distance, settings.step_units)
        if recipe.explore
        else None
    )
    idle_factor = 1.0 + IDLE_PROB * (1.0 + IDLE_BURST_MAX) / 2.0 if recipe.explore else 1.0

    accepted = attempts = refused = 0
    while True:
        attempts += 1
        if max_attempts is not None and attempts > max_attempts:
            raise RuntimeError(
                f"{env.scenario}: only {accepted} episodes after {attempts - 1} attempts"
            )
        direct = None
        for _ in range(MAX_PAIR_DRAWS):
            direct = None
            x0, y0 = sample_start(rng, mask, rows, cols)
            goal = sample_goal(rng, mask, cell_x, cell_y, x0, y0, min_dist)
            if not recipe.require_obstacle:
                break
            clear, _ = straight_line_clear(
                mask, wall_distance, (x0, y0), goal, settings.obstacle_clearance
            )
            if clear:
                continue
            direct = plan_path(mask, (x0, y0), goal)
            if direct is not None:
                break
        else:
            raise RuntimeError(
                f"{env.scenario}: no start / goal pair with a blocked straight line in "
                f"{MAX_PAIR_DRAWS} draws"
            )
        yaw0 = float(rng.uniform(0.0, 360.0))
        plan = direct if direct is not None and extra_cost is None else None
        if plan is None:
            plan = plan_path(mask, (x0, y0), goal, extra_cost=extra_cost)
        if plan is None:
            continue
        polyline, arc = plan
        if start_heading == "path":
            yaw0 = path_start_heading(polyline, arc, x0, y0, settings.lookahead)
        max_steps = int(math.ceil((int(4.0 * arc[-1] / settings.step_units) + 60) * idle_factor))
        # The start pose is stored with three decimals: restore from exactly those values so that
        # replaying the route record reproduces the episode.
        x0, y0, yaw0 = (round(v, POSE_DECIMALS) for v in (x0, y0, yaw0))

        try:
            env.reset(warmup=WARMUP_SUBSTEPS)
            env.restore(x0, y0, yaw0)
        except RestoreError as error:
            refused += 1
            log.warning("%s: teleport refused (%s)", env.scenario, error)
            if refused >= 3:
                raise RuntimeError(
                    f"{env.scenario}: 3 consecutive teleports to mask-sampled poses refused: the "
                    "walkable mask does not match the map"
                ) from error
            continue
        refused = 0
        poses, actions, reached, state_rows, frames = follow_path(
            env, primitives, polyline, arc, settings, deadband, max_steps, counts, explore, record
        )
        poses[0] = (x0, y0, yaw0)
        if not reached or len(actions) == 0:
            continue
        yield Episode(
            index=accepted,
            route=Route(poses, actions, name=f"episode_{accepted}"),
            goal=(float(goal[0]), float(goal[1])),
            rows=state_rows if record else None,
            frames=frames if record else None,
        )
        accepted += 1


# ---------------------------------------------------------------------------------- files

#: Parquet columns of a dataset episode, in order (the seven reward columns are always 0).
TABLE_COLUMNS = (
    "frame_id",
    "action",
    "health",
    "armor",
    "ammo2",
    "position_x",
    "position_y",
    "position_z",
    "angle",
    "pitch",
    "roll",
    "reward",
    "frag_reward",
    "damage_reward",
    "health_reward",
    "armor_reward",
    "ammo_reward",
    "distance_reward",
)


def write_table(path: Union[str, Path], rows: Sequence[dict], actions: Sequence[int]) -> Path:
    """Write the parquet table of an episode: one row per action (state read before it)."""
    import pandas as pd

    table: dict[str, list] = {name: [] for name in TABLE_COLUMNS}
    for t, (row, action) in enumerate(zip(rows, actions)):
        table["frame_id"].append(t)
        table["action"].append(int(action))
        for name, value in row.items():
            table[name].append(value)
        for name in TABLE_COLUMNS[11:]:
            table[name].append(0.0)
    path = Path(path)
    pd.DataFrame(table).to_parquet(path, compression="zstd")
    return path


def write_video(path: Union[str, Path], frames: Sequence[np.ndarray], fps: float) -> Path:
    """Encode ``(H, W, 3)`` uint8 RGB frames as H.264 mp4 (yuv420p, crf 23, preset ultrafast).

    The bytes depend on the ffmpeg build (imageio-ffmpeg's) and on x264's thread count; the
    datasets were written with imageio-ffmpeg 0.6.0 and the default thread count.
    """
    import imageio

    path = Path(path)
    writer = imageio.get_writer(
        path,
        fps=fps,
        codec="libx264",
        quality=None,
        pixelformat="yuv420p",
        output_params=["-crf", "23", "-preset", "ultrafast"],
    )
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()
    return path


def link_or_copy(source: Union[str, Path], target: Union[str, Path]) -> None:
    """Hard-link ``target`` to ``source`` (the same table beside every view), else copy it."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def topdown_poses(table_poses: np.ndarray, final_pose: Sequence[float]) -> np.ndarray:
    """Pose shown by each frame of an episode: table rows ``1..T-1``, then the final pose.

    Args:
        table_poses: ``(T, 3)`` ``(x, y, yaw)`` of the table, the state BEFORE each action.
        final_pose: pose after the last action (the route record's last pose, three decimals).

    Returns:
        ``(T, 3)`` float64: row ``t`` is the pose after action ``t``, the one frame ``t`` shows.
    """
    table_poses = np.asarray(table_poses, dtype=np.float64).reshape(-1, 3)
    return np.concatenate([table_poses[1:], np.asarray(final_pose, dtype=np.float64)[None, :3]])
