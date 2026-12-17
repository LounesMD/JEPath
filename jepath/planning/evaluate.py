"""Closed-loop evaluation: an agent drives a simulator from a start pose towards a goal.

One runner serves the two families of methods. A :class:`CEMAgent` plans with a world model
(cross-entropy search over imagined rollouts, replanned every few actions); a
:class:`PolicyAgent` asks a goal-conditioned policy for one action at a time. The runner only
speaks the :class:`~jepath.envs.base.NavEnv` interface, so it is engine-blind.

An episode, for one ``(start, goal)`` pair of a pairs file:

1. every random generator is reseeded, so a pair's result does not depend on the pairs before it;
2. the engine starts a new episode and idles for a few sub-steps; then the agent is restored at
   rest at the origin of the recorded route the pair was cut from and the recorded actions are
   replayed up to the start pose, so that it begins with real past frames and the engine with
   its real momentum. The landing is checked against the start pose (``env.spawn_policy``);
3. until the action budget is spent, the agent is given a :class:`~jepath.methods.base.Context`
   (the last ``K`` frames, the ``K - 1`` actions between them, their poses when the model reads
   poses, and the pose it is told it stands at) and the actions it returns are executed.

Episodes always run their whole budget: success is decided afterwards from the recorded poses
(``scripts/score.py``), never by stopping at the goal.

Numerics the published results depend on: a planner runs at torch's float32 matmul precision
``"high"``, except the goal observation, which is encoded alone at ``"highest"``; goal
observations are rendered, before the first episode, by a second engine that never moves.
"""

from __future__ import annotations

import logging
import math
import random
import statistics
import time
from abc import ABC, abstractmethod
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Collection, Iterator, Mapping, Optional, Sequence

import numpy as np
import torch

from jepath.envs.base import NavEnv, Pose
from jepath.methods.base import Context, Goal, Policy, WorldModel
from jepath.planning.cem import CEMResult, DiscreteCEM
from jepath.planning.costs import CostWeights, combine, cost_terms
from jepath.planning.options import Options, PoseNoise
from jepath.planning.results import Episode, Pair, RunWriter

if TYPE_CHECKING:
    from jepath.envs.topdown import TopDownRenderer

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Protocol:
    """How an episode starts and how long it runs.

    Attributes:
        warmup_tics: idle engine sub-steps after the episode reset, before the first restore.
        budget: actions executed per episode, always in full.
        actions_per_decision: actions executed between two calls of a planner (a policy returns
            one action per call).
        seed: seed every episode restarts the python, numpy and torch generators from.
    """

    warmup_tics: int = 17
    budget: int = 60
    actions_per_decision: int = 10
    seed: int = 42

    def __post_init__(self) -> None:
        if self.budget < 1 or self.actions_per_decision < 1 or self.warmup_tics < 0:
            raise ValueError("budget and actions_per_decision must be >= 1, warmup_tics >= 0")


@contextmanager
def matmul_precision(value: str) -> Iterator[None]:
    """Run a block under another torch float32 matmul precision, then restore the previous one."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(value)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def seed_episode(seed: int) -> None:
    """Restart the python, numpy and torch (CPU and CUDA) random generators from ``seed``."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _pose(pose: Sequence[float]) -> tuple[float, float, float]:
    """A pairs-file pose with its heading reduced to ``[0, 360)``."""
    return (float(pose[0]), float(pose[1]), float(pose[2]) % 360.0)


# ------------------------------------------------------------------------------------- agents


class Agent(ABC):
    """What the runner drives: something that turns a context into the next actions."""

    #: Number of past frames ``K`` in the context.
    context_frames: int = 1
    #: Whether the context must carry the pose of each of its frames.
    needs_context_poses: bool = False
    #: Whether the goal is encoded from the observation at the goal pose.
    needs_goal_frame: bool = False
    #: Whether the agent integrates imagined motion from the pose it is told (``ctx.anchor``).
    reads_anchor: bool = False
    #: torch float32 matmul precision of the agent's forward passes.
    matmul_precision: str = "highest"

    @abstractmethod
    def encode_goal(self, pose: tuple[float, float, float], frame: Optional[np.ndarray]) -> Any:
        """Goal representation of one pair (``frame``: observation at the goal pose, or None)."""

    @abstractmethod
    def reset(self, goal: Any) -> None:
        """Start an episode towards ``goal`` (a value returned by :meth:`encode_goal`)."""

    @abstractmethod
    def act(self, ctx: Context) -> Sequence[int]:
        """Actions to execute from the current observation, first one first."""


class CEMAgent(Agent):
    """Plans with a world model: cross-entropy search over imagined rollouts.

    At every decision the context is encoded once, the candidate action sequences of an
    iteration are imagined in ONE ``model.rollout`` call, and the planning cost of each rollout
    ranks them. The model's own ``image_cost`` is used for the image term.

    Args:
        model: the world model (on its device, in eval mode).
        cem: the planner.
        weights: the planning cost.
        context_frames: ``K``, the number of real frames a plan starts from. ``eval_planning.py``
            passes its planning block's value (the checkpoint's, a ``--planning`` variant's or an
            override's); ``None`` takes the checkpoint's own (``model.context_frames``).
        matmul_precision: torch float32 matmul precision of the context encodes, the rollouts and
            the costs (the goal observation is always encoded at ``"highest"``).

    Attributes:
        plan_seconds: wall-clock duration of every decision so far (encoding included).
        last_plan: outcome of the last decision (actions, cost, per-iteration trace).
    """

    def __init__(
        self,
        model: WorldModel,
        cem: DiscreteCEM,
        weights: CostWeights,
        context_frames: Optional[int] = None,
        matmul_precision: str = "high",
    ) -> None:
        missing = weights.streams - model.provides
        if missing:
            raise ValueError(
                f"the cost {weights.active} needs the rollout streams {sorted(missing)}, which "
                f"{type(model).__name__} does not provide (it provides {sorted(model.provides)})"
            )
        self.model = model
        self.cem = cem
        self.weights = weights
        self.streams = weights.streams
        self.context_frames = int(context_frames or model.context_frames)
        if self.context_frames < 1:
            raise ValueError(f"context_frames must be at least 1, got {self.context_frames}")
        self.needs_context_poses = bool(model.needs_context_poses)
        self.needs_goal_frame = "latents" in self.streams
        self.reads_anchor = "poses" in self.streams
        self.matmul_precision = matmul_precision
        self.plan_seconds: list[float] = []
        self.last_plan: Optional[CEMResult] = None
        self._goal: Optional[Goal] = None

    def encode_goal(self, pose: tuple[float, float, float], frame: Optional[np.ndarray]) -> Goal:
        """Goal latents from the goal observation, goal pose embedding from the goal pose."""
        goal = Goal(pose=pose)
        if "latents" in self.streams:
            if frame is None:
                raise ValueError("the image cost needs the observation at the goal pose")
            # The paper's goal latents were encoded one at a time at full float32 precision;
            # under TF32 matmuls ("high") the same frame encodes to other values.
            with matmul_precision("highest"):
                goal.latents = self.model.encode_goal(frame, pose, frozenset({"latents"})).latents
        if "proprio" in self.streams:
            goal.proprio = self.model.encode_goal(None, pose, frozenset({"proprio"})).proprio
        return goal

    def reset(self, goal: Goal) -> None:
        self._goal = goal

    def act(self, ctx: Context) -> list[int]:
        """Plan from ``ctx``; returns the best action sequence found (``horizon`` actions)."""
        if self._goal is None:
            raise RuntimeError("CEMAgent.act called before reset(goal)")
        started = time.perf_counter()
        state = self.model.encode_context(ctx)
        last_terms: dict[str, torch.Tensor] = {}

        def cost_fn(actions: torch.Tensor) -> torch.Tensor:
            rollout = self.model.rollout(state, actions, self.streams)
            terms = cost_terms(self.weights, rollout, self._goal, self.model.image_cost)
            last_terms.update(terms)
            return combine(self.weights, terms)

        plan = self.cem.plan(cost_fn)
        self.plan_seconds.append(time.perf_counter() - started)
        self.last_plan = plan
        level = logging.INFO if len(self.plan_seconds) == 1 else logging.DEBUG
        if log.isEnabledFor(level):
            means = {name: round(float(term.mean()), 6) for name, term in last_terms.items()}
            log.log(
                level,
                "best plan cost %.6g; mean raw cost term over the candidates of the last CEM "
                "iteration: %s",
                plan.cost,
                means,
            )
        return plan.actions.tolist()

    def median_plan_seconds(self) -> float:
        """Median duration of a decision, the first one (CUDA warm-up) excluded; NaN if none."""
        timed = self.plan_seconds[1:]
        return statistics.median(timed) if timed else math.nan


class PolicyAgent(Agent):
    """Follows a goal-conditioned policy: one greedy action per observation.

    The policy sees the current frame, the true pose of the agent and the goal position.

    Args:
        policy: the policy (on its device, in eval mode).
        matmul_precision: torch float32 matmul precision of its forward passes.
    """

    def __init__(self, policy: Policy, matmul_precision: str = "highest") -> None:
        self.policy = policy
        self.matmul_precision = matmul_precision
        self._goal_xy: Optional[tuple[float, float]] = None

    def encode_goal(
        self, pose: tuple[float, float, float], frame: Optional[np.ndarray]
    ) -> tuple[float, float]:
        return (float(pose[0]), float(pose[1]))

    def reset(self, goal: tuple[float, float]) -> None:
        self._goal_xy = goal

    def act(self, ctx: Context) -> list[int]:
        if self._goal_xy is None:
            raise RuntimeError("PolicyAgent.act called before reset(goal)")
        # The pose goes in as python floats: the policies build their goal vector from them.
        pose = tuple(float(v) for v in ctx.anchor)
        return [int(self.policy.act(ctx.frames[-1], pose, self._goal_xy))]


# ------------------------------------------------------------------------------- observations


def observe(env: NavEnv, renderer: Optional["TopDownRenderer"] = None) -> np.ndarray:
    """What the agent sees now, ``(H, W, 3)`` uint8.

    The engine's first-person frame or, with a ``renderer``, the top-down view drawn at the
    engine's pose.
    """
    if renderer is None:
        return env.frame()
    return renderer.render(env.pose())


def render_goal_frames(
    env: NavEnv, pairs: Sequence[Pair], renderer: Optional["TopDownRenderer"] = None
) -> dict[int, np.ndarray]:
    """Observation at the goal pose of every pair, keyed by ``pair.idx``.

    ``env`` must be an engine of its own: one new episode without warm-up, then one restore at
    rest and one frame per pair, in file order and with nothing in between. An engine that has
    moved renders another frame at the same pose (camera bob, animated textures), so goals are
    never rendered by the engine that runs the episodes.
    """
    env.reset(warmup=0)
    frames = {}
    for pair in pairs:
        env.restore(*_pose(pair.goal), 0.0, 0.0)
        frames[pair.idx] = observe(env, renderer)
    return frames


# ----------------------------------------------------------------------------------- episodes


def check_spawn(
    env: NavEnv,
    pair: Pair,
    frames: list[np.ndarray],
    poses: list[Pose],
    see: Callable[[], np.ndarray],
) -> Pose:
    """Check that the episode start landed on the pair's start pose; returns the pose to plan from.

    A landing further than the engine's tolerance (``env.spawn_policy``) either stops the run
    (``on_miss="raise"``: on a deterministic engine a miss means the pairs file does not describe
    this map) or is corrected (``"snap"``): the agent is restored at rest at the exact start pose
    and the last context frame and pose are replaced, in place, by those of that pose.

    Args:
        env: the episode's engine.
        pair: the pair being run.
        frames, poses: the context collected so far (modified in place on a snap).
        see: returns the agent's observation of the current engine state.
    """
    sx, sy, heading = _pose(pair.start)
    policy = env.spawn_policy
    pose = env.pose()
    dist = math.hypot(pose.x - sx, pose.y - sy)
    dyaw = abs((pose.yaw - heading + 180.0) % 360.0 - 180.0)
    # A pose that failed to read (NaN) never passes.
    missed = (
        math.isnan(dist) or math.isnan(dyaw) or dist > policy.tol_units or dyaw > policy.tol_deg
    )
    if not missed:
        log.debug("pair %d: start reached within %.2f units, %.2f deg", pair.idx, dist, dyaw)
        return pose
    landing = (
        f"pair {pair.idx}: the episode start landed at ({pose.x:.2f}, {pose.y:.2f}, "
        f"{pose.yaw:.2f} deg), {dist:.2f} units and {dyaw:.2f} deg from the start pose "
        f"({sx:.2f}, {sy:.2f}, {heading:.2f} deg)"
    )
    if policy.on_miss == "raise":
        raise RuntimeError(
            f"{landing}. Replaying a recorded route is exact on this engine: the pairs file "
            "does not belong to this map (or the engine version differs)."
        )
    log.warning("%s; restoring the exact start pose at rest", landing)
    try:
        env.restore(sx, sy, heading, 0.0, 0.0)
    except RuntimeError as error:
        raise RuntimeError(f"{landing}, and the engine refused that start pose: {error}") from error
    frames[-1] = see()
    poses[-1] = env.pose()
    return poses[-1]


def run_episode(
    agent: Agent,
    env: NavEnv,
    pair: Pair,
    goal: Any,
    protocol: Protocol,
    options: Options = Options(),
    renderer: Optional["TopDownRenderer"] = None,
) -> tuple[list[Pose], list[int]]:
    """Run one pair for the whole action budget.

    Returns:
        ``(poses, actions)``: the ``budget + 1`` true poses the agent occupied (``poses[0]`` is
        the pose it starts deciding from) and the ``budget`` executed actions.
    """
    k = agent.context_frames
    seed_episode(protocol.seed)
    noise = (
        PoseNoise(protocol.seed, pair.idx, options.pose_noise_position, options.pose_noise_yaw)
        if options.pose_noise
        else None
    )

    def see() -> np.ndarray:
        frame = observe(env, renderer)
        return np.zeros_like(frame) if options.black_frames else frame

    def advance(action: int) -> None:
        if env.episode_finished():
            raise RuntimeError(f"pair {pair.idx}: the engine ended the episode before the budget")
        env.step(action)

    # Start of the episode: frames, the actions between them and their poses, oldest first.
    if pair.spawn is None or not pair.history:
        raise ValueError(f"pair {pair.idx} carries no recorded route to replay")
    env.reset(warmup=protocol.warmup_tics)
    env.restore(*_pose(pair.spawn), 0.0, 0.0)
    start_frames, start_poses = [see()], [env.pose()]
    for action in pair.history:
        advance(int(action))
        start_frames.append(see())
        start_poses.append(env.pose())
    if len(start_frames) < k:
        raise ValueError(
            f"pair {pair.idx}: the episode start gives {len(start_frames)} frame(s), "
            f"the agent needs a context of {k}"
        )
    pose = check_spawn(env, pair, start_frames, start_poses, see)

    frames = deque(start_frames, maxlen=k)
    context_poses = deque(start_poses, maxlen=k)
    context_actions = deque((int(a) for a in pair.history), maxlen=k - 1)
    goal_x, goal_y = float(pair.goal[0]), float(pair.goal[1])
    poses, actions = [pose], []
    agent.reset(goal)

    while len(actions) < protocol.budget:
        pose = env.pose()
        # The pose the agent is told. The recorded trajectory always keeps the true one.
        anchor = noise.perturb(pose) if noise is not None else tuple(pose)
        ctx = Context(
            frames=np.stack(frames),
            actions=np.asarray(context_actions, dtype=np.int64),
            # float32 of the engine's doubles, BEFORE any normalisation by the model.
            poses=(
                np.asarray(context_poses, dtype=np.float32) if agent.needs_context_poses else None
            ),
            anchor=anchor,
        )
        decided = agent.act(ctx)
        if not decided:
            raise RuntimeError(f"pair {pair.idx}: the agent returned no action")
        todo = min(protocol.actions_per_decision, protocol.budget - len(actions))
        for action in decided[:todo]:
            advance(int(action))
            frames.append(see())
            pose = env.pose()
            context_poses.append(pose)
            context_actions.append(int(action))
            poses.append(pose)
            actions.append(int(action))
        if len(actions) % protocol.actions_per_decision == 0 or len(actions) == protocol.budget:
            log.info(
                "pair %d: %d/%d actions, %.1f units from the goal",
                pair.idx,
                len(actions),
                protocol.budget,
                math.hypot(pose.x - goal_x, pose.y - goal_y),
            )
    return poses, actions


@torch.inference_mode()
def run_pairs(
    agent: Agent,
    env: NavEnv,
    pairs: Sequence[Pair],
    protocol: Protocol,
    *,
    map_name: str,
    geodesics: Mapping[int, float],
    goal_env: Optional[NavEnv] = None,
    renderer: Optional["TopDownRenderer"] = None,
    options: Options = Options(),
    writer: Optional[RunWriter] = None,
    only: Optional[Collection[int]] = None,
) -> list[Episode]:
    """Run the pairs of one map (or maze, or house) and write an episode per pair.

    Args:
        agent: planner or policy.
        env: the engine the episodes run in.
        pairs: ALL the pairs of the map's file, in file order.
        protocol: episode protocol.
        map_name: name the episodes are filed under.
        geodesics: ``pair.idx`` -> shortest-path length from start to goal (stored with the
            episode; the ``l`` of SPL).
        goal_env: a second engine on the same map, used only to render goal observations;
            required when the agent encodes its goal from a frame.
        renderer: top-down renderer of the map; ``None`` evaluates on first-person frames.
        options: black frames, pose noise.
        writer: run directory to append to; pairs already in it are skipped.
        only: ``pair.idx`` values to run; ``None`` runs every pair. Goal observations are still
            rendered for all pairs in file order, so that a pair's goal frame does not depend on
            which pairs are run.

    Returns:
        The episodes run by this call, in file order.
    """
    options.check(
        reads_anchor=agent.reads_anchor,
        needs_context_poses=agent.needs_context_poses,
        seed=protocol.seed,
    )
    if only is not None:
        unknown = set(only) - {pair.idx for pair in pairs}
        if unknown:
            raise KeyError(f"{map_name}: no pair_idx {sorted(unknown)} in its pairs file")
    todo = [
        pair
        for pair in pairs
        if (only is None or pair.idx in only)
        and (writer is None or (map_name, pair.idx) not in writer)
    ]
    if not todo:
        return []

    episodes = []
    with matmul_precision(agent.matmul_precision):
        goal_frames: dict[int, np.ndarray] = {}
        if agent.needs_goal_frame:
            if goal_env is None:
                raise ValueError("this agent encodes its goal from an observation: pass a goal_env")
            goal_frames = render_goal_frames(goal_env, pairs, renderer)
        goals = {
            pair.idx: agent.encode_goal(_pose(pair.goal), goal_frames.get(pair.idx))
            for pair in todo
        }
        for pair in todo:
            poses, actions = run_episode(
                agent, env, pair, goals[pair.idx], protocol, options, renderer
            )
            trajectory = np.asarray(poses, dtype=np.float64)
            episode = Episode(
                map=map_name,
                pair_idx=pair.idx,
                start=pair.start,
                goal=pair.goal[:2],
                geodesic=geodesics[pair.idx],
                positions=trajectory[:, :2],
                headings=trajectory[:, 2],
                actions=np.asarray(actions, dtype=np.int64),
            )
            if writer is not None:
                writer.append(episode)
            episodes.append(episode)
            log.info("%s pair %d done (%d actions)", map_name, pair.idx, len(actions))
    return episodes
