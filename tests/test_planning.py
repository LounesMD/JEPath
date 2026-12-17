"""Tests of the planning evaluation: CEM, costs, options, episode runner and command line.

Everything runs on the CPU against a toy environment and toy models: no simulator, no weights.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pytest
import torch

from jepath.envs.base import Pose, RestoreError, SpawnPolicy
from jepath.envs.masks import WalkableMask, save_mask
from jepath.methods.base import Context, Goal, Policy, Rollout, WorldModel
from jepath.planning.cem import CEMConfig, DiscreteCEM
from jepath.planning.costs import (
    CostWeights,
    combine,
    cost_terms,
    image_cost,
    position_cost,
    proprio_cost,
    total_cost,
)
from jepath.planning.evaluate import (
    Agent,
    CEMAgent,
    PolicyAgent,
    Protocol,
    render_goal_frames,
    run_episode,
    run_pairs,
    seed_episode,
)
from jepath.planning.options import POSE_NOISE_STREAM, Options, PoseNoise
from jepath.planning.results import Pair, open_run, read_run

REPO = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------------------------- toy world

#: Toy action table: idle, +x, -x, +y, -y, turn left 30 degrees.
MOVES = {
    0: (0.0, 0.0, 0.0),
    1: (10.0, 0.0, 0.0),
    2: (-10.0, 0.0, 0.0),
    3: (0.0, 10.0, 0.0),
    4: (0.0, -10.0, 0.0),
    5: (0.0, 0.0, 30.0),
}
NUM_ACTIONS = len(MOVES)


class ToyEnv:
    """A point that moves 10 units per action; frames encode the pose. Logs every engine call."""

    engine = "toy"
    scenario = "toy"
    frame_skip = 1
    frame_size = (6, 8)
    action_table = np.eye(NUM_ACTIONS, dtype=np.uint8)
    num_actions = NUM_ACTIONS

    def __init__(self, spawn_policy: SpawnPolicy = SpawnPolicy(), slip: float = 0.0) -> None:
        self.spawn_policy = spawn_policy
        self.slip = slip  # added to x at every step: makes a replay miss its start pose
        self.calls: list[tuple] = []
        self._pose = Pose(0.0, 0.0, 0.0)
        self.closed = False

    def reset(self, warmup: Optional[int] = None) -> None:
        self.calls.append(("reset", warmup))
        self._pose = Pose(0.0, 0.0, 0.0)

    def restore(self, x: float, y: float, yaw: float, vx: float = 0.0, vy: float = 0.0) -> Pose:
        self.calls.append(("restore", x, y, yaw))
        if abs(x) > 1e4:
            raise RestoreError("outside the toy world")
        self._pose = Pose(float(x), float(y), float(yaw) % 360.0)
        return self._pose

    def step(self, action: int) -> None:
        self.calls.append(("step", int(action)))
        dx, dy, dyaw = MOVES[int(action)]
        x, y, yaw = self._pose
        self._pose = Pose(x + dx + self.slip, y + dy, (yaw + dyaw) % 360.0)

    def idle(self, substeps: int) -> None:
        self.calls.append(("idle", substeps))

    def pose(self) -> Pose:
        return self._pose

    def velocity(self) -> tuple[float, float]:
        return (0.0, 0.0)

    def state_row(self) -> dict[str, float]:
        return {"position_x": self._pose.x, "position_y": self._pose.y, "angle": self._pose.yaw}

    def frame(self) -> np.ndarray:
        frame = np.zeros((*self.frame_size, 3), dtype=np.uint8)
        frame[..., 0] = int(self._pose.x) % 256
        frame[..., 1] = int(self._pose.y) % 256
        frame[..., 2] = 1 + int(self._pose.yaw) // 30
        return frame

    def episode_finished(self) -> bool:
        return False

    def close(self) -> None:
        self.closed = True


def toy_pair(idx: int, history: Sequence[int] = (1, 1, 3, 3), goal=(60.0, 40.0, 0.0)) -> Pair:
    """A pair whose start is where ``history`` leads from the origin (0, 0, 0)."""
    x = sum(MOVES[a][0] for a in history)
    y = sum(MOVES[a][1] for a in history)
    yaw = sum(MOVES[a][2] for a in history) % 360.0
    return Pair(
        idx=idx,
        start=(x, y, yaw),
        goal=goal,
        history=tuple(history),
        spawn=(0.0, 0.0, 0.0),
        start_idx=len(history),
        goal_idx=len(history) + 10,
        source=f"episode_{idx:03d}.txt",
    )


def toy_dynamics(anchor: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Toy dynamics: ``anchor`` ``(1, 1, 3)``, ``actions`` ``(S, H)`` -> poses ``(S, 1+H, 3)``."""
    table = torch.tensor([MOVES[a] for a in range(NUM_ACTIONS)], dtype=torch.float32)
    steps = table[actions]  # (S, H, 3)
    poses = torch.cat([anchor.expand(len(actions), 1, 3), steps], dim=1).cumsum(dim=1)
    return poses


class ToyWorldModel(WorldModel):
    """A world model with the toy dynamics; records how the runner calls it."""

    name = "toy"

    def __init__(self, needs_context_poses: bool = False) -> None:
        super().__init__({}, {})
        self.context_frames = 4
        self.needs_context_poses = needs_context_poses
        self.provides = frozenset({"latents", "poses", "proprio"})
        self.contexts: list[Context] = []
        self.rollout_sizes: list[int] = []
        self.precision: dict[str, set[str]] = {}

    def _note(self, what: str) -> None:
        self.precision.setdefault(what, set()).add(torch.get_float32_matmul_precision())

    def encode_context(self, ctx: Context) -> torch.Tensor:
        self._note("context")
        self.contexts.append(ctx)
        return torch.tensor([[ctx.anchor[0], ctx.anchor[1], ctx.anchor[2]]], dtype=torch.float32)

    def rollout(self, state: torch.Tensor, actions: torch.Tensor, want: frozenset[str]) -> Rollout:
        self._note("rollout")
        self.rollout_sizes.append(len(actions))
        poses = toy_dynamics(state[:, None], actions)
        return Rollout(
            latents=poses[..., None, :2].expand(-1, -1, 2, -1) / 100.0,
            poses=poses,
            proprio=poses[..., :2] / 100.0,
        )

    def encode_goal(self, frame, pose, want) -> Goal:
        goal = Goal(pose=tuple(pose))
        if "latents" in want:
            self._note("goal_latents")
            xy = torch.tensor([float(frame[0, 0, 0]), float(frame[0, 0, 1])]) / 100.0
            goal.latents = xy.view(1, 1, 2).expand(1, 2, 2)
        if "proprio" in want:
            self._note("goal_proprio")
            goal.proprio = torch.tensor(pose[:2], dtype=torch.float32).view(1, 1, 2) / 100.0
        return goal


class ScriptAgent(Agent):
    """Returns a fixed action sequence, and remembers every context it was given."""

    def __init__(self, actions: Sequence[int], context_frames: int = 4, poses: bool = False):
        self.actions = list(actions)
        self.context_frames = context_frames
        self.needs_context_poses = poses
        self.contexts: list[Context] = []

    def encode_goal(self, pose, frame):
        return pose

    def reset(self, goal) -> None:
        self.done = 0

    def act(self, ctx: Context) -> list[int]:
        self.contexts.append(ctx)
        out = self.actions[self.done :]
        self.done += 3
        return out


class ToyPolicy(Policy):
    """Moves +x until it is past the goal; records what it is given."""

    name = "toy_policy"

    def __init__(self) -> None:
        super().__init__({"train": {"seed": 7}, "dataset": {"view": "perspective"}}, {})
        self.seen: list[tuple] = []

    def act(self, frame, pose, goal_xy) -> int:
        self.seen.append((frame, pose, goal_xy))
        return 1 if pose[0] < goal_xy[0] else 0


def planner(samples: int = 64, horizon: int = 3, iterations: int = 3) -> DiscreteCEM:
    cfg = CEMConfig(num_samples=samples, num_elites=8, iterations=iterations, horizon=horizon)
    return DiscreteCEM(cfg, NUM_ACTIONS, "cpu")


# ------------------------------------------------------------------------------------- CEM


def test_cem_first_candidate_is_idle_then_the_refitted_mode():
    seen: list[torch.Tensor] = []

    def cost(actions: torch.Tensor) -> torch.Tensor:
        seen.append(actions.clone())
        return actions.float().sum(dim=1)

    torch.manual_seed(0)
    result = planner().plan(cost)
    assert result.actions.dtype == torch.int64 and result.actions.device.type == "cpu"
    assert result.actions.shape == (3,)
    assert seen[0].shape == (64, 3)
    assert torch.equal(seen[0][0], torch.zeros(3, dtype=torch.int64))
    # Iteration 1's candidate 0 is the most frequent action of iteration 0's elites, per step.
    elites = seen[0][torch.topk(-cost(seen[0]), 8).indices]
    counts = torch.stack([torch.bincount(elites[:, h], minlength=NUM_ACTIONS) for h in range(3)])
    assert torch.equal(seen[1][0], counts.argmax(dim=1))
    assert len(result.trace) == 3


def test_cem_finds_a_separable_optimum_and_is_reproducible():
    table = torch.rand(4, NUM_ACTIONS, generator=torch.Generator().manual_seed(1))

    def cost(actions):
        return table.gather(1, actions.t()).sum(dim=0)

    cem = planner(samples=200, horizon=4, iterations=5)
    torch.manual_seed(3)
    first = cem.plan(cost)
    torch.manual_seed(3)
    again = cem.plan(cost)
    assert torch.equal(first.actions, table.argmin(dim=1))
    assert torch.equal(first.actions, again.actions) and first.trace == again.trace
    assert first.cost == pytest.approx(float(table.min(dim=1).values.sum()))


def test_cem_keeps_the_earliest_best_on_a_tie():
    picks: list[torch.Tensor] = []

    def constant(actions):
        picks.append(actions[torch.topk(-torch.ones(len(actions)), 8).indices[0]].clone())
        return torch.ones(len(actions))

    torch.manual_seed(0)
    result = planner().plan(constant)
    assert torch.equal(result.actions, picks[0])
    assert [step["best_so_far"] for step in result.trace] == [1.0, 1.0, 1.0]


def test_cem_draws_one_multinomial_per_iteration(monkeypatch):
    calls = []
    original = torch.multinomial

    def counting(*args, **kwargs):
        calls.append(args[0].shape)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "multinomial", counting)
    planner(samples=10, horizon=3, iterations=4).plan(lambda a: a.float().sum(1))
    assert calls == [torch.Size([30, NUM_ACTIONS])] * 4


def test_cem_config_validation():
    assert CEMConfig() == CEMConfig(150, 30, 5, 10, 2.0, 1.0)
    parsed = CEMConfig.from_config({"num_samples": "128", "num_elites": 26.0, "temperature": 1})
    assert (parsed.num_samples, parsed.num_elites, parsed.temperature) == (128, 26, 1.0)
    assert type(parsed.num_elites) is int and type(parsed.temperature) is float
    with pytest.raises(KeyError):
        CEMConfig.from_config({"samples": 3})
    with pytest.raises(ValueError, match="integer"):
        CEMConfig.from_config({"num_samples": 128.5})
    for bad in ({"num_elites": 0}, {"num_elites": 200}, {"temperature": 0.0}, {"horizon": 0}):
        with pytest.raises(ValueError):
            CEMConfig(**bad)
    with pytest.raises(ValueError):
        planner().plan(lambda a: torch.zeros(3))


# ----------------------------------------------------------------------------------- costs


def toy_rollout(samples: int = 5, horizon: int = 4) -> Rollout:
    gen = torch.Generator().manual_seed(0)
    return Rollout(
        latents=torch.randn(samples, 1 + horizon, 7, 3, generator=gen),
        poses=torch.randn(samples, 1 + horizon, 3, generator=gen) * 50,
        proprio=torch.randn(samples, 1 + horizon, 6, generator=gen),
    )


def toy_goal() -> Goal:
    gen = torch.Generator().manual_seed(1)
    return Goal(
        pose=(10.0, -20.0, 90.0),
        latents=torch.randn(1, 7, 3, generator=gen),
        proprio=torch.randn(1, 1, 6, generator=gen),
    )


def test_cost_terms_read_the_last_imagined_frame():
    r, g = toy_rollout(), toy_goal()
    assert torch.allclose(image_cost(r, g), ((r.latents[:, -1] - g.latents) ** 2).mean((1, 2)))
    expected = torch.hypot(r.poses[:, -1, 0] - 10.0, r.poses[:, -1, 1] + 20.0)
    assert torch.allclose(position_cost(r, g), expected)
    assert torch.allclose(proprio_cost(r, g), ((r.proprio[:, -1] - g.proprio[0]) ** 2).mean(1))
    for term in (image_cost(r, g), position_cost(r, g), proprio_cost(r, g)):
        assert term.shape == (5,) and term.dtype == torch.float32


def test_total_cost_single_term_is_raw_and_two_terms_are_weighted():
    r, g = toy_rollout(), toy_goal()
    assert torch.equal(total_cost(CostWeights(position=5.0), r, g), position_cost(r, g))
    mixed = total_cost(CostWeights(image=0.993, position=0.007), r, g)
    assert torch.equal(mixed, 0.993 * image_cost(r, g) + 0.007 * position_cost(r, g))
    prop = total_cost(CostWeights(image=1.0, proprio=1.0), r, g)
    assert torch.equal(prop, image_cost(r, g) + proprio_cost(r, g))
    double = total_cost(CostWeights(image=1.0), r, g, image_fn=lambda r, g: 2 * image_cost(r, g))
    assert torch.equal(double, 2 * image_cost(r, g))


def test_cost_weights_validation():
    assert CostWeights(image=1.0, proprio=1.0).streams == {"latents", "proprio"}
    assert CostWeights(position=1.0).active == ("position",)
    assert CostWeights.from_config({"image": "0.5", "position": 0.5}).image == 0.5
    for bad in ({}, {"image": -1.0}, {"image": math.nan}, {"position": 1.0, "proprio": 1.0}):
        with pytest.raises(ValueError):
            CostWeights(**bad)
    with pytest.raises(KeyError):
        CostWeights.from_config({"visual": 1.0})
    with pytest.raises(ValueError):
        cost_terms(CostWeights(proprio=1.0), Rollout(latents=torch.zeros(1, 1, 1, 1)), toy_goal())
    assert torch.equal(combine(CostWeights(image=2.0), {"image": torch.ones(2)}), torch.ones(2))


# --------------------------------------------------------------------------------- options


def test_pose_noise_stream_and_draw_order():
    torch.manual_seed(0)
    np.random.seed(0)
    noise = PoseNoise(seed=42, pair_idx=3, position_std=25.0, yaw_std=10.0)
    rng = np.random.default_rng([42, 3, POSE_NOISE_STREAM])
    for pose in [(1.0, 2.0, 350.0), (5.0, -7.0, 3.0)]:
        dx, dy, dyaw = rng.normal(0.0, 25.0), rng.normal(0.0, 25.0), rng.normal(0.0, 10.0)
        noisy = noise.perturb(pose)
        assert noisy == (pose[0] + dx, pose[1] + dy, (pose[2] + dyaw) % 360.0)
    assert len(noise.draws) == 2
    # A tiny negative heading wraps to 360.0 under the modulo; it is folded back to 0.
    assert PoseNoise(0, 0, 0.0, 0.0).perturb((0.0, 0.0, -1e-20))[2] == 0.0


def test_options_refusals():
    noisy = Options(pose_noise_position=10.0)
    noisy.check(reads_anchor=True, needs_context_poses=False, seed=0)
    for kwargs in (
        {"reads_anchor": False, "needs_context_poses": False, "seed": 0},
        {"reads_anchor": True, "needs_context_poses": True, "seed": 0},
        {"reads_anchor": True, "needs_context_poses": False, "seed": -1},
    ):
        with pytest.raises(ValueError):
            noisy.check(**kwargs)
    Options().check(reads_anchor=False, needs_context_poses=True, seed=-1)
    with pytest.raises(ValueError):
        Options(pose_noise_yaw=-1.0)
    with pytest.raises(KeyError):
        Options.from_config({"black": True})


def test_seed_episode_restarts_every_generator():
    import random

    seed_episode(5)
    first = (random.random(), np.random.rand(), torch.rand(1).item())
    seed_episode(5)
    assert first == (random.random(), np.random.rand(), torch.rand(1).item())


# ---------------------------------------------------------------------------------- runner


def test_history_replay_sequence_context_and_record():
    env, pair = ToyEnv(), toy_pair(0, history=(1, 1, 3, 3, 5))
    agent = ScriptAgent([2, 4, 0, 1, 1, 1, 3], context_frames=4, poses=True)
    protocol = Protocol(warmup_tics=17, budget=7, actions_per_decision=3, seed=0)
    poses, actions = run_episode(agent, env, pair, pair.goal, protocol)

    assert env.calls[:2] == [("reset", 17), ("restore", 0.0, 0.0, 0.0)]
    assert env.calls[2:7] == [("step", a) for a in (1, 1, 3, 3, 5)]
    assert actions == [2, 4, 0, 1, 1, 1, 3]  # decisions of 3, 3 then 1 action
    assert len(agent.contexts) == 3 and len(poses) == 8
    assert poses[0] == (20.0, 20.0, 30.0)
    first = agent.contexts[0]
    assert first.frames.shape == (4, 6, 8, 3)
    assert first.actions.tolist() == [3, 3, 5] and first.actions.dtype == np.int64
    assert first.poses.dtype == np.float32
    assert first.poses[:, :2].tolist() == [[20, 0], [20, 10], [20, 20], [20, 20]]
    assert first.anchor == (20.0, 20.0, 30.0)
    second = agent.contexts[1]
    assert second.actions.tolist() == [2, 4, 0] and second.anchor == tuple(poses[3])


def test_episode_start_needs_a_recorded_route_and_enough_context():
    env, pair = ToyEnv(), toy_pair(0)
    no_route = dataclasses.replace(pair, spawn=None, history=())
    with pytest.raises(ValueError, match="no recorded route"):
        run_episode(ScriptAgent([1]), env, no_route, None, Protocol(budget=1))
    assert env.calls == []  # refused before the engine is touched
    with pytest.raises(ValueError, match="context of 8"):  # 4 history actions give 5 frames
        run_episode(ScriptAgent([1], context_frames=8), env, pair, None, Protocol(budget=1))


def test_spawn_check_raises_or_snaps():
    pair = toy_pair(0)
    with pytest.raises(RuntimeError, match="does not belong to this map"):
        run_episode(ScriptAgent([0]), ToyEnv(slip=0.5), pair, None, Protocol(budget=1))
    env = ToyEnv(SpawnPolicy(tol_units=1.0, on_miss="snap"), slip=0.5)
    agent = ScriptAgent([0], poses=True)
    poses, _ = run_episode(agent, env, pair, None, Protocol(budget=1))
    assert ("restore", *pair.start) in env.calls
    assert poses[0] == pair.start
    assert agent.contexts[0].frames[-1, 0, 0, 0] == int(pair.start[0])
    assert agent.contexts[0].poses[-1].tolist() == list(pair.start)


def test_black_frames_reach_the_agent_but_not_the_goal():
    env, pair = ToyEnv(), toy_pair(0)
    agent = ScriptAgent([1] * 3)
    run_episode(agent, env, pair, None, Protocol(budget=3), Options(black_frames=True))
    assert not agent.contexts[0].frames.any()
    frames = render_goal_frames(ToyEnv(), [pair])
    assert frames[0][0, 0, 0] == 60


def test_pose_noise_moves_the_anchor_only():
    env, pair = ToyEnv(), toy_pair(2)
    agent = ScriptAgent([1] * 6)
    options = Options(pose_noise_position=5.0, pose_noise_yaw=2.0)
    poses, _ = run_episode(
        agent, env, pair, None, Protocol(budget=6, actions_per_decision=3), options
    )
    noise = PoseNoise(42, 2, 5.0, 2.0)
    assert agent.contexts[0].anchor == noise.perturb(poses[0])
    assert agent.contexts[1].anchor == noise.perturb(poses[3])
    assert poses[-1] == (80.0, 20.0, 0.0)


def make_cem_agent(model: ToyWorldModel, weights: CostWeights, samples: int = 48) -> CEMAgent:
    cem = DiscreteCEM(
        CEMConfig(num_samples=samples, num_elites=8, iterations=3, horizon=3), NUM_ACTIONS, "cpu"
    )
    return CEMAgent(model, cem, weights)


def test_cem_agent_precision_goal_frames_and_one_rollout_per_iteration():
    model = ToyWorldModel(needs_context_poses=True)
    agent = make_cem_agent(model, CostWeights(image=1.0, proprio=1.0))
    pairs = [toy_pair(i, goal=(30.0 + 10 * i, 20.0, 0.0)) for i in range(3)]
    goal_env = ToyEnv()
    before = torch.get_float32_matmul_precision()
    episodes = run_pairs(
        agent,
        ToyEnv(),
        pairs,
        Protocol(budget=6, actions_per_decision=3),
        map_name="toy",
        geodesics={i: 1.0 for i in range(3)},
        goal_env=goal_env,
        only=[1],
    )
    assert torch.get_float32_matmul_precision() == before
    assert model.precision == {
        "goal_latents": {"highest"},
        "goal_proprio": {"high"},
        "context": {"high"},
        "rollout": {"high"},
    }
    # Goals of ALL pairs are rendered, in file order, on the goal engine only.
    assert goal_env.calls == [("reset", 0)] + [("restore", *p.goal) for p in pairs]
    assert model.rollout_sizes == [48] * 6  # 2 decisions x 3 iterations, all candidates at once
    assert [ep.pair_idx for ep in episodes] == [1]
    with pytest.raises(ValueError, match="goal_env"):
        run_pairs(
            agent,
            ToyEnv(),
            pairs,
            Protocol(budget=3),
            map_name="toy",
            geodesics={i: 1.0 for i in range(3)},
        )


def test_cem_agent_needs_the_cost_streams():
    model = ToyWorldModel()
    model.provides = frozenset({"latents"})
    with pytest.raises(ValueError, match="does not provide"):
        make_cem_agent(model, CostWeights(position=1.0))


def test_planner_reaches_the_goal_and_pairs_are_order_independent(tmp_path):
    model = ToyWorldModel()
    pairs = [toy_pair(i, goal=(40.0 + 10 * i, -10.0, 0.0)) for i in range(3)]
    geodesics = {i: 100.0 for i in range(3)}
    protocol = Protocol(budget=9, actions_per_decision=3, seed=11)
    meta = {
        "method": "toy",
        "benchmark": "toy",
        "view": "pdoom",
        "pair_set": "s",
        "pairs_sha256": "x",
        "seed": 11,
        "seed_kind": "planner",
        "budget": 9,
    }
    with open_run(tmp_path / "run", meta) as writer:
        everything = run_pairs(
            make_cem_agent(model, CostWeights(position=1.0)),
            ToyEnv(),
            pairs,
            protocol,
            map_name="toy",
            geodesics=geodesics,
            writer=writer,
        )
    for ep, pair in zip(everything, pairs):
        assert np.hypot(*(ep.positions[-1] - np.asarray(pair.goal[:2]))) < 1e-3
        assert len(ep.actions) == 9 and ep.positions.dtype == np.float32
    alone = run_pairs(
        make_cem_agent(ToyWorldModel(), CostWeights(position=1.0)),
        ToyEnv(),
        pairs,
        protocol,
        map_name="toy",
        geodesics=geodesics,
        only=[2],
    )
    assert np.array_equal(alone[0].actions, everything[2].actions)
    # Resuming the run directory runs nothing again.
    with open_run(tmp_path / "run", meta) as writer:
        assert (
            run_pairs(
                make_cem_agent(model, CostWeights(position=1.0)),
                ToyEnv(),
                pairs,
                protocol,
                map_name="toy",
                geodesics=geodesics,
                writer=writer,
            )
            == []
        )
    assert [ep.pair_idx for ep in read_run(tmp_path / "run")[1]] == [0, 1, 2]
    with pytest.raises(KeyError):
        run_pairs(
            make_cem_agent(model, CostWeights(position=1.0)),
            ToyEnv(),
            pairs,
            protocol,
            map_name="toy",
            geodesics=geodesics,
            only=[9],
        )


def test_policy_agent_one_greedy_action_per_observation():
    policy = ToyPolicy()
    env, pair = ToyEnv(), toy_pair(0, goal=(70.0, 20.0, 0.0))
    episodes = run_pairs(
        PolicyAgent(policy),
        env,
        [pair],
        Protocol(warmup_tics=16, budget=8),
        map_name="toy",
        geodesics={0: 50.0},
    )
    assert env.calls[0] == ("reset", 16)
    assert episodes[0].actions.tolist() == [1] * 5 + [0] * 3
    frame, pose, goal = policy.seen[0]
    assert frame.shape == (6, 8, 3) and goal == (70.0, 20.0)
    assert type(pose) is tuple and all(type(v) is float for v in pose)
    assert len(policy.seen) == 8
    with pytest.raises(ValueError):
        run_pairs(
            PolicyAgent(policy),
            ToyEnv(),
            [pair],
            Protocol(budget=2),
            map_name="toy",
            geodesics={0: 1.0},
            options=Options(pose_noise_position=1.0),
        )


# ---------------------------------------------------------------------------- command line


@pytest.fixture
def toy_benchmark(tmp_path):
    """A one-map benchmark folder with a pairs file and a mask, and no geodesic table."""
    root = tmp_path / "bench"
    (root / "pairs" / "set").mkdir(parents=True)
    (root / "maps").mkdir()
    (root / "maps" / "M1.cfg").write_text("# toy\n")
    mask = np.zeros((60, 60), dtype=bool)
    mask[5:55, 5:55] = True
    save_mask(
        WalkableMask(mask=mask, xmin=-100.0, ymin=-100.0, ppu=0.25, name="M1"),
        root / "masks" / "M1.npz",
    )
    rows = ["# pair_idx ... src"]
    for i in range(2):
        p = toy_pair(i, goal=(40.0 + 10 * i, 20.0, 0.0))
        rows.append(
            f"{i:03d} {p.start[0]} {p.start[1]} {p.start[2]} {p.goal[0]} {p.goal[1]} "
            f"0.0 4 14 0.0 0.0 0.0 0 1,1,3,3 episode_{i:03d}.txt"
        )
    (root / "pairs" / "set" / "M1.txt").write_text("\n".join(rows) + "\n")
    (root / "benchmark.yaml").write_text(
        "name: toybench\nengine: vizdoom\nmaps: maps/{map}.cfg\nmasks: masks/{map}.npz\n"
        "splits:\n  seen: [M1, M2]\n"
        "pair_sets:\n  set:\n    split: seen\n    pairs: pairs/set/{map}.txt\n    max_replans: 2\n"
    )
    return root


def run_cli(monkeypatch, tmp_path, model, bench, extra: Sequence[str] = ()):
    sys.path.insert(0, str(REPO))
    import eval_planning

    ckpt = tmp_path / "toy.pt"
    ckpt.write_bytes(b"weights")
    built: list[dict[str, Any]] = []

    def fake_env(scenario, **kwargs):
        built.append(kwargs)
        return ToyEnv()

    monkeypatch.setattr(eval_planning, "load_method", lambda path, device: model)
    monkeypatch.setattr(eval_planning, "make_env", fake_env)
    monkeypatch.setattr(eval_planning, "NAV_TABLE", np.zeros((NUM_ACTIONS, 6)))
    out = tmp_path / "out"
    argv = [
        "--checkpoint",
        str(ckpt),
        "--benchmark",
        str(bench),
        "--pairs",
        "set",
        "--device",
        "cpu",
        "--out",
        str(out),
        *extra,
    ]
    assert eval_planning.main(argv) == 0
    return out, built


def test_cli_plans_a_world_model(monkeypatch, tmp_path, toy_benchmark, capsys):
    model = ToyWorldModel()
    model.cfg = {
        "planning": {"context_frames": 4, "cost": {"position": 1.0}, "cem": {"num_samples": 40}},
        "dataset": {"view": "perspective"},
    }
    out, built = run_cli(
        monkeypatch,
        tmp_path,
        model,
        toy_benchmark,
        ["--seed", "43", "planner.cem.horizon=12", "replan_every=4"],
    )
    meta, episodes = read_run(out)
    assert meta["method"] == "toy" and meta["seed"] == 43 and meta["seed_kind"] == "planner"
    assert meta["budget"] == 8 and meta["view"] == "pdoom"
    assert meta["protocol"]["cem"]["num_samples"] == 40 and meta["protocol"]["cem"]["horizon"] == 12
    assert meta["protocol"]["warmup_tics"] == 17
    assert built == [{"view_bob": 0.25, "seed": 43}]
    assert [(ep.map, ep.pair_idx, len(ep.actions)) for ep in episodes] == [
        ("M1", 0, 8),
        ("M1", 1, 8),
    ]
    assert all(ep.geodesic > 0 for ep in episodes)
    printed = capsys.readouterr().out
    assert "2 episodes | SR" in printed and "median time per plan" in printed
    json.loads((out / "run.json").read_text())


def test_cli_runs_a_policy(monkeypatch, tmp_path, toy_benchmark, capsys):
    out, built = run_cli(
        monkeypatch,
        tmp_path,
        ToyPolicy(),
        toy_benchmark,
        ["options.black_frames=true", "name=blind_toy"],
    )
    meta, episodes = read_run(out)
    assert meta["method"] == "blind_toy" and meta["seed"] == 7 and meta["seed_kind"] == "training"
    assert meta["protocol"]["warmup_tics"] == 16 and built == [{"view_bob": 0.25, "seed": 0}]
    assert len(episodes) == 2 and "SR" in capsys.readouterr().out


def test_cli_refusals(monkeypatch, tmp_path, toy_benchmark):
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, tmp_path, ToyPolicy(), toy_benchmark, ["--seed", "1"])
    with pytest.raises(KeyError):
        run_cli(monkeypatch, tmp_path, ToyPolicy(), toy_benchmark, ["planer.seed=1"])
    model = ToyWorldModel()
    model.cfg = {"planning": {"context_frames": 4, "cost": {"position": 1.0}},
                 "dataset": {"view": "perspective"}}
    # A mistyped protocol key is refused, not silently added.
    for typo in ("planner.matmul_precison=highest", "planner.warmup_tics.vizdom=3", "view=bev"):
        with pytest.raises(KeyError, match="no such key"):
            run_cli(monkeypatch, tmp_path, model, toy_benchmark, [typo])
    with pytest.raises(SystemExit, match="exactly one map"):
        run_cli(monkeypatch, tmp_path, model, toy_benchmark,
                ["--maps", "M1", "M2", "--pair-idx", "0"])
    # A --planning variant must belong to the checkpoint's method.
    with pytest.raises(ValueError, match="belongs to the method"):
        run_cli(monkeypatch, tmp_path, model, toy_benchmark, ["--planning", "dino_wm_prop"])
    # The checkpoint does not name its view.
    del model.cfg["dataset"]
    with pytest.raises(KeyError, match="view"):
        run_cli(monkeypatch, tmp_path, model, toy_benchmark)


def test_cli_refuses_what_it_would_ignore(monkeypatch, tmp_path, toy_benchmark):
    """Overrides swallowed by --maps, unknown maps, settings the checkpoint does not use, another
    dataset's benchmark, and a run folder that holds another run."""
    model = ToyWorldModel()
    model.cfg = {"planning": {"context_frames": 4, "cost": {"position": 1.0}},
                 "dataset": {"view": "perspective", "name": "pdoom"}}
    for extra, message in (
        (["--maps", "M1", "options.black_frames=true"], "before --maps"),
        (["--maps", "M7"], "no map of the set"),
        (["policy.seed=3"], "not used for a world model"),
        (["topdown.marker=dot"], "not used for a world model on the perspective view"),
    ):
        with pytest.raises(SystemExit, match=message):
            run_cli(monkeypatch, tmp_path, model, toy_benchmark, extra)
    with pytest.raises(SystemExit, match="not used for a policy"):
        run_cli(monkeypatch, tmp_path, ToyPolicy(), toy_benchmark, ["planner.cem.horizon=5"])
    out, _ = run_cli(monkeypatch, tmp_path, model, toy_benchmark, ["budget=2"])
    assert read_run(out)[0]["protocol"]["device"] == "cpu"
    with pytest.raises(SystemExit, match="holds another run.*--out"):
        run_cli(monkeypatch, tmp_path, model, toy_benchmark, ["budget=3"])
    model.cfg["dataset"]["name"] = "dmlab"  # a DMLab checkpoint on a ViZDoom benchmark
    with pytest.raises(SystemExit, match="trained on dmlab"):
        run_cli(monkeypatch, tmp_path, model, toy_benchmark, ["budget=2"])


def test_cli_recomputes_a_stale_geodesic(monkeypatch, tmp_path, toy_benchmark, caplog):
    """A table entry of another pair (or mask) is never used: the length is computed."""
    from jepath.planning.results import read_pairs, write_geodesic_table

    model = ToyWorldModel()
    model.cfg = {"planning": {"context_frames": 4, "cost": {"position": 1.0}},
                 "dataset": {"view": "perspective"}}
    pairs = read_pairs(toy_benchmark / "pairs" / "set" / "M1.txt")
    entries = {
        f"set/M1/{p.idx}": {"start": list(p.start[:2]), "goal": [0.0, 0.0], "geodesic": 1.0,
                            "mask_sha1": "other"}
        for p in pairs
    }  # fmt: skip
    write_geodesic_table(toy_benchmark / "geodesics.json", entries)
    out, _ = run_cli(monkeypatch, tmp_path, model, toy_benchmark, ["budget=2"])
    assert all(ep.geodesic > 1.0 for ep in read_run(out)[1])
    assert "describes another pair or mask" in caplog.text


def test_cli_method_planning_keys_and_row_names(monkeypatch, tmp_path, toy_benchmark):
    model = ToyWorldModel()
    model.cfg = {"planning": {"context_frames": 4, "cost": {"image": 1.0}},
                 "dataset": {"view": "perspective"}}
    out, _ = run_cli(
        monkeypatch,
        tmp_path,
        model,
        toy_benchmark,
        ["planning.cost.image=0.9", "planning.cost.position=0.1", "options.black_frames=true",
         "budget=3"],
    )
    meta, episodes = read_run(out)
    # planning.* keys are the method's own and may be added; black frames name a blind row.
    assert meta["protocol"]["planning"]["cost"] == {"image": 0.9, "position": 0.1}
    assert meta["method"] == "blind_toy" and meta["budget"] == 3
    assert all(len(ep.actions) == 3 for ep in episodes)
    policy = ToyPolicy()
    policy.blind = True  # a policy built to act on black frames
    (tmp_path / "policy").mkdir()
    out, _ = run_cli(monkeypatch, tmp_path / "policy", policy, toy_benchmark)
    assert read_run(out)[0]["method"] == "blind_toy_policy"


def test_cli_warns_when_a_history_dependent_engine_skips_pairs(
    monkeypatch, tmp_path, toy_benchmark, caplog
):
    model = ToyWorldModel()
    model.cfg = {"planning": {"context_frames": 4, "cost": {"position": 1.0}},
                 "dataset": {"view": "perspective"}}
    monkeypatch.setattr(ToyEnv, "engine", "dmlab")
    sys.path.insert(0, str(REPO))
    import eval_planning

    monkeypatch.setattr(eval_planning, "engine_of", lambda scenario: "dmlab")
    # The first pair alone has the engine history of an uninterrupted pass: no warning.
    out, _ = run_cli(monkeypatch, tmp_path, model, toy_benchmark,
                     ["budget=2", "--maps", "M1", "--pair-idx", "0"])
    assert "carries state from one episode to the next" not in caplog.text
    # A DeepMind Lab run is filed under the DMLab view, not under PADoom's.
    assert read_run(out)[0]["view"] == "dmlab"
    (tmp_path / "second").mkdir()
    run_cli(monkeypatch, tmp_path / "second", model, toy_benchmark,
            ["budget=2", "--maps", "M1", "--pair-idx", "1"])
    assert "carries state from one episode to the next" in caplog.text
    # DeepMind Lab has no top-down dataset.
    model.cfg["dataset"]["view"] = "bev"
    with pytest.raises(ValueError, match="view on dmlab"):
        run_cli(monkeypatch, tmp_path / "second", model, toy_benchmark)


def test_black_frames_reach_the_policy():
    policy = ToyPolicy()
    run_pairs(
        PolicyAgent(policy),
        ToyEnv(),
        [toy_pair(0)],
        Protocol(warmup_tics=16, budget=2),
        map_name="toy",
        geodesics={0: 1.0},
        options=Options(black_frames=True),
    )
    frames = [frame for frame, _, _ in policy.seen]
    assert len(frames) == 2 and not any(frame.any() for frame in frames)
    # The pose and goal it is given stay exact.
    assert policy.seen[0][1] == (20.0, 20.0, 0.0) and policy.seen[0][2] == (60.0, 40.0)


def test_paper_protocol_file():
    from jepath.config import load_yaml

    sys.path.insert(0, str(REPO))
    import eval_planning

    cfg = load_yaml("eval", "planning")
    assert CEMConfig.from_config(dict(cfg.planner.cem)) == CEMConfig()
    assert eval_planning.DEFAULT_SEED == 42 and "seeds" not in cfg and cfg.replan_every == 10
    assert cfg.engine.vizdoom.view_bob == 0.25
    assert cfg.planner.warmup_tics.vizdoom == 17 and cfg.policy.warmup_tics.vizdoom == 16
    assert cfg.planner.matmul_precision == "high" and cfg.budget is None


def test_top_down_view_is_drawn_from_the_engine_pose():
    from jepath.envs.topdown import TopDownRenderer

    mask = np.ones((80, 80), dtype=bool)
    renderer = TopDownRenderer(WalkableMask(mask=mask, xmin=-100.0, ymin=-100.0, ppu=0.25))
    env, pair = ToyEnv(), toy_pair(0)
    agent = ScriptAgent([1] * 3, context_frames=4)
    run_episode(agent, env, pair, None, Protocol(budget=3), renderer=renderer)
    frames = agent.contexts[0].frames
    assert frames.shape == (4, 240, 320, 3)
    assert np.array_equal(frames[-1], renderer.render(pair.start))
    goals = render_goal_frames(ToyEnv(), [pair], renderer)
    assert np.array_equal(goals[0], renderer.render(pair.goal))
