"""Build the evaluation pairs of a benchmark: expert routes, cut into (start, goal) pairs.

    python scripts/build_eval_pairs.py --benchmark padoom --pairs seen_hard --out pairs
    python scripts/build_eval_pairs.py --benchmark padoom --pairs seen_normal
        --maps MAP001 MAP002 --out pairs --routes <folder holding <map>/ route records>

For each map of the pair set this writes ``<out>/<set>/<map>.txt`` in the row format of
``benchmark/<name>/pairs/README.md`` (and, for the certified sets, ``<map>.random.tsv`` and
``<map>.heuristic.tsv``: the closest approach of each baseline). The route records are read from
``--routes <folder>/<map>/*.txt`` when given, else collected first into
``<out>/routes/<routes>/<map>/`` with the greedy expert of ``jepath/data/collect.py`` (a straight
line between start and goal must be blocked).

Two ways to cut pairs, chosen by the set (``PAIR_SETS``):

* windows (PADoom, DMLab): one pair per route at most, routes scanned in file-name order, at most
  10 pairs per map. A window of 10 actions starting at step 4 or later qualifies when its start
  and goal are at least 150 units apart, the straight line between them is blocked (a point of it
  off the mask or closer than 16 units to a wall) and the shortest path on the mask is at least
  1.05 times the straight line; the window with the largest path ratio is kept. Certified sets
  also roll two baselines in the engine from a teleport start at the window's start pose, both
  for 60 actions: a uniform random policy, seeded with ``default_rng([seed, pair_idx])`` for every
  seed of ``RANDOM_SEEDS``, and a blind goal-bearing controller; the window is kept only if
  neither comes within 50 units of the goal (and the controller's closest approach has no clear
  straight line to the goal). Windows are then tried in decreasing path ratio. ``pair_idx`` is
  the row number and keys the random stream: never renumber a certified file.
* whole routes (ProcTHOR): the start is the route's pose after its first 4 actions, the goal its
  last pose; a route qualifies with at least 15 actions after the start and a shortest path of at
  least 688 units. Among those, the largest set of at most 4 whose starts, goals and reversed
  trips are pairwise at least 160 units apart is kept (``medium_length``: the same pairs with the
  goal at 3/4 of the route's remaining actions).

The DMLab engine's motion depends on the calls made before in the same process
(benchmark/dmlab/README.md): its routes and certificates are rolled as the paper's were, one
maze per process (the script refuses several DMLab mazes in one call). The paper's ProcTHOR
houses received extra routes by hand; its pairs are reproduced from the paper's routes, not from
a fresh collection (docs/DATA.md).
"""

from __future__ import annotations

import argparse
import itertools
import logging
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from jepath.benchmark import Benchmark  # noqa: E402
from jepath.data.collect import WARMUP_SUBSTEPS, Recipe, collect  # noqa: E402
from jepath.data.routes import Route, read_route, route_files, write_route  # noqa: E402
from jepath.envs import make_env  # noqa: E402
from jepath.envs.actions import NAV_BUTTONS, NAV_TABLE  # noqa: E402
from jepath.envs.base import NavEnv, RestoreError  # noqa: E402
from jepath.envs.masks import WalkableMask, load_mask  # noqa: E402
from jepath.envs.pathfinding import (  # noqa: E402
    straight_line_clear,
    wall_distance_field,
    world_to_pixel_array,
)
from jepath.metrics import geodesic  # noqa: E402

log = logging.getLogger("build_eval_pairs")

# Window cut.
WINDOW = 10  # actions between the start and the goal
MIN_START_IDX = 4  # recorded actions before the start (the context an episode replays)
MIN_CHORD = 150.0  # start-goal distance, world units
CORRIDOR = 16.0  # half-width of the straight-line test (the agent's radius)
MIN_PATH_RATIO = 1.05  # shortest path / straight line
MAX_PAIRS = 10  # pairs per map
# Certificates (baselines that must fail).
BUDGET = 60  # actions
RADIUS = 50.0  # world units, strict
RANDOM_SEEDS = (0, 1, 2, 42, 43, 44)
# Whole-route cut (ProcTHOR).
CONTEXT_ACTIONS = 4
MIN_HORIZON = 15
MIN_GEODESIC = 688.0
MIN_SEPARATION = 160.0
ROUTE_PAIRS = 4
MEDIUM_FRACTION = 0.75


@dataclass(frozen=True)
class Routes:
    """The expert routes a pair set is cut from.

    Attributes:
        name: folder of the routes under ``<out>/routes/``.
        count: routes per map, or ``{map-name prefix: routes}``.
        seed: seed of the collection; plus the map's position in the split when ``by_position``.
        min_dist: smallest start-goal distance (``None``: the engine's default).
        topup_seeds: while a map has fewer than ``MAX_PAIRS`` pairs, ``count`` more routes are
            collected with the next of these seeds and the map is cut again.
    """

    name: str
    count: Union[int, dict[str, int]]
    seed: int
    by_position: bool = False
    min_dist: Optional[float] = None
    topup_seeds: tuple[int, ...] = ()


@dataclass(frozen=True)
class PairSet:
    """How a pair set is built: its routes, its cut and its certificates."""

    routes: Routes
    cut: str = "windows"  # "windows" or "routes"
    certify_random: bool = False
    certify_heuristic: bool = False
    goal_fraction: float = 1.0  # whole-route cut: share of the route's actions to the goal


PADOOM_NORMAL = Routes("normal", count=20, seed=42, min_dist=200.0)
PADOOM_HARD = Routes("hard", count=200, seed=42, min_dist=1200.0, topup_seeds=(43, 44))
DMLAB_ROUTES = Routes("expert", count={"dmu9x9": 600, "dmu11x11": 160}, seed=7000, by_position=True)
PROCTHOR_ROUTES = Routes("expert", count=20, seed=7000, by_position=True)

PAIR_SETS: dict[str, dict[str, PairSet]] = {
    "padoom": {
        "seen_normal": PairSet(PADOOM_NORMAL),
        "unseen_normal": PairSet(PADOOM_NORMAL),
        "seen_hard": PairSet(PADOOM_HARD, certify_random=True, certify_heuristic=True),
        "unseen_hard": PairSet(PADOOM_HARD, certify_random=True, certify_heuristic=True),
    },
    "dmlab": {
        "normal": PairSet(DMLAB_ROUTES, certify_random=True),
        "hard": PairSet(DMLAB_ROUTES, certify_random=True, certify_heuristic=True),
    },
    "procthor": {
        "long_horizon": PairSet(PROCTHOR_ROUTES, cut="routes"),
        "medium_length": PairSet(PROCTHOR_ROUTES, cut="routes", goal_fraction=MEDIUM_FRACTION),
    },
}

COLUMNS = (
    "# columns: pair_idx  start_x start_y start_heading  goal_x goal_y goal_heading  start_idx "
    "goal_idx  spawn_x spawn_y spawn_heading  spawn_idx  history_actions  src"
)


def pair_row(idx: int, route: Route, start_idx: int, goal_idx: int, src: str) -> str:
    """A pairs-file row: the route's poses at the two indices, its origin and its history."""
    sx, sy, sh = route.poses[start_idx]
    gx, gy, gh = route.poses[goal_idx]
    ox, oy, oh = route.poses[0]
    history = ",".join(str(a) for a in route.actions[:start_idx]) if start_idx > 0 else "-"
    return (
        f"{idx:03d}  {sx:+9.3f} {sy:+9.3f} {sh:+9.3f}  {gx:+9.3f} {gy:+9.3f} {gh:+9.3f}  "
        f"{start_idx:3d} {goal_idx:3d}  {ox:+9.3f} {oy:+9.3f} {oh:+9.3f}  {0:3d}  "
        f"{history:>11s}  {src}"
    )


# ------------------------------------------------------------------------------- baselines


@dataclass(frozen=True)
class Outcome:
    """A baseline's rollout(s) from a start pose: solved, or its closest approach and step."""

    solved: bool
    min_dist: float = math.inf
    min_step: int = 0
    refused: bool = False


def roll_random(
    env: NavEnv, start: Sequence[float], goal: Sequence[float], pair_idx: int
) -> Outcome:
    """The uniform random policy, once per seed of ``RANDOM_SEEDS``, stopping at the first success.

    Each rollout: reset, warm-up, teleport to ``start`` at rest, then ``BUDGET`` actions drawn by
    ``default_rng([seed, pair_idx]).integers(0, num_actions)``. ``min_dist`` / ``min_step`` are
    the closest approach over all rollouts (step 0 = at the teleport).
    """
    gx, gy = float(goal[0]), float(goal[1])
    best, best_step = math.inf, 0
    for seed in RANDOM_SEEDS:
        rng = np.random.default_rng([int(seed), int(pair_idx)])
        env.reset(warmup=WARMUP_SUBSTEPS)
        try:
            env.restore(*(float(v) for v in start))
        except RestoreError:
            return Outcome(False, refused=True)
        for step in range(BUDGET + 1):
            if step > 0:
                env.step(int(rng.integers(0, env.num_actions)))
            x, y, _ = env.pose()
            d = math.hypot(x - gx, y - gy)
            if d < best:
                best, best_step = d, step
            if d < RADIUS:
                return Outcome(True, best, best_step)
    return Outcome(False, best, best_step)


def goal_bearing(x: float, y: float, yaw: float, gx: float, gy: float) -> float:
    """Bearing of the goal in the agent's frame, degrees in (-180, 180], positive to the left."""
    rad = math.radians(yaw)
    dx, dy = gx - x, gy - y
    forward = dx * math.cos(rad) + dy * math.sin(rad)
    lateral = -dx * math.sin(rad) + dy * math.cos(rad)
    return math.degrees(math.atan2(lateral, forward))


def controller_buttons(bearing: float) -> frozenset[str]:
    """Buttons of the goal-bearing controller: walk, walk and turn, strafe and turn, or turn."""
    left = bearing > 0.0
    turn = "TURN_LEFT" if left else "TURN_RIGHT"
    if abs(bearing) < 20.0:
        return frozenset({"MOVE_FORWARD"})
    if abs(bearing) < 70.0:
        return frozenset({"MOVE_FORWARD", turn})
    if abs(bearing) < 135.0:
        return frozenset({"MOVE_LEFT" if left else "MOVE_RIGHT", turn})
    return frozenset({turn})


#: Action of each button set (the first table row with exactly those buttons).
ACTION_OF: dict[frozenset[str], int] = {}
for _action, _row in enumerate(NAV_TABLE):
    ACTION_OF.setdefault(frozenset(b for b, on in zip(NAV_BUTTONS, _row) if on), _action)


def roll_goal_bearing(
    env: NavEnv,
    start: Sequence[float],
    goal: Sequence[float],
    mask: WalkableMask,
    wall_distance: np.ndarray,
) -> Outcome:
    """The blind goal-bearing controller for ``BUDGET`` actions from a teleport to ``start``.

    The bearing is recomputed from the engine pose after every action. A rollout that fails but
    whose closest approach has a clear straight line to the goal counts as solved: circling a
    goal in the open is the controller's failure, not the map's.
    """
    gx, gy = float(goal[0]), float(goal[1])
    env.reset(warmup=WARMUP_SUBSTEPS)
    try:
        env.restore(*(float(v) for v in start))
    except RestoreError:
        return Outcome(False, refused=True)
    x, y, yaw = env.pose()
    best, best_step, best_xy = math.hypot(x - gx, y - gy), 0, (x, y)
    if best < RADIUS:
        return Outcome(True, best, 0)
    for step in range(1, BUDGET + 1):
        env.step(ACTION_OF[controller_buttons(goal_bearing(x, y, yaw, gx, gy))])
        x, y, yaw = env.pose()
        d = math.hypot(x - gx, y - gy)
        if d < best:
            best, best_step, best_xy = d, step, (x, y)
        if d < RADIUS:
            return Outcome(True, best, best_step)
    clear, _ = straight_line_clear(mask, wall_distance, best_xy, (gx, gy), CORRIDOR)
    return Outcome(clear, best, best_step)


# ---------------------------------------------------------------------------------- cuts


@dataclass(frozen=True)
class Window:
    start_idx: int
    goal_idx: int
    ratio: float


def passing_windows(route: Route, mask: WalkableMask, wall_distance: np.ndarray) -> list[Window]:
    """The windows of a route that pass the mask tests, in route order."""
    poses = route.poses
    windows = []
    for si in range(MIN_START_IDX, len(poses) - WINDOW):
        gi = si + WINDOW
        if math.hypot(*(poses[gi, :2] - poses[si, :2])) < MIN_CHORD:
            continue
        start = (float(poses[si, 0]), float(poses[si, 1]))
        goal = (float(poses[gi, 0]), float(poses[gi, 1]))
        cols, rows = world_to_pixel_array(mask, np.array([start, goal]))
        if not mask.mask[rows, cols].all():
            continue
        if straight_line_clear(mask, wall_distance, start, goal, CORRIDOR)[0]:
            continue
        length = geodesic(mask, start, goal)
        if math.isnan(length):
            continue
        chord = math.hypot(goal[0] - start[0], goal[1] - start[1])
        ratio = length / chord if chord > 0.0 else math.inf
        if ratio >= MIN_PATH_RATIO:
            windows.append(Window(si, gi, ratio))
    return windows


@dataclass
class Cut:
    """The pairs of one map and what certified them."""

    rows: list[str]
    random_rows: list[str]
    heuristic_rows: list[str]
    routes_read: int
    routes_total: int


def cut_windows(
    files: list[Path], mask: WalkableMask, pair_set: PairSet, env: Optional[NavEnv]
) -> Cut:
    """The window cut (module docstring) of one map's route records."""
    wall_distance = wall_distance_field(mask)
    cut = Cut([], [], [], 0, len(files))
    for path in files:
        if len(cut.rows) >= MAX_PAIRS:
            break
        cut.routes_read += 1
        route = read_route(path)
        windows = passing_windows(route, mask, wall_distance)
        if not windows:
            continue
        idx = len(cut.rows)
        if env is None:
            kept = max(windows, key=lambda w: w.ratio)
        else:
            kept = None
            for window in sorted(windows, key=lambda w: -w.ratio):
                start = route.poses[window.start_idx]
                goal = route.poses[window.goal_idx, :2]
                # The random policy first; the controller only on windows it fails.
                outcomes = []
                if pair_set.certify_random:
                    outcomes.append(roll_random(env, start, goal, idx))
                if pair_set.certify_heuristic and not any(o.solved or o.refused for o in outcomes):
                    outcomes.append(roll_goal_bearing(env, start, goal, mask, wall_distance))
                if not any(o.solved or o.refused for o in outcomes):
                    kept = window
                    break
            if kept is None:
                continue
            if pair_set.certify_random:
                cut.random_rows.append(f"{idx}\t{outcomes[0].min_dist:.3f}\t{outcomes[0].min_step}")
            if pair_set.certify_heuristic:
                o = outcomes[-1]
                cut.heuristic_rows.append(f"{idx}\t{o.min_dist:.3f}\t{o.min_step}")
        cut.rows.append(pair_row(idx, route, kept.start_idx, kept.goal_idx, path.name))
    return cut


def separation(starts: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """``(n, n)`` trip separation: the closest of two starts, two goals, or a trip and a reversed
    one; the diagonal is +inf."""
    dss = np.linalg.norm(starts[:, None] - starts[None], axis=-1)
    dgg = np.linalg.norm(goals[:, None] - goals[None], axis=-1)
    dsg = np.linalg.norm(starts[:, None] - goals[None], axis=-1)
    sep = np.minimum(np.minimum(dss, dgg), np.maximum(dsg, dsg.T))
    np.fill_diagonal(sep, np.inf)
    return sep


def most_separated(sep: np.ndarray) -> tuple[int, ...]:
    """The largest set of at most ``ROUTE_PAIRS`` candidates whose smallest pairwise separation
    is at least ``MIN_SEPARATION``, maximising that separation (ties: the earliest candidates)."""
    n = sep.shape[0]
    for k in range(min(ROUTE_PAIRS, n), 1, -1):
        pairs = list(itertools.combinations(range(k), 2))
        best, score = None, -math.inf
        subsets = itertools.combinations(range(n), k)
        while True:
            block = np.array(list(itertools.islice(subsets, 200_000)), dtype=np.int64)
            block = block.reshape(-1, k)
            if not len(block):
                break
            s = np.min(np.stack([sep[block[:, a], block[:, b]] for a, b in pairs], axis=1), axis=1)
            i = int(np.argmax(s))
            if s[i] > score:
                best, score = tuple(int(v) for v in block[i]), float(s[i])
        if score >= MIN_SEPARATION:
            return best
    return (0,) if n else ()


def cut_routes(files: list[Path], mask: WalkableMask, pair_set: PairSet) -> Cut:
    """The whole-route cut (module docstring) of one house's route records."""
    candidates = []
    for path in files:
        route = read_route(path)
        si, gi = CONTEXT_ACTIONS, len(route.actions)
        if gi - si < MIN_HORIZON:
            continue
        length = geodesic(mask, route.poses[si, :2], route.poses[gi, :2])
        if math.isnan(length) or length < MIN_GEODESIC:
            continue
        candidates.append((path.name, route, si, gi))
    starts = np.array([c[1].poses[c[2], :2] for c in candidates]).reshape(-1, 2)
    goals = np.array([c[1].poses[c[3], :2] for c in candidates]).reshape(-1, 2)
    rows = []
    for idx, j in enumerate(sorted(most_separated(separation(starts, goals)))):
        name, route, si, gi = candidates[j]
        goal_idx = si + math.floor(pair_set.goal_fraction * (gi - si) + 0.5)
        rows.append(pair_row(idx, route, si, goal_idx, name))
    return Cut(rows, [], [], len(files), len(files))


# ---------------------------------------------------------------------------------- routes


def route_count(routes: Routes, name: str) -> int:
    """Routes collected per map for ``routes`` on map ``name``."""
    if isinstance(routes.count, int):
        return routes.count
    return next(n for prefix, n in routes.count.items() if name.startswith(prefix + "_"))


def collect_routes(
    scenario: Path, mask: WalkableMask, folder: Path, seed: int, first: int, count: int,
    min_dist: Optional[float],
) -> None:
    """Collect ``count`` greedy expert routes ``episode_<first>..`` into ``folder``.

    The batch is written into a temporary folder and moved in when the run ends, so a batch is
    present entirely or not at all. A run that hits its attempt limit (10 per route) keeps the
    routes it has, as the paper's collections did.
    """
    names = [f"episode_{i:03d}.txt" for i in range(first, first + count)]
    if any((folder / name).exists() for name in names):
        return
    partial = folder / f".partial_{first}"
    shutil.rmtree(partial, ignore_errors=True)
    recipe = Recipe(explore=False, min_dist=min_dist, require_obstacle=True)
    kwargs = {"seed": seed} if scenario.suffix == ".cfg" else {}
    with make_env(scenario, **kwargs) as env:
        episodes = collect(env, mask, recipe, seed, record=False, max_attempts=10 * count)
        try:
            for name, episode in zip(names, episodes):
                write_route(partial / name, episode.route, header=f"route {name} (seed {seed})")
        except RuntimeError as error:
            log.warning("%s", error)
    for path in route_files(partial):
        path.replace(folder / path.name)
    shutil.rmtree(partial, ignore_errors=True)


# ---------------------------------------------------------------------------------- files


def write_cut(out_dir: Path, name: str, set_name: str, cut: Cut) -> None:
    """Write ``<out_dir>/<map>.txt`` (+ the certificate tables)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    header = [
        f"# {set_name} pairs of {name}: {len(cut.rows)} pairs from {cut.routes_read} of "
        f"{cut.routes_total} routes (scripts/build_eval_pairs.py)",
        COLUMNS,
    ]
    (out_dir / f"{name}.txt").write_text("\n".join([*header, *cut.rows]) + "\n")
    tables = (("random", "rand", cut.random_rows), ("heuristic", "heur", cut.heuristic_rows))
    for kind, prefix, rows in tables:
        if rows:
            head = f"pair_idx\t{prefix}_min_dist\t{prefix}_min_dist_step\n"
            (out_dir / f"{name}.{kind}.tsv").write_text(head + "".join(f"{r}\n" for r in rows))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--benchmark", required=True, help="benchmark name or folder")
    parser.add_argument("--pairs", required=True, help="pair set, e.g. seen_hard")
    parser.add_argument("--out", required=True, type=Path, help="output folder")
    parser.add_argument("--maps", nargs="+", help="maps (default: every map of the set)")
    parser.add_argument("--routes", type=Path, help="existing route records, <routes>/<map>/")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")

    bench = Benchmark.load(args.benchmark)
    sets = PAIR_SETS.get(bench.name, {})
    if args.pairs not in sets:
        raise SystemExit(f"{bench.name} has no pair set {args.pairs!r}; sets: {sorted(sets)}")
    pair_set = sets[args.pairs]
    split = bench.split(args.pairs)
    maps = args.maps or split
    unknown = [m for m in maps if m not in split]
    if unknown:
        raise SystemExit(f"{unknown} are not maps of {args.pairs} ({split[0]} ... {split[-1]})")
    if bench.spec["engine"] == "dmlab" and len(maps) > 1:
        raise SystemExit("DeepMind Lab: one maze per process, as the paper's (--maps <maze>)")
    for name in maps:
        scenario = bench.scenario(name)
        mask = load_mask(bench.mask(name))
        routes = pair_set.routes
        if args.routes is not None:
            folder, seeds = args.routes / name, ()
        else:
            folder = args.out / "routes" / routes.name / name
            seed = routes.seed + (split.index(name) if routes.by_position else 0)
            count = route_count(routes, name)
            collect_routes(scenario, mask, folder, seed, 0, count, routes.min_dist)
            seeds = routes.topup_seeds
        while True:
            files = route_files(folder)
            if pair_set.cut == "routes":
                cut = cut_routes(files, mask, pair_set)
            elif pair_set.certify_random or pair_set.certify_heuristic:
                # A fresh engine per cut (ViZDoom: engine seed 0, as the paper's sets).
                kwargs = {"seed": 0} if scenario.suffix == ".cfg" else {}
                with make_env(scenario, **kwargs) as env:
                    cut = cut_windows(files, mask, pair_set, env)
            else:
                cut = cut_windows(files, mask, pair_set, None)
            if len(cut.rows) >= MAX_PAIRS or not seeds:
                break
            count = route_count(routes, name)
            first = count * (len(routes.topup_seeds) - len(seeds) + 1)
            collect_routes(scenario, mask, folder, seeds[0], first, count, routes.min_dist)
            seeds = seeds[1:]
        write_cut(args.out / args.pairs, name, args.pairs, cut)
        log.info("%s %s: %d pairs", args.pairs, name, len(cut.rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
