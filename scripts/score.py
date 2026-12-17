"""Score evaluation runs: success rate and SPL, mean +- standard deviation over runs.

Each argument is a run directory written by ``eval_planning.py`` (``run.json`` +
``episodes.jsonl``, see :mod:`jepath.planning.results`). Runs of the same method, view, benchmark
and pair set form one table cell; each run is one replicate (a planner seed of one checkpoint, or
a training seed of a policy: ``seed_kind`` in ``run.json``).

    python scripts/score.py results/jepath/pdoom/seen_hard/seed42 \\
        results/jepath/pdoom/seen_hard/seed43 results/jepath/pdoom/seen_hard/seed44 \\
        [--radius 25] [--ddof 1] [--out scores]

Metric (:func:`jepath.metrics.success_spl`): an episode succeeds when ANY pose it occupied lies
within ``--radius`` of the goal (inclusive; the agent is not asked to stop), and its SPL charges
the path walked up to the first such pose against the shortest-path length on the walkable mask.
A cell is the mean over the pairs of the set, in percent, then the mean and the standard
deviation (``--ddof``; 1 = sample standard deviation) over the runs.

Before scoring, every run is checked against the shipped benchmark (``--benchmark-root``): same
pair set (``pairs_sha256``), one episode per pair, the pairs file's start and goal, the geodesic
of ``geodesics.json``, the episode starting where the pair starts, and the full action budget.
The runs of a cell must also be replicates: distinct seeds, one budget, one evaluation protocol
(options, cost weights, CEM, engine settings, device; the engine seed may follow the planner seed),
and, for planner seeds, one checkpoint. A geodesic table entry must describe its pair (same start
and goal): a table left over from other pairs is an error.
A missing or short episode is an error unless ``--allow-missing``: a missing episode is then
left out (never counted as a failure, the table reports ``n / expected``) and a short one is
scored on the poses it has.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jepath.metrics import REACH_RADIUS, EpisodeScore, aggregate, success_spl  # noqa: E402
from jepath.planning.results import (  # noqa: E402
    GEODESICS_FILE,
    Episode,
    Key,
    entry_matches,
    geodesic_entries,
    load_geodesics,
    pairs_sha256,
    read_pairs,
    read_run,
)

#: Largest accepted distance, in world units, between the first pose of an episode and the start
#: of its pair. DeepMind Lab replays the approach to the start less exactly than the other engines.
START_TOLERANCE = {"dmlab": 5.0}
DEFAULT_START_TOLERANCE = 1.0
#: Largest accepted distance between an episode's start or goal and the pairs file's.
PAIR_TOLERANCE = 1e-3

PER_PAIR_COLUMNS = (
    "method", "view", "benchmark", "pair_set", "seed", "map", "pair_idx", "n_actions",
    "success", "spl", "geodesic", "path_len", "first_reach", "min_dist",
)  # fmt: skip
SUMMARY_COLUMNS = (
    "method", "view", "benchmark", "pair_set", "runs", "seeds", "seed_kind", "pairs",
    "episodes_min", "radius", "ddof", "sr_mean", "sr_std", "spl_mean", "spl_std",
    "sr_per_run", "spl_per_run",
)  # fmt: skip


@dataclass
class Run:
    """One run directory, read."""

    path: Path
    meta: dict[str, Any]
    episodes: dict[Key, Episode]


@dataclass
class Cell:
    """The runs of one (method, view, benchmark, pair set) and their scores."""

    key: tuple[str, str, str, str]
    runs: list[Run] = field(default_factory=list)
    expected: Optional[set[Key]] = None
    scores: list[dict[Key, EpisodeScore]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


def read_runs(run_dirs: Sequence[Path]) -> list[Run]:
    """Read every run directory; a directory given twice is an error."""
    resolved = [path.resolve() for path in run_dirs]
    repeated = [str(path) for path, n in Counter(resolved).items() if n > 1]
    if repeated:
        raise SystemExit(f"run directory given more than once: {repeated}")
    runs = []
    for path in run_dirs:
        try:
            meta, episodes = read_run(path)
        except (FileNotFoundError, ValueError) as error:
            raise SystemExit(f"cannot read {path}: {error}") from error
        runs.append(Run(path, meta, {episode.key: episode for episode in episodes}))
    return runs


def group_runs(runs: Sequence[Run]) -> list[Cell]:
    """Runs grouped by (method, view, benchmark, pair set), in order of first appearance."""
    cells: dict[tuple[str, str, str, str], Cell] = {}
    for run in runs:
        meta = run.meta
        key = (meta["method"], meta["view"], meta["benchmark"], meta["pair_set"])
        cells.setdefault(key, Cell(key)).runs.append(run)
    return list(cells.values())


def expected_pairs(pairs_dir: Path) -> dict[Key, tuple[tuple[float, ...], tuple[float, ...]]]:
    """``(map, pair_idx)`` -> (start, goal) of every pair of a pair-set directory."""
    if not pairs_dir.is_dir():
        raise SystemExit(
            f"no pair set at {pairs_dir}; point --benchmark-root at the benchmark folder or pass "
            "--no-pairs-check"
        )
    return {
        (path.stem, pair.idx): (pair.start, pair.goal)
        for path in sorted(pairs_dir.glob("*.txt"))
        for pair in read_pairs(path)
    }


def run_settings(meta: dict[str, Any]) -> str:
    """The evaluation protocol of a run, its engine seed written ``"run seed"`` when it is the run's
    own seed (the planner seed of a world model): what the replicates of a cell share."""
    if "protocol" not in meta:
        return "null"
    protocol = json.loads(json.dumps(meta["protocol"]))
    engine = protocol["engine"] if "engine" in protocol else {}
    if "seed" in engine and engine["seed"] == meta["seed"]:
        engine["seed"] = "run seed"
    return json.dumps(protocol, sort_keys=True)


def check_cell(cell: Cell, benchmark_root: Optional[Path]) -> tuple[list[str], list[str]]:
    """Consistency checks of one cell.

    Returns:
        ``(errors, gaps)``: ``errors`` always stop the scorer; ``gaps`` (missing or short
        episodes) stop it unless ``--allow-missing``.
    """
    errors: list[str] = []
    gaps: list[str] = []
    name = "/".join(cell.key)
    metas = [run.meta for run in cell.runs]
    for field_name in ("pairs_sha256", "budget", "seed_kind"):
        values = {str(meta[field_name]) for meta in metas}
        if len(values) > 1:
            errors.append(f"{name}: the runs disagree on {field_name}: {sorted(values)}")
    settings = [json.loads(text) or {} for text in {run_settings(meta) for meta in metas}]
    if len(settings) > 1:
        differing = sorted(
            key
            for key in set().union(*settings)
            if len({json.dumps(protocol.get(key), sort_keys=True) for protocol in settings}) > 1
        )
        errors.append(
            f"{name}: the runs were evaluated with different settings ({differing}): give each "
            "variant its own row (eval_planning.py name=<row>)"
        )
    seeds = Counter(meta["seed"] for meta in metas)
    for seed, count in seeds.items():
        if count > 1:
            errors.append(f"{name}: {count} runs share seed {seed}: they are not replicates")
    # Planner seeds are replicates of ONE checkpoint; training seeds have one checkpoint each.
    if metas[0]["seed_kind"] == "planner":
        checkpoints = {json.dumps(meta.get("checkpoint"), sort_keys=True) for meta in metas}
        if len(checkpoints) > 1:
            errors.append(
                f"{name}: planner-seed runs of different checkpoints: {sorted(checkpoints)}"
            )

    benchmark, pair_set = cell.key[2], cell.key[3]
    geodesics: dict[Key, float] = {}
    pairs: dict[Key, tuple[tuple[float, ...], tuple[float, ...]]] = {}
    if benchmark_root is not None:
        pairs_dir = benchmark_root / benchmark / "pairs" / pair_set
        pairs = expected_pairs(pairs_dir)
        cell.expected = set(pairs)
        digest = pairs_sha256(pairs_dir)
        for run in cell.runs:
            if run.meta["pairs_sha256"] != digest:
                errors.append(
                    f"{run.path}: pairs_sha256 differs from {pairs_dir}: the run used other pairs"
                )
        if (benchmark_root / benchmark / GEODESICS_FILE).is_file():
            geodesics = load_geodesics(benchmark_root / benchmark, pair_set)
            entries = geodesic_entries(benchmark_root / benchmark, pair_set)
            stale = sorted(
                key
                for key, (start, goal) in pairs.items()
                if key in entries and not entry_matches(entries[key], start, goal)
            )
            if stale:
                shown = ", ".join(f"{m}/{i}" for m, i in stale[:5])
                errors.append(
                    f"{benchmark_root / benchmark / GEODESICS_FILE}: {len(stale)} entries of "
                    f"{pair_set} describe other pairs ({shown}): rerun scripts/compute_geodesics.py"
                )
    else:
        cell.expected = set().union(*(run.episodes for run in cell.runs))

    tolerance = START_TOLERANCE.get(benchmark, DEFAULT_START_TOLERANCE)
    for run in cell.runs:
        budget = int(run.meta["budget"])
        missing = sorted(cell.expected - set(run.episodes))
        if missing:
            shown = ", ".join(f"{m}/{i}" for m, i in missing[:5])
            more = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
            gaps.append(f"{run.path}: {len(missing)} episode(s) missing: {shown}{more}")
        for key, episode in sorted(run.episodes.items()):
            where = f"{run.path}: episode {key[0]}/{key[1]}"
            if pairs:
                if key not in pairs:
                    errors.append(f"{where}: no such pair in the pair set")
                    continue
                start, goal = pairs[key]
                if _distance(episode.goal, goal) > PAIR_TOLERANCE:
                    errors.append(f"{where}: goal {episode.goal} != pairs file goal {goal[:2]}")
                if _distance(episode.start, start) > PAIR_TOLERANCE:
                    errors.append(f"{where}: start {episode.start} != pairs file start {start[:2]}")
            if geodesics and key not in geodesics:
                errors.append(f"{where}: no geodesic for this pair in {GEODESICS_FILE}")
            elif key in geodesics and not _same_length(episode.geodesic, geodesics[key]):
                errors.append(
                    f"{where}: geodesic {episode.geodesic!r} != {geodesics[key]!r} of the table"
                )
            if not episode.start_error <= tolerance:
                errors.append(
                    f"{where}: starts {episode.start_error:.3f} units from the pair's start "
                    f"(tolerance {tolerance})"
                )
            n_actions = len(episode.actions)
            if n_actions > budget:
                errors.append(f"{where}: {n_actions} actions, more than the budget of {budget}")
            elif n_actions < budget:
                gaps.append(f"{where}: {n_actions} of {budget} actions (episode cut short)")
    return errors, gaps


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _same_length(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


def score_cell(cell: Cell, radius: float, ddof: int, allow_missing: bool) -> None:
    """Score every episode of a cell and fill ``cell.scores`` and ``cell.summary``."""
    for run in cell.runs:
        budget = int(run.meta["budget"])
        cell.scores.append(
            {
                key: success_spl(episode.positions, episode.goal, episode.geodesic, radius)
                for key, episode in run.episodes.items()
                if key in cell.expected and (len(episode.actions) == budget or allow_missing)
            }
        )
    if any(not scores for scores in cell.scores):
        raise SystemExit(f"{'/'.join(cell.key)}: a run has no episode to score")
    sr_mean, sr_std, sr_runs = aggregate(
        [[s.success for s in scores.values()] for scores in cell.scores], ddof=ddof
    )
    spl_mean, spl_std, spl_runs = aggregate(
        [[s.spl for s in scores.values()] for scores in cell.scores], ddof=ddof
    )
    method, view, benchmark, pair_set = cell.key
    cell.summary = {
        "method": method,
        "view": view,
        "benchmark": benchmark,
        "pair_set": pair_set,
        "runs": len(cell.runs),
        "seeds": " ".join(str(run.meta["seed"]) for run in cell.runs),
        "seed_kind": cell.runs[0].meta["seed_kind"],
        "pairs": len(cell.expected),
        "episodes_min": min(len(scores) for scores in cell.scores),
        "radius": radius,
        "ddof": ddof,
        "sr_mean": sr_mean,
        "sr_std": sr_std,
        "spl_mean": spl_mean,
        "spl_std": spl_std,
        "sr_runs": sr_runs,
        "spl_runs": spl_runs,
        "sr_per_run": " ".join(f"{v:.4f}" for v in sr_runs),
        "spl_per_run": " ".join(f"{v:.4f}" for v in spl_runs),
        "zero_length_successes": sum(
            s.success and s.path_len == 0.0 for scores in cell.scores for s in scores.values()
        ),
        "no_geodesic": sum(
            math.isnan(run.episodes[key].geodesic)
            for run, scores in zip(cell.runs, cell.scores)
            for key in scores
        ),
    }


def cell_text(mean: float, std: float) -> str:
    """``mean +- std`` with one decimal; the mean alone when the spread is undefined (one run)."""
    return f"{mean:.1f}" if math.isnan(std) else f"{mean:.1f} +- {std:.1f}"


def print_table(cells: Sequence[Cell]) -> None:
    header = (
        f"{'method':<16} {'view':<6} {'pair set':<14} {'pairs':>9}  {'SR':>12}  {'SPL':>12}  "
        "per run (SR / SPL)"
    )
    print(header)
    print("-" * len(header))
    for cell in cells:
        s = cell.summary
        count = (
            f"{s['pairs']}"
            if s["episodes_min"] == s["pairs"]
            else f"{s['episodes_min']}/{s['pairs']}"
        )
        per_run = " ".join(f"{sr:.1f}/{spl:.1f}" for sr, spl in zip(s["sr_runs"], s["spl_runs"]))
        print(
            f"{s['method']:<16} {s['view']:<6} {s['pair_set']:<14} {count:>9}  "
            f"{cell_text(s['sr_mean'], s['sr_std']):>12}  "
            f"{cell_text(s['spl_mean'], s['spl_std']):>12}  "
            f"{per_run}  ({s['seed_kind']} seeds {s['seeds']})"
        )
    notes = []
    for cell in cells:
        s, name = cell.summary, "/".join(cell.key)
        if s["zero_length_successes"]:
            notes.append(f"{name}: {s['zero_length_successes']} success(es) at the start (SPL 0)")
        if s["no_geodesic"]:
            notes.append(f"{name}: {s['no_geodesic']} episode(s) without a geodesic (SPL 0)")
    ddof = cells[0].summary["ddof"]
    print(
        f"\nradius {cells[0].summary['radius']:g}, any executed pose; std over runs with "
        f"ddof={ddof} ({'sample' if ddof == 1 else 'population' if ddof == 0 else 'custom'})"
    )
    for note in notes:
        print(f"note: {note}")


def write_csvs(cells: Sequence[Cell], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "per_pair.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(PER_PAIR_COLUMNS)
        for cell in cells:
            for run, scores in zip(cell.runs, cell.scores):
                meta = run.meta
                for key in sorted(scores):
                    s, episode = scores[key], run.episodes[key]
                    writer.writerow(
                        [
                            meta["method"], meta["view"], meta["benchmark"], meta["pair_set"],
                            meta["seed"], key[0], key[1], len(episode.actions), s.success,
                            repr(s.spl), repr(episode.geodesic), repr(s.path_len),
                            s.first_reach, repr(s.min_dist),
                        ]
                    )  # fmt: skip
    with open(out_dir / "summary.csv", "w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        for cell in cells:
            writer.writerow(cell.summary)


def report(messages: Sequence[str], level: str, limit: int = 20) -> None:
    """Print the first ``limit`` messages to stderr, then how many were left out."""
    for message in messages[:limit]:
        print(f"{level}: {message}", file=sys.stderr)
    if len(messages) > limit:
        print(f"{level}: ... and {len(messages) - limit} more", file=sys.stderr)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("runs", nargs="+", type=Path, help="run directories")
    parser.add_argument(
        "--radius", type=float, default=REACH_RADIUS, help="reach radius (default: 25)"
    )
    parser.add_argument(
        "--ddof",
        type=int,
        default=1,
        help="delta degrees of freedom of the std over runs (default 1: sample std)",
    )
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=REPO_ROOT / "benchmark",
        help="folder holding <benchmark>/pairs/<pair set>/ and <benchmark>/geodesics.json "
        "(default: the repository's benchmark/)",
    )
    parser.add_argument(
        "--no-pairs-check",
        action="store_true",
        help="do not check the runs against the pairs files (custom pair sets)",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="score incomplete runs: missing episodes are left out (never counted as failures), "
        "short ones are scored on the poses they have",
    )
    parser.add_argument("--out", type=Path, help="write per_pair.csv and summary.csv here")
    args = parser.parse_args(argv)

    cells = group_runs(read_runs(args.runs))
    benchmark_root = None if args.no_pairs_check else args.benchmark_root
    errors: list[str] = []
    gaps: list[str] = []
    for cell in cells:
        cell_errors, cell_gaps = check_cell(cell, benchmark_root)
        errors += cell_errors
        gaps += cell_gaps
    report(errors, "error")
    report(gaps, "warning" if args.allow_missing else "error")
    if errors or (gaps and not args.allow_missing):
        if gaps and not args.allow_missing:
            print("(--allow-missing scores the episodes present)", file=sys.stderr)
        return 1

    for cell in cells:
        score_cell(cell, args.radius, args.ddof, args.allow_missing)
    print_table(cells)
    if args.out is not None:
        write_csvs(cells, args.out)
        print(f"\nwrote {args.out / 'per_pair.csv'} and {args.out / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
