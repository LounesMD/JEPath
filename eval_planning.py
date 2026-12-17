"""Closed-loop planning evaluation of a checkpoint on a benchmark (the paper's planning tables).

One process evaluates one checkpoint with one seed on one pair set, map after map (the paper ran
one process per map and seed; DeepMind Lab, whose engine carries history, takes one maze per
process), and appends one episode per pair to a run directory::

    python eval_planning.py --checkpoint checkpoints/jepath_pdoom.pt --benchmark padoom \\
        --pairs seen_hard [--maps MAP001 MAP002] [--seed 42] [--pair-idx 3] \\
        [--planning dino_wm_prop] [--out results/jepath/pdoom/seen_hard/seed42] [key=value ...]

* World models are planned with the cross-entropy method (``configs/eval/planning.yaml``, and
  the checkpoint's own ``planning:`` block: context frames, cost, CEM size). ``--planning
  <variant>`` takes the ``planning:`` block of ``configs/methods/<variant>.yaml`` instead (for
  instance DINO-WM_prop: the DINO-WM weights with the image + pose-embedding cost).
* Goal-conditioned policies are run greedily, one action per observation, with the same episode
  protocol.
* ``key=value`` arguments override the protocol (``replan_every=5``, ``planner.cem.horizon=5``,
  ``options.black_frames=true``) or the method's planning block
  (``planning.cost.image=0.993 planning.cost.position=0.007``). Write them before ``--maps``,
  which takes every word after it. Runs with other settings than a paper row need their own
  ``name=<row>``: ``scripts/score.py`` refuses to average runs whose settings differ.
* A GCIQL checkpoint is evaluated as Blind-GCIQL with ``options.black_frames=true``.

The run directory holds ``run.json`` and ``episodes.jsonl`` (:mod:`jepath.planning.results`);
a rerun with the same settings resumes it and skips the pairs already done. The success rate and
SPL printed at the end are those of the run directory's episodes; ``scripts/score.py`` turns
several runs (seeds) into a table cell.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import sys
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import ConfigKeyError

from jepath.benchmark import Benchmark
from jepath.config import load_yaml
from jepath.envs import engine_of, make_env
from jepath.envs.actions import NAV_TABLE
from jepath.envs.masks import load_mask
from jepath.envs.topdown import TopDownRenderer
from jepath.methods import Policy, WorldModel, load_method
from jepath.metrics import REACH_RADIUS, aggregate, geodesic, success_spl
from jepath.planning.cem import CEMConfig, DiscreteCEM
from jepath.planning.costs import CostWeights
from jepath.planning.evaluate import Agent, CEMAgent, PolicyAgent, Protocol, run_pairs, seed_episode
from jepath.planning.options import Options
from jepath.planning.results import (
    Episode,
    RunWriter,
    entry_matches,
    geodesic_entries,
    mask_fingerprint,
    open_run,
    pairs_sha256,
    read_pairs,
    read_run,
)

log = logging.getLogger("eval_planning")

#: Planner seed of a world-model run without ``--seed`` (the paper's cells: 42, 43 and 44).
DEFAULT_SEED = 42
#: Name of the observation in run descriptions, by (engine, view): the dataset recorded in that
#: view (``configs/data/<name>.yaml``).
VIEW_NAMES = {
    ("vizdoom", "perspective"): "pdoom",
    ("vizdoom", "bev"): "adoom",
    ("dmlab", "perspective"): "dmlab",
    ("procthor", "perspective"): "procthor",
}


# ------------------------------------------------------------------------------ configuration


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Closed-loop planning evaluation of a checkpoint on a benchmark.",
        epilog="Free key=value arguments override configs/eval/planning.yaml and planning.*.",
    )
    parser.add_argument("--checkpoint", required=True, type=Path, help="release checkpoint")
    parser.add_argument("--benchmark", default="padoom", help="benchmark name or folder")
    parser.add_argument("--pairs", required=True, help="pair set, e.g. seen_hard")
    parser.add_argument("--maps", nargs="+", help="maps to run (default: every map of the set)")
    parser.add_argument("--seed", type=int, help=f"planner seed (default: {DEFAULT_SEED})")
    parser.add_argument("--pair-idx", type=int, help="run this pair_idx only (with one map)")
    parser.add_argument("--planning", help="method variant whose planning: block to use")
    parser.add_argument(
        "--out", type=Path, help="run directory (default: results/<row>/<view>/<pairs>/seed<seed>)"
    )
    parser.add_argument("--device", default="cuda", help="torch device (default: cuda)")
    parser.add_argument("overrides", nargs="*", help="key=value overrides")
    return parser.parse_args(argv)


def planning_block(model: WorldModel, variant: Optional[str]) -> dict[str, Any]:
    """The ``planning:`` block of the checkpoint, or of the method variant ``variant``."""
    if variant is None:
        return OmegaConf.to_container(OmegaConf.create(model.cfg["planning"]), resolve=True)
    cfg = load_yaml("methods", variant)
    if cfg["method"] != model.name:
        raise ValueError(
            f"--planning {variant} belongs to the method {cfg['method']!r}, "
            f"the checkpoint is a {model.name!r}"
        )
    return OmegaConf.to_container(cfg["planning"], resolve=True)


def build_config(planning: Optional[dict[str, Any]], overrides: Sequence[str]) -> DictConfig:
    """The evaluation protocol, the method's planning block and the command-line overrides.

    An override must name a key of ``configs/eval/planning.yaml`` (a typo is an error, not a new
    key); keys under ``planning.`` are free, since each method has its own settings there.
    """
    cfg = load_yaml("eval", "planning")
    if planning is not None:
        cfg = OmegaConf.merge(cfg, {"planning": planning})
    OmegaConf.set_struct(cfg, True)
    if planning is not None:
        OmegaConf.set_struct(cfg.planning, False)
    for item in overrides:
        if "=" not in item:
            raise KeyError(f"override {item!r}: expected key=value")
        try:
            cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist([item]))
        except ConfigKeyError as error:
            raise KeyError(f"override {item!r}: no such key in the evaluation protocol") from error
    return cfg


def evaluation_view(model: Union[WorldModel, Policy], engine: str) -> str:
    """Observation the agent is evaluated on: the view it was trained on (``dataset.view``), on
    the benchmark of its training dataset (``dataset.name``)."""
    if "dataset" not in model.cfg or "view" not in model.cfg["dataset"]:
        raise KeyError("the checkpoint does not name its training view (dataset.view)")
    dataset = model.cfg["dataset"]
    view = dataset["view"]
    if (engine, view) not in VIEW_NAMES:
        views = sorted(v for e, v in VIEW_NAMES if e == engine)
        raise ValueError(f"view on {engine} must be one of {views}, got {view!r}")
    if "name" in dataset and dataset["name"] != VIEW_NAMES[(engine, view)]:
        raise SystemExit(
            f"the checkpoint was trained on {dataset['name']}, the benchmark runs {engine}: "
            "pass the benchmark of its dataset (--benchmark)"
        )
    return view


def check_overrides(overrides: Sequence[str], is_policy: bool, view: str) -> None:
    """Refuse an override of settings this checkpoint does not use (it would be ignored)."""
    unused = {"planner", "planning"} if is_policy else {"policy"}
    if view != "bev":
        unused.add("topdown")
    ignored = [item for item in overrides if item.split("=", 1)[0].split(".")[0] in unused]
    if ignored:
        kind = "policy" if is_policy else "world model"
        raise SystemExit(f"{ignored}: not used for a {kind} on the {view} view")


def row_name(cfg: DictConfig, model: Union[WorldModel, Policy], variant: Optional[str]) -> str:
    """Row a run is filed under: ``name=``, else the method (or ``--planning`` variant), with a
    ``blind_`` prefix when the agent is shown black frames."""
    if cfg.name is not None:
        return str(cfg.name)
    row = variant or model.name
    blind = bool(cfg.options.black_frames) or bool(getattr(model, "blind", False))
    return f"blind_{row}" if blind else row


def cem_settings(cfg: DictConfig) -> dict[str, Any]:
    """The protocol's CEM updated by the method's own (``planning.cem``, when it has one)."""
    method_cem = cfg.planning.cem if "cem" in cfg.planning else {}
    return OmegaConf.to_container(OmegaConf.merge(cfg.planner.cem, method_cem))


def make_agent(
    model: Union[WorldModel, Policy], cfg: DictConfig, num_actions: int, device: torch.device
) -> Agent:
    """A :class:`PolicyAgent` for a policy, a :class:`CEMAgent` for a world model."""
    if isinstance(model, Policy):
        return PolicyAgent(model, matmul_precision=cfg.policy.matmul_precision)
    cem = CEMConfig.from_config(cem_settings(cfg))
    if cem.horizon < cfg.replan_every:
        raise ValueError(f"the CEM horizon ({cem.horizon}) is shorter than replan_every")
    return CEMAgent(
        model,
        DiscreteCEM(cem, num_actions, device),
        CostWeights.from_config(OmegaConf.to_container(cfg.planning.cost)),
        context_frames=int(cfg.planning.context_frames),
        matmul_precision=cfg.planner.matmul_precision,
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def training_seed(model: Policy) -> int:
    """Seed a policy checkpoint was trained with: what varies between the runs of its row."""
    if "train" not in model.cfg or "seed" not in model.cfg["train"]:
        raise KeyError("the policy checkpoint does not record its training seed (train.seed)")
    return int(model.cfg["train"]["seed"])


# ---------------------------------------------------------------------------------------- run


def run_map(
    agent: Agent,
    cfg: DictConfig,
    bench: Benchmark,
    pair_set: str,
    map_name: str,
    *,
    protocol: Protocol,
    options: Options,
    view: str,
    engine_kwargs: dict[str, Any],
    geodesic_table: dict[tuple[str, int], dict[str, Any]],
    writer: RunWriter,
    pair_idx: Optional[int],
) -> None:
    """Run the pairs of one map: a fresh engine for the episodes, another one for the goals."""
    pairs = read_pairs(bench.pairs_file(pair_set, map_name))
    mask = load_mask(bench.mask(map_name))
    fingerprint = mask_fingerprint(mask)
    lengths = {}
    for p in pairs:
        entry = geodesic_table.get((map_name, p.idx))  # None: the table has no such pair
        if entry is not None and entry_matches(entry, p.start, p.goal, fingerprint):
            lengths[p.idx] = float(entry["geodesic"])
            continue
        if entry is not None:
            log.warning(
                "%s pair %d: the geodesic table describes another pair or mask, computing the "
                "length (rerun scripts/compute_geodesics.py)",
                map_name,
                p.idx,
            )
        lengths[p.idx] = geodesic(mask, p.start[:2], p.goal[:2])
    topdown = OmegaConf.to_container(cfg.topdown)
    renderer = TopDownRenderer(mask, **topdown) if view == "bev" else None
    expected_skip = bench.pair_set(pair_set).get("frame_skip")
    env = make_env(bench.scenario(map_name), **engine_kwargs)
    goal_env = None
    try:
        todo = [
            p.idx
            for p in pairs
            if (pair_idx is None or p.idx == pair_idx) and (map_name, p.idx) not in writer
        ]
        if env.engine == "dmlab" and todo != [p.idx for p in pairs[: len(todo)]]:
            log.warning(
                "%s: DeepMind Lab carries state from one episode to the next, so episodes run "
                "after skipping pairs (a resumed run, --pair-idx past the first pair) differ "
                "from those of one uninterrupted pass over the maze's pairs",
                map_name,
            )
        if expected_skip is not None and env.frame_skip != int(expected_skip):
            raise ValueError(
                f"{map_name}: the engine runs {env.frame_skip} sub-steps per action, the pair "
                f"set was recorded with {expected_skip}"
            )
        if isinstance(agent, CEMAgent) and env.num_actions != agent.cem.num_actions:
            raise ValueError(
                f"{map_name}: {env.num_actions} actions, the planner has {agent.cem.num_actions}"
            )
        if agent.needs_goal_frame:
            goal_env = make_env(bench.scenario(map_name), **engine_kwargs)
        run_pairs(
            agent,
            env,
            pairs,
            protocol,
            map_name=map_name,
            geodesics=lengths,
            goal_env=goal_env,
            renderer=renderer,
            options=options,
            writer=writer,
            only=None if pair_idx is None else [pair_idx],
        )
    finally:
        env.close()
        if goal_env is not None:
            goal_env.close()


def report(row: str, meta: dict[str, Any], episodes: list[Episode], agent: Optional[Agent]) -> None:
    """Print the success rate and SPL of a run directory's episodes."""
    if not episodes:
        print(f"{row}: no episode in {meta['pair_set']}")
        return
    scores = [success_spl(ep.positions, ep.goal, ep.geodesic) for ep in episodes]
    sr = aggregate([np.array([s.success for s in scores], dtype=float)])[0]
    spl = aggregate([np.array([s.spl for s in scores])])[0]
    print(
        f"{row} | {meta['benchmark']} {meta['pair_set']} | seed {meta['seed']} | "
        f"{len(episodes)} episodes | SR {sr:.1f} | SPL {spl:.1f} "
        f"(success: a pose within {REACH_RADIUS:g} units of the goal)"
    )
    if isinstance(agent, CEMAgent) and not math.isnan(agent.median_plan_seconds()):
        print(f"median time per plan: {agent.median_plan_seconds():.2f} s (first plan excluded)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("no CUDA device: pass --device cpu (plans then differ from the paper's)")

    bench = Benchmark.load(args.benchmark)
    try:
        pair_set = bench.pair_set(args.pairs)
    except KeyError as error:
        raise SystemExit(error.args[0]) from error
    available = bench.maps(args.pairs)
    if not available:
        raise SystemExit(f"no pairs file of the set {args.pairs!r} in {bench.root}")
    maps = args.maps or available
    misplaced = [m for m in maps if "=" in m]
    if misplaced:
        raise SystemExit(f"--maps takes every word after it: put {misplaced} before --maps")
    if args.pair_idx is not None and len(maps) != 1:
        raise SystemExit("--pair-idx needs exactly one map (--maps MAPxxx)")
    unknown = [m for m in maps if m not in available]
    if unknown:
        raise SystemExit(f"{unknown}: no map of the set {args.pairs!r} has this name")
    engine = engine_of(bench.scenario(maps[0]))
    if engine == "dmlab" and len(maps) > 1:
        raise SystemExit(
            "DeepMind Lab: one maze per process, as the paper's runs (--maps <maze>); the mazes "
            "of a set share the run directory (scripts/reproduce/dmlab.sh)"
        )

    model = load_method(args.checkpoint, device)
    is_policy = isinstance(model, Policy)
    if is_policy and (args.planning is not None or args.seed is not None):
        raise SystemExit(
            "--planning and --seed apply to world models; the seed of a policy run is the "
            "training seed of its checkpoint (a GCIQL checkpoint is evaluated as Blind-GCIQL "
            "with options.black_frames=true)"
        )
    if device.type != "cuda" and not is_policy:
        log.warning("planning on %s: the candidates come from another random stream", device)
    view = evaluation_view(model, engine)
    check_overrides(args.overrides, is_policy, view)
    cfg = build_config(None if is_policy else planning_block(model, args.planning), args.overrides)
    kind = cfg.policy if is_policy else cfg.planner
    if engine not in kind.warmup_tics:
        raise SystemExit(f"the protocol defines no warm-up for {engine}")

    if is_policy:
        seed, run_seed = int(kind.seed), training_seed(model)
    else:
        seed = run_seed = args.seed if args.seed is not None else DEFAULT_SEED
    if cfg.budget is not None:
        budget = int(cfg.budget)
    else:
        budget = int(pair_set["max_replans"]) * int(cfg.replan_every)
    protocol = Protocol(
        warmup_tics=int(kind.warmup_tics[engine]),
        budget=budget,
        actions_per_decision=int(cfg.replan_every),
        seed=seed,
    )
    options = Options.from_config(OmegaConf.to_container(cfg.options))
    engine_kwargs = dict(cfg.engine[engine]) if engine in cfg.engine else {}
    if engine == "vizdoom":  # the other engines take no seed: they are deterministic
        engine_kwargs["seed"] = seed if kind.engine_seed is None else int(kind.engine_seed)

    row = row_name(cfg, model, args.planning)
    recorded = {
        "device": device.type,
        "warmup_tics": protocol.warmup_tics,
        "replan_every": protocol.actions_per_decision,
        "matmul_precision": kind.matmul_precision,
        "engine": {"name": engine, **engine_kwargs},
        "options": options.to_dict(),
        "topdown": OmegaConf.to_container(cfg.topdown) if view == "bev" else None,
    }
    if not is_policy:
        recorded["planning"] = OmegaConf.to_container(cfg.planning)
        recorded["cem"] = cem_settings(cfg)
    meta = {
        "method": row,
        "benchmark": bench.name,
        "view": VIEW_NAMES[(engine, view)],
        "pair_set": args.pairs,
        "pairs_sha256": pairs_sha256(bench.pairs_dir(args.pairs)),
        "seed": run_seed,
        "seed_kind": "training" if is_policy else "planner",
        "budget": budget,
        "checkpoint": {"file": args.checkpoint.name, "sha256": file_sha256(args.checkpoint)},
        "protocol": recorded,
    }
    out = args.out or Path("results") / row / meta["view"] / args.pairs / f"seed{run_seed}"
    try:
        geodesic_table = geodesic_entries(bench.root, args.pairs)
    except (FileNotFoundError, KeyError):
        log.warning("no geodesic table for %s: computing the path lengths", args.pairs)
        geodesic_table = {}

    seed_episode(seed)
    agent = make_agent(model, cfg, len(NAV_TABLE), device)
    try:
        writer = open_run(out, meta)
    except ValueError as error:
        raise SystemExit(f"{error} (--out <folder>, or name=<row>)") from error
    with writer:
        log.info("run %s: %d episode(s) already done", out, len(writer.done))
        for map_name in maps:
            run_map(
                agent,
                cfg,
                bench,
                args.pairs,
                map_name,
                protocol=protocol,
                options=options,
                view=view,
                engine_kwargs=engine_kwargs,
                geodesic_table=geodesic_table,
                writer=writer,
                pair_idx=args.pair_idx,
            )
    _, episodes = read_run(out)
    report(row, meta, episodes, agent)
    return 0


if __name__ == "__main__":
    sys.exit(main())
