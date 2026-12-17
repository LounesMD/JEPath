"""Odometry evaluation of a JEPath checkpoint on fixed test clips (the paper's odometry table).

    python eval_odometry.py --checkpoint checkpoints/jepath_pdoom.pt --dataset pdoom \\
        dataset.root=/data/PADoom [--clips benchmark/padoom/odometry/test_1k_K4_H10.csv] \\
        [--out results/odometry/jepath_pdoom] [--limit 64] [dataset.<key>=<value>]
    python eval_odometry.py --checkpoint checkpoints/jepath_pdoom.pt \\
        dataset.root=tests/data/padoom_sample --clips tests/data/padoom_sample/odometry_clips.csv

Each clip of the list is 14 frames of a test episode: 4 context frames, then 10 frames whose
poses are predicted (rows in ``jepath/odometry.py``). The paper's JEPath row is the position
error of ``visual_odometry`` after ``h`` steps, ``h`` = 1, 2, 4, 6, 8, 10 (``FDE@h``).

``--dataset`` names ``configs/data/<name>.yaml`` (default: the checkpoint's training dataset);
``dataset.<key>=<value>`` arguments override it. ``--clips`` defaults to the paper's list, which
names PADoom test episodes (PDoom or ADoom); another dataset needs its own list. ``--limit N``
keeps the first N clips (64: a one-minute check). The run is in float32 with strict float32
matrix products, as the paper's (planning uses TF32 products instead).

Outputs in ``--out``: ``odometry.json`` (settings, ADE / FDE of every row at every horizon),
``per_horizon.csv``, ``per_clip.csv`` and ``trajectories.npz`` (true and predicted poses).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
from omegaconf import OmegaConf

from jepath.checkpoint import read_config
from jepath.config import REPO_ROOT, load_yaml
from jepath.data.dataloader import EpisodeDataset
from jepath.data.transforms import make_frame_transform
from jepath.methods import load_method
from jepath.odometry import OdometryResult, run_odometry

log = logging.getLogger("eval_odometry")

CONTEXT_FRAMES = 4
HORIZON = 10
DEFAULT_CLIPS = REPO_ROOT / "benchmark" / "padoom" / "odometry" / "test_1k_K4_H10.csv"
#: Horizons printed in the paper's odometry table.
PRINTED_STEPS = (1, 2, 4, 6, 8, 10)
NUM_WORKERS = 4


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Odometry evaluation of a JEPath checkpoint on fixed test clips."
    )
    parser.add_argument("--checkpoint", required=True, type=Path, help="release checkpoint")
    parser.add_argument("--dataset", help="configs/data/<name>.yaml (default: the checkpoint's)")
    parser.add_argument("--clips", type=Path, help="episode,start_frame (default: the paper's)")
    parser.add_argument("--out", type=Path, help="output folder (default: results/odometry/...)")
    parser.add_argument("--limit", type=int, help="evaluate the first N clips only")
    parser.add_argument("--batch-size", type=int, default=32, help="clips per model call")
    parser.add_argument("--device", default="cuda", help="torch device (default: cuda)")
    parser.add_argument("overrides", nargs="*", help="dataset.<key>=<value> overrides")
    return parser.parse_intermixed_args(argv)


def read_clips(path: Path, limit: Optional[int] = None) -> list[tuple[str, int]]:
    """``(episode stem, first frame)`` of every clip of a clip list, in file order."""
    with open(path, newline="") as file:
        clips = [(row["episode"], int(row["start_frame"])) for row in csv.DictReader(file)]
    return clips[:limit] if limit is not None else clips


def dataset_config(name: str, overrides: Sequence[str]) -> dict[str, Any]:
    """``configs/data/<name>.yaml`` with ``dataset.<key>=<value>`` overrides applied (a key the
    file does not have is refused)."""
    cfg = OmegaConf.create({"dataset": load_yaml("data", name)})
    OmegaConf.set_struct(cfg, True)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    if OmegaConf.is_missing(cfg.dataset, "root"):
        raise SystemExit("set the dataset folder: dataset.root=/path/to/dataset")
    return OmegaConf.to_container(cfg.dataset, resolve=True, throw_on_missing=True)


def write_outputs(result: OdometryResult, out: Path, settings: dict[str, Any]) -> None:
    """``odometry.json``, ``per_horizon.csv``, ``per_clip.csv`` and ``trajectories.npz``."""
    out.mkdir(parents=True, exist_ok=True)
    summary = result.summary()
    rows = list(summary)
    (out / "odometry.json").write_text(json.dumps({**settings, "rows": summary}, indent=2) + "\n")

    columns = [f"{row}_{m}" for row in rows for m in ("ADE", "FDE")]
    with open(out / "per_horizon.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["h"] + columns)
        for h in range(result.truth.shape[1]):
            values = [summary[row][key][h] for row in rows for key in ("ade_at_h", "fde_at_h")]
            writer.writerow([h + 1] + [f"{v:.4f}" for v in values])

    errors = {row: result.errors(row) for row in rows}
    with open(out / "per_clip.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["clip", "episode", "start_frame"] + columns)
        for n, (episode, start) in enumerate(zip(result.episodes, result.start_frames)):
            values = [v for row in rows for v in (errors[row][n].mean(), errors[row][n, -1])]
            writer.writerow([n, episode, int(start)] + [f"{v:.4f}" for v in values])

    np.savez(
        out / "trajectories.npz",
        episode=np.array(result.episodes),
        start_frame=result.start_frames,
        context=result.context,
        truth=result.truth,
        **result.predictions,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # The paper's odometry run: float32 with strict float32 matrix products.
    torch.set_float32_matmul_precision("highest")

    trained_on = read_config(args.checkpoint)["dataset"]
    dataset = dataset_config(args.dataset or trained_on["name"], args.overrides)
    if dataset["view"] != trained_on["view"]:
        raise ValueError(
            f"the checkpoint was trained on the {trained_on['view']} view, "
            f"the {dataset['name']} dataset is {dataset['view']}"
        )
    test_folder = Path(str(dataset["root"])) / str(dataset["test_dir"])
    if not test_folder.is_dir():
        raise SystemExit(f"no test folder {test_folder}: set the dataset folder: dataset.root=...")
    if args.clips is None:
        if {dataset["name"], trained_on["name"]} - {"pdoom", "adoom"}:
            raise SystemExit(
                "the paper's clip list is PADoom's: pass --clips with a list for the "
                f"{trained_on['name']} dataset (scripts/build_odometry_clips.py builds one)"
            )
        args.clips = DEFAULT_CLIPS
    model = load_method(args.checkpoint, args.device)
    spec = model.data
    try:
        clips = EpisodeDataset(
            test_folder,
            regime="windows",
            clip_len=CONTEXT_FRAMES + HORIZON,
            frame_transform=make_frame_transform(spec.frame_transform, spec.frame_size),
            windows=read_clips(args.clips, args.limit),
            action_dim=int(dataset["action_dim"]),
        )
    except KeyError as error:
        raise SystemExit(
            f"{error.args[0]}: {args.clips} lists episodes of another dataset (the PADoom sample's "
            "list is tests/data/padoom_sample/odometry_clips.csv)"
        ) from error
    log.info("%d clips of %s, %s", len(clips), clips.directory, args.checkpoint.name)
    result = run_odometry(
        model,
        clips,
        CONTEXT_FRAMES,
        batch_size=args.batch_size,
        num_workers=NUM_WORKERS,
    )

    out = args.out or Path("results") / "odometry" / args.checkpoint.stem
    settings = {
        "checkpoint": args.checkpoint.name,
        "dataset": dataset["name"],
        "clips": {"file": args.clips.name, "count": len(clips)},
        "context_frames": CONTEXT_FRAMES,
        "horizon": HORIZON,
        "batch_size": args.batch_size,
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
    write_outputs(result, out, settings)
    for row, s in result.summary().items():
        fde = " ".join(f"{s['fde_at_h'][h - 1]:.2f}" for h in PRINTED_STEPS)
        log.info("%-16s FDE@h (h = 1 2 4 6 8 10): %s | ADE %.4f, FDE %.4f", row, fde, s["ADE"],
                 s["FDE"])
    log.info("results in %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
