"""``train_policy.py`` end to end on the shipped PADoom sample (a few real episodes).

The runs that need many steps use the GPU; the CPU runs are kept to a few steps.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import train_policy as tp
from jepath.checkpoint import read_checkpoint
from jepath.data.stats import load_stats
from jepath.methods import build_method, load_method
from jepath.methods.gciql import GCIQL

#: The GPU when there is one: the four networks of GCIQL train slowly on a CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def run_config(method: str, root: Path, device: str = "cpu", **train: object) -> dict:
    overrides = {
        "steps": 12,
        "batch_size": 16,
        "log_every_steps": 4,
        "device": device,
        **train,
    }
    return tp.load_run_config(
        method,
        "pdoom",
        [f"dataset.root={root}", *(f"train.{k}={v}" for k, v in overrides.items())],
    )


def read_log(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]


def test_gciql_trains_and_saves(sample_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    path = tp.train(run_config("gciql", sample_root, DEVICE), out)
    assert path == out / "checkpoints" / "step_0000012.pt" and path.exists()
    assert (out / "config.yaml").exists()
    rows = read_log(out)
    assert [r["step"] for r in rows] == [4, 8, 12]
    assert {"loss_actor", "loss_q", "loss_v", "val_action_agreement", "val_value_mean"} <= set(
        rows[0]
    )
    assert all(np.isfinite(v) for r in rows for v in r.values())

    ckpt = read_checkpoint(path)
    assert ckpt["method"] == "gciql" and ckpt["step"] == 12
    assert ckpt["stats"] == {"pose_minmax": load_stats(sample_root / "stats.json")["pose_minmax"]}
    assert ckpt["config"]["train"]["seed"] == 42
    assert ckpt["config"]["dataset"]["view"] == "perspective"
    policy = load_method(path)
    assert isinstance(policy, GCIQL) and not policy.blind
    action = policy.act(np.zeros((240, 320, 3), np.uint8), (0.0, 0.0, 90.0), (300.0, -200.0))
    assert 0 <= action < 19


@pytest.mark.gpu
def test_gcbc_learns_on_the_sample(sample_root: Path, tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    out = tmp_path / "run"
    cfg = run_config("gcbc", sample_root, "cuda", steps=150, batch_size=64, log_every_steps=50)
    tp.train(cfg, out)
    rows = read_log(out)
    assert [r["step"] for r in rows] == [50, 100, 150]
    assert set(rows[0]) == {"step", "steps_per_second", "loss_actor", "val_action_agreement"}
    # Cross-entropy of 19 actions starts near log(19) = 2.94 and falls on a few episodes.
    assert rows[-1]["loss_actor"] < rows[0]["loss_actor"] < 3.2


def test_blind_gciql_trains_exactly_like_gciql(sample_root: Path, tmp_path: Path) -> None:
    """``blind`` acts at evaluation only: the same seed gives the same weights (CPU)."""
    paths = {
        method: tp.train(
            run_config(method, sample_root, steps=2, batch_size=8),
            tmp_path / method,
        )
        for method in ("gciql", "blind_gciql")
    }
    sighted, blind = (read_checkpoint(paths[m]) for m in ("gciql", "blind_gciql"))
    assert blind["config"]["model"]["blind"] and not sighted["config"]["model"]["blind"]
    for key, tensor in sighted["state_dict"].items():
        assert torch.equal(blind["state_dict"][key], tensor), key


def test_seed_fixes_the_initial_weights(
    sample_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing between the seeding and the construction of the networks draws a torch random
    number: the initial weights are those of ``build_method`` right after ``manual_seed``."""
    built = {}

    def spy(cfg, stats):
        built["policy"] = build_method(cfg, stats)
        built["initial"] = copy.deepcopy(built["policy"].state_dict())
        return built["policy"]

    monkeypatch.setattr(tp, "build_method", spy)
    cfg = run_config("gciql", sample_root, steps=1, batch_size=4)
    tp.train(cfg, tmp_path / "run")
    torch.manual_seed(cfg["train"]["seed"])
    reference = build_method(cfg, built["policy"].stats).state_dict()
    assert set(reference) == set(built["initial"])
    for key, tensor in reference.items():
        assert torch.equal(built["initial"][key], tensor), key


def test_frame_cache_is_written_then_reused(sample_root: Path, tmp_path: Path) -> None:
    prefix = tmp_path / "frames" / "padoom_sample"
    cfg = run_config("gcbc", sample_root, steps=2, batch_size=8, frame_cache=str(prefix))
    tp.train(cfg, tmp_path / "a")
    files = sorted(p.name for p in prefix.parent.iterdir())
    assert files == [
        "padoom_sample_train.frames.npy",
        "padoom_sample_train.meta.npz",
        "padoom_sample_val.frames.npy",
        "padoom_sample_val.meta.npz",
    ]
    stamp = {p: p.stat().st_mtime_ns for p in prefix.parent.iterdir()}
    tp.train(cfg, tmp_path / "b")
    assert {p: p.stat().st_mtime_ns for p in prefix.parent.iterdir()} == stamp
    a, b = (read_checkpoint(tmp_path / r / "checkpoints" / "step_0000002.pt") for r in "ab")
    for key, tensor in a["state_dict"].items():
        assert torch.equal(b["state_dict"][key], tensor)


def test_configuration_errors(sample_root: Path, tmp_path: Path) -> None:
    with pytest.raises(Exception, match="stepz"):
        run_config("gciql", sample_root, stepz=3)
    with pytest.raises(SystemExit, match="dataset.root"):
        tp.load_run_config("gciql", "pdoom", [])
    with pytest.raises(ValueError, match="train.steps"):
        tp.train(run_config("gcbc", sample_root, steps=0), tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_command_line(sample_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "cli"
    tp.main(
        [
            "--method",
            "gcbc",
            "--dataset",
            "pdoom",
            "--out",
            str(out),
            f"dataset.root={sample_root}",
            "train.steps=3",
            "train.batch_size=8",
            "train.device=cpu",
        ]
    )
    assert (out / "checkpoints" / "step_0000003.pt").exists()


def test_a_run_folder_is_never_overwritten(sample_root: Path, tmp_path: Path) -> None:
    """A second run into the same folder is refused before any frame is decoded."""
    out = tmp_path / "run"
    (out / "checkpoints").mkdir(parents=True)
    with pytest.raises(SystemExit, match="holds a run already"):
        tp.train(run_config("gcbc", sample_root, DEVICE), out)
    args = ["--method", "gcbc", "--dataset", "pdoom", f"dataset.root={sample_root}",
            "--out", str(tmp_path / "cli"), "train.seed=43"]  # fmt: skip
    with pytest.raises(SystemExit, match="holds a run already"):  # overrides after --out parse
        (tmp_path / "cli" / "checkpoints").mkdir(parents=True)
        tp.main(args)
