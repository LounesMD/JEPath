"""The training commands of the README, run on the PADoom sample shipped in ``tests/data``.

Every world model (``jepath``, ``jepa_wm``, ``dino_wm``, ``ts``, ``nwm``, ``rae_nwm``) trains its
paper recipe (full-size model, pretrained frozen encoder) on the 8 episodes with one command::

    python train_world_model.py --method <method> --dataset pdoom \\
        dataset.root=tests/data/padoom_sample train.devices=1 \\
        train.batch_size=4 train.per_device_batch_size=4 train.total_steps=2 --out runs/sample

then runs it again with ``train.total_steps=3``, which resumes from ``runs/sample/last.pt``. On a
machine without a GPU the test adds ``train.accelerator=cpu train.precision=32``. The policies
(``gciql``, ``gcbc``) train 20 steps with ``train_policy.py ... train.steps=20
train.log_every_steps=10`` (``train.device=cpu`` without a GPU).
"""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from jepath.checkpoint import read_checkpoint
from jepath.config import load_yaml
from jepath.methods import load_method
from jepath.optim import schedule_factor

REPO = Path(__file__).resolve().parents[1]
#: (trainable parameters, trainable tensors, frozen parameters) printed by each world model.
PARAMETERS = {
    "jepath": ("114,177,412", 94, "22,057,344"),
    "jepa_wm": ("115,228,032", 96, "22,057,344"),
    "dino_wm": ("20,122,850", 73, "21,605,760"),
    "ts": ("3,216,242", 93, "21,605,760"),
    "nwm": ("86,945,824", 209, "170,599,687"),
    "rae_nwm": ("251,284,044", 290, "343,380,300"),
}
#: World models that validate (at the end of these short runs); NWM and RAE-NWM never do.
VALIDATING = ("jepath", "jepa_wm", "dino_wm", "ts")


def run(script: str, method: str, root: Path, out: Path, *overrides: str) -> str:
    """Run ``python <script> --method <method> --dataset pdoom ...``; return its log."""
    command = [sys.executable, script, "--method", method, "--dataset", "pdoom"]
    command += [f"dataset.root={root}", *overrides, "--out", str(out)]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True, timeout=1800)
    assert proc.returncode == 0, proc.stderr[-4000:]
    return proc.stderr


def train_world_model(method: str, root: Path, out: Path, total_steps: int) -> str:
    """The sample command of the README for a world model."""
    overrides = ["train.devices=1", "train.batch_size=4", "train.per_device_batch_size=4"]
    overrides += [f"train.total_steps={total_steps}"]
    if not torch.cuda.is_available():
        overrides += ["train.accelerator=cpu", "train.precision=32"]
    return run("train_world_model.py", method, root, out, *overrides)


def read_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.weights
@pytest.mark.parametrize("method", list(PARAMETERS))
def test_training_command_on_the_sample(method: str, sample_root: Path, tmp_path: Path) -> None:
    out = tmp_path / method
    log = train_world_model(method, sample_root, out, total_steps=2)
    params, tensors, frozen = PARAMETERS[method]
    assert f"trainable parameters {params} in {tensors} tensors, frozen {frozen}" in log
    assert "effective batch 4 = 1 devices x 4 per device x accumulate 1;" in log

    first = read_rows(out / "train.csv")[0]
    recipe = load_yaml("methods", method)
    # The recipe's learning rate (JEPath, JEPA-WM: 0 at the first update, the warmup's start).
    expected_lr = float(recipe["optim"]["lr"]) * schedule_factor(0, recipe["schedule"])
    assert int(first["step"]) == 0 and float(first["lr"]) == expected_lr
    assert all(math.isfinite(float(v)) for k, v in first.items() if k not in ("step", "epoch"))
    if method in VALIDATING:
        assert [int(r["step"]) for r in read_rows(out / "val.csv")] == [2]  # at the end
    else:
        assert not (out / "val.csv").exists()

    checkpoint = out / "checkpoints" / "step_0000002.pt"
    assert read_checkpoint(checkpoint)["step"] == 2
    model = load_method(checkpoint)
    assert model.name == method and not model.training

    log = train_world_model(method, sample_root, out, total_steps=3)
    assert "resumed at step 2" in log
    resumed = read_checkpoint(out / "checkpoints" / "step_0000003.pt")
    assert resumed["step"] == 3
    before = read_checkpoint(checkpoint)["state_dict"]
    assert any(not torch.equal(before[k], v) for k, v in resumed["state_dict"].items())


@pytest.mark.parametrize("method", ["gciql", "gcbc"])
def test_policy_training_command_on_the_sample(
    method: str, sample_root: Path, tmp_path: Path
) -> None:
    out = tmp_path / method
    overrides = ["train.steps=20", "train.log_every_steps=10"]
    if not torch.cuda.is_available():
        overrides += ["train.device=cpu"]
    run("train_policy.py", method, sample_root, out, *overrides)
    rows = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [10, 20]
    assert all(math.isfinite(v) for r in rows for v in r.values())
    checkpoint = out / "checkpoints" / "step_0000020.pt"
    assert read_checkpoint(checkpoint)["step"] == 20
    policy = load_method(checkpoint)
    assert policy.name == method and not policy.blind
    action = policy.act(np.zeros((240, 320, 3), np.uint8), (0.0, 0.0, 90.0), (300.0, -200.0))
    assert 0 <= action < 19
