"""Smoke test of the planning command on the real benchmark with the converted JEPath checkpoint.

One pair of PADoom MAP001 (Hard seen), one plan of a small cross-entropy search (8 candidates,
1 iteration) and 10 executed actions: the run must complete and write a run directory that
``scripts/score.py`` accepts. It checks the wiring (checkpoint, encoder weights, engine, runner,
results), not the paper numbers.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from jepath.config import REPO_ROOT
from jepath.planning.results import read_run

CHECKPOINT = REPO_ROOT / "checkpoints" / "jepath_pdoom.pt"


@pytest.mark.engine
@pytest.mark.gpu
@pytest.mark.weights
def test_one_small_plan_on_map001_writes_a_valid_run(tmp_path, capsys):
    pytest.importorskip("vizdoom")
    if not CHECKPOINT.is_file():
        pytest.skip(f"{CHECKPOINT} is not present (see checkpoints/README.md)")
    sys.path.insert(0, str(REPO_ROOT))
    import eval_planning

    out = tmp_path / "run"
    argv = [
        "--checkpoint", str(CHECKPOINT), "--benchmark", "padoom", "--pairs", "seen_hard",
        "--maps", "MAP001", "--pair-idx", "0", "--seed", "42", "--out", str(out),
        "budget=10", "planner.cem.num_samples=8", "planner.cem.num_elites=2",
        "planner.cem.iterations=1",
    ]  # fmt: skip
    assert eval_planning.main(argv) == 0

    meta, episodes = read_run(out)
    assert meta["method"] == "jepath" and meta["view"] == "pdoom"
    assert meta["seed"] == 42 and meta["seed_kind"] == "planner" and meta["budget"] == 10
    assert meta["protocol"]["cem"]["num_samples"] == 8
    assert json.loads((out / "run.json").read_text())["pair_set"] == "seen_hard"
    (episode,) = episodes
    assert (episode.map, episode.pair_idx) == ("MAP001", 0)
    assert episode.positions.shape == (11, 2) and episode.actions.shape == (10,)
    assert np.isfinite(episode.positions).all() and episode.start_error <= 1.0
    assert ((episode.actions >= 0) & (episode.actions < 19)).all()
    assert "1 episodes | SR" in capsys.readouterr().out

    scores = tmp_path / "scores"
    command = ["scripts/score.py", str(out), "--allow-missing", "--out", str(scores)]
    assert subprocess.run([sys.executable, *command], cwd=REPO_ROOT).returncode == 0
    assert (scores / "per_pair.csv").read_text().count("\n") == 2
