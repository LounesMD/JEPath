"""The shipped checkpoints: each file as listed in checkpoints/README.md, with a stored config
equal to what the current configs build for its row."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from jepath.checkpoint import read_checkpoint
from jepath.config import load_run_config
from jepath.methods import load_method
from jepath.methods.gciql import GCIQL

ROOT = Path(__file__).resolve().parents[1] / "checkpoints"
DATASETS = ("pdoom", "adoom", "dmlab", "procthor")
#: Method of a file, as its config stores it.
STORED_METHOD = {"blind_gciql": "gciql"}


def readme_rows() -> list[list[str]]:
    """Rows of the README table: file, size, md5, training step."""
    return [
        [cell.strip(" `") for cell in line.split("|")[1:-1]]
        for line in (ROOT / "README.md").read_text().splitlines()
        if line.startswith("| `")
    ]


def parse(file: str) -> tuple[str, str, int | None]:
    """(recipe, dataset, training seed) of a file named <recipe>_<dataset>[_s<seed>].pt."""
    stem, seed = Path(file).stem, None
    head, _, tail = stem.rpartition("_s")
    if tail.isdigit():
        stem, seed = head, int(tail)
    recipe, dataset = stem.rsplit("_", 1)
    assert dataset in DATASETS, file
    return recipe, dataset, seed


def run_config(recipe: str, dataset: str, seed: int | None) -> dict:
    """The config the current yamls build for a file's row, ``dataset.root`` left empty."""
    overrides = ["dataset.root=unset"]
    if seed is not None:
        overrides.append(f"train.seed={seed}")
    if dataset == "adoom" and recipe in ("dino_wm", "ts"):
        overrides.append("data.frame_transform=unit_square_resize")
    cfg = load_run_config(recipe, dataset, overrides)
    cfg["dataset"]["root"] = None
    return cfg


def test_the_readme_lists_every_file_once() -> None:
    rows = readme_rows()
    files = [row[0] for row in rows]
    assert len(rows) == 19 and len(set(files)) == len(files)
    assert all(len(row) == 4 and len(row[2]) == 32 for row in rows)
    present = sorted(path.name for path in ROOT.glob("*.pt"))
    assert not present or present == sorted(files)
    # Every file is described in the list below the table (a seed family by its s* pattern).
    text = (ROOT / "README.md").read_text()
    for file in files:
        recipe, dataset, seed = parse(file)
        name = file if seed is None else f"{recipe}_{dataset}_s*.pt"
        assert f"* `{name}`" in text or f"`{name}`, `" in text or f", `{name}`:" in text, file


@pytest.mark.parametrize("row", readme_rows(), ids=lambda row: row[0])
def test_checkpoint_matches_the_readme_and_the_current_configs(row: list[str]) -> None:
    file, _, md5, step = row
    path = ROOT / file
    if not path.exists():
        pytest.skip(f"{path} is not present (see checkpoints/README.md)")
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    assert digest.hexdigest() == md5
    ckpt = read_checkpoint(path)
    assert ckpt["step"] == int(step.replace(",", ""))
    recipe, dataset, seed = parse(file)
    assert ckpt["config"] == run_config(recipe, dataset, seed)
    assert ckpt["method"] == STORED_METHOD.get(recipe, recipe)
    if recipe in ("gciql", "blind_gciql", "gcbc"):
        policy = load_method(path)
        assert policy.cfg["train"]["seed"] == seed
        assert policy.blind == (recipe == "blind_gciql")
        assert isinstance(policy, GCIQL) == (recipe != "gcbc")
