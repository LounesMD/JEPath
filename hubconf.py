"""torch.hub entry points of the released JEPath world models.

    import torch
    model = torch.hub.load("LounesMD/JEPath", "jepath_pdoom")      # first-person Doom (PDoom)
    model = torch.hub.load("LounesMD/JEPath", "jepath_adoom")      # top-down Doom (ADoom)
    model = torch.hub.load("LounesMD/JEPath", "jepath_dmlab")      # DeepMind Lab mazes
    model = torch.hub.load("LounesMD/JEPath", "jepath_procthor")   # ProcTHOR houses
    model = torch.hub.load("LounesMD/JEPath", "jepath_pdoom", weights="checkpoints/jepath_pdoom.pt")

Each returns the model in eval mode (``device="cpu"`` by default). Without ``weights``, the file
is downloaded once from the v1.0 GitHub release into ``torch.hub.get_dir()/checkpoints`` and
checked against the md5 sum of checkpoints/README.md. The frozen DINOv2 encoder comes from the Hugging Face Hub through timm.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional, Union

import torch

dependencies = ["torch", "timm", "numpy", "einops", "omegaconf"]

# GitHub release that holds the .pt files.
RELEASE_URL = "https://github.com/LounesMD/JEPath/releases/download/v1.0"

# md5 sums of checkpoints/README.md
_MD5 = {
    "jepath_pdoom.pt": "906976b47de970abd2dc79c29171d49e",
    "jepath_adoom.pt": "c8fa53ec4d88b9a80e46159d55ff5206",
    "jepath_dmlab.pt": "b134f33409470fc6eb536f04fa81e412",
    "jepath_procthor.pt": "8b58be8de998669125e4f58d6d50efcf",
}


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _checkpoint(name: str, weights: Optional[Union[str, Path]]) -> Path:
    if weights is not None:
        return Path(weights)
    dst = Path(torch.hub.get_dir()) / "checkpoints" / name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            torch.hub.download_url_to_file(f"{RELEASE_URL}/{name}", str(dst), progress=True)
        except Exception as err:
            raise RuntimeError(
                f"could not download {name} from {RELEASE_URL} ({err}): pass weights=<path to {name}>"
            ) from err
    if _md5(dst) != _MD5[name]:
        raise RuntimeError(f"{dst} does not match the md5 sum of the release: delete it and retry")
    return dst


def _load(name: str, weights, device):
    path = _checkpoint(name, weights)
    from jepath.methods import load_method

    return load_method(path, device=device)


def jepath_pdoom(weights: Optional[Union[str, Path]] = None, device: str = "cpu"):
    """JEPath trained on PDoom, the first-person view of PADoom (the paper's main model)."""
    return _load("jepath_pdoom.pt", weights, device)


def jepath_adoom(weights: Optional[Union[str, Path]] = None, device: str = "cpu"):
    """JEPath trained on ADoom, the top-down view of PADoom."""
    return _load("jepath_adoom.pt", weights, device)


def jepath_dmlab(weights: Optional[Union[str, Path]] = None, device: str = "cpu"):
    """JEPath trained on the 50 DeepMind Lab mazes."""
    return _load("jepath_dmlab.pt", weights, device)


def jepath_procthor(weights: Optional[Union[str, Path]] = None, device: str = "cpu"):
    """JEPath trained on the 50 ProcTHOR-10k houses."""
    return _load("jepath_procthor.pt", weights, device)
