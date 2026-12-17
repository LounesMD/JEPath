"""Release checkpoints: one plain file per trained model.

A checkpoint is a ``torch.save`` of plain python containers and tensors, loadable with
``weights_only=True``::

    {"format": 1, "method": str, "config": dict, "state_dict": {name: tensor}, "stats": dict,
     "step": int, "frozen": {module name: sha256} or None, "source": dict or None}

``state_dict`` holds the trained tensors only. Frozen pretrained sub-modules (the DINOv2 backbone,
for instance) are rebuilt from their public weights; ``frozen`` stores a fingerprint of each so a
different backbone is detected at load time.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import torch
from torch import nn

from jepath.config import to_plain

FORMAT = 1


def state_fingerprint(module: nn.Module) -> str:
    """sha256 over the names, shapes, dtypes and bytes of a module's state dict (key-sorted)."""
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def frozen_fingerprints(method: nn.Module) -> dict[str, str]:
    """Fingerprint of every frozen pretrained sub-module of ``method``."""
    return {name: state_fingerprint(getattr(method, name)) for name in method.frozen_modules}


def check_frozen_modules(method: nn.Module, expected: Optional[Mapping[str, str]]) -> None:
    """Raise when a frozen sub-module differs from the one the checkpoint was trained with."""
    if not expected:
        return
    found = frozen_fingerprints(method)
    for name, digest in expected.items():
        if found.get(name) != digest:
            raise RuntimeError(
                f"frozen module {name!r} differs from the one this checkpoint was trained with "
                f"(expected sha256 {digest[:16]}..., found {str(found.get(name))[:16]}...). "
                "Check the pretrained weights that were downloaded."
            )


def save_checkpoint(
    path: Union[str, Path],
    method: nn.Module,
    *,
    step: int,
    source: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Write ``method`` as a release checkpoint and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT,
        "method": method.name,
        "config": to_plain(method.cfg),
        "state_dict": method.checkpoint_state(),
        "stats": to_plain(method.checkpoint_stats()),
        "step": int(step),
        "frozen": frozen_fingerprints(method) or None,
        "source": to_plain(source) if source is not None else None,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def read_checkpoint(path: Union[str, Path], *, mmap: bool = False) -> dict[str, Any]:
    """Read a release checkpoint (tensors on the CPU; ``mmap``: read from the file on access)."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=mmap)
    if not isinstance(ckpt, dict) or ckpt.get("format") != FORMAT:
        raise ValueError(f"{path} is not a release checkpoint of format {FORMAT}")
    return ckpt


def read_config(path: Union[str, Path]) -> dict[str, Any]:
    """The configuration stored in a release checkpoint, without reading its tensors."""
    return read_checkpoint(path, mmap=True)["config"]
