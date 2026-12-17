"""The methods of the paper, one file per model.

World models: ``jepath`` (ours), ``jepa_wm``, ``dino_wm``, ``ts``, ``nwm``, ``rae_nwm``.
Goal-conditioned policies: ``gciql``, ``gcbc``.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import torch

from jepath.methods.base import Context, Goal, Policy, Rollout, WorldModel

__all__ = ["Context", "Goal", "Policy", "Rollout", "WorldModel", "build_method", "load_method"]

#: Registry: method name -> (module, class). Modules are imported on demand.
METHODS: dict[str, tuple[str, str]] = {
    "jepath": ("jepath.methods.jepath", "JEPath"),
    "jepa_wm": ("jepath.methods.jepa_wm", "JEPAWM"),
    "dino_wm": ("jepath.methods.dino_wm", "DinoWM"),
    "ts": ("jepath.methods.ts", "TemporalStraightening"),
    "nwm": ("jepath.methods.nwm", "NWM"),
    "rae_nwm": ("jepath.methods.rae_nwm", "RAENWM"),
    "gciql": ("jepath.methods.gciql", "GCIQL"),
    "gcbc": ("jepath.methods.gcbc", "GCBC"),
}


def build_method(
    cfg: Mapping[str, Any], stats: Optional[Mapping[str, Any]] = None
) -> Union[WorldModel, Policy]:
    """Instantiate the method named by ``cfg["method"]`` from its configuration.

    ``stats`` are the dataset statistics the method needs (``stats.json`` of the training set when
    training, the checkpoint's own ``stats`` when loading).
    """
    name = cfg["method"]
    if name not in METHODS:
        raise KeyError(f"unknown method {name!r}; available: {sorted(METHODS)}")
    module, cls = METHODS[name]
    return getattr(importlib.import_module(module), cls)(cfg, stats)


def load_method(
    path: Union[str, Path], device: Union[str, torch.device] = "cpu"
) -> Union[WorldModel, Policy]:
    """Rebuild a method from a release checkpoint, in eval mode on ``device``."""
    from jepath.checkpoint import check_frozen_modules, read_checkpoint

    ckpt = read_checkpoint(path)
    method = build_method(ckpt["config"], ckpt["stats"])
    method.load_checkpoint_state(ckpt["state_dict"])
    check_frozen_modules(method, ckpt["frozen"])
    return method.to(device).eval()
