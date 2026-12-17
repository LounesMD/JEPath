"""Navigation environments: one interface (:class:`jepath.envs.base.NavEnv`), several engines.

``make_env`` builds the environment of a scenario file. Importing this package imports no
simulator: each engine's adapter is loaded only when one of its scenarios is opened.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Union

if TYPE_CHECKING:
    from jepath.envs.base import NavEnv

#: Engine name -> ``module:class`` of its adapter (constructor: ``Adapter(scenario, **kwargs)``).
ENGINES: dict[str, str] = {
    "vizdoom": "jepath.envs.vizdoom:VizDoomNavEnv",
    "dmlab": "jepath.envs.dmlab:DMLabNavEnv",
    "procthor": "jepath.envs.procthor:ProcTHORNavEnv",
}


def engine_of(scenario: Union[str, Path]) -> str:
    """Name of the engine that runs a scenario file.

    A ``.cfg`` file is a ViZDoom scenario; a ``.yaml`` file names its engine in a top-level
    ``engine:`` key.
    """
    path = Path(scenario)
    suffix = path.suffix.lower()
    if suffix not in {".cfg", ".yaml", ".yml"}:
        raise ValueError(f"{path}: a scenario is a ViZDoom .cfg file or a .yaml file")
    if not path.is_file():
        raise FileNotFoundError(f"no scenario file at {path}")
    if suffix == ".cfg":
        return "vizdoom"
    import yaml

    content = yaml.safe_load(path.read_text())
    engine = content.get("engine") if isinstance(content, dict) else None
    if engine not in ENGINES:
        raise ValueError(f"{path}: 'engine: {engine}' is not one of {sorted(ENGINES)}")
    return engine


def make_env(scenario: Union[str, Path], **kwargs: Any) -> "NavEnv":
    """Build the environment of a scenario file.

    Args:
        scenario: a ViZDoom ``.cfg`` (e.g. ``benchmark/padoom/maps/MAP001.cfg``) or a ``.yaml``
            scenario of another engine.
        **kwargs: forwarded to the engine's adapter (ViZDoom: ``seed``, ``view_bob``,
            ``frame_skip``; see :class:`jepath.envs.vizdoom.VizDoomNavEnv`).
    """
    module_name, class_name = ENGINES[engine_of(scenario)].split(":")
    adapter = getattr(importlib.import_module(module_name), class_name)
    return adapter(scenario, **kwargs)
