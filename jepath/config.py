"""Configuration: plain YAML files plus ``key=value`` overrides.

``configs/methods/<name>.yaml`` holds the paper recipe of one method (model, loss, data, optimiser,
schedule, training and planning settings). A file may start from another one with a top-level
``base: <name>`` key; its own keys then override the base.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence, Union

from omegaconf import DictConfig, OmegaConf

#: Root of the repository (the folder that holds ``configs/`` and ``benchmark/``).
REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def _resolve(kind: str, name: Union[str, Path]) -> Path:
    """``configs/<kind>/<name>.yaml``, or a yaml path (relative to the working directory if the
    file is there, else to the repository)."""
    path = Path(name)
    if path.suffix not in {".yaml", ".yml"}:
        return CONFIG_DIR / kind / f"{name}.yaml"
    if path.is_absolute() or (Path.cwd() / path).exists():
        return path
    return REPO_ROOT / path


def load_yaml(kind: str, name: Union[str, Path]) -> DictConfig:
    """Load ``configs/<kind>/<name>.yaml`` (or an explicit path), following ``base:`` links."""
    path = _resolve(kind, name)
    if not path.exists():
        raise FileNotFoundError(f"no configuration file {path}")
    cfg = OmegaConf.load(path)
    base = cfg.pop("base", None)
    if base is not None:
        cfg = OmegaConf.merge(load_yaml(kind, base), cfg)
    return cfg


def load_run_config(
    method: Union[str, Path], dataset: Union[str, Path], overrides: Sequence[str] = ()
) -> dict[str, Any]:
    """Configuration of a training run, as plain containers.

    The method yaml at top level, the data yaml (``configs/data/<dataset>.yaml``) under
    ``dataset``, then the ``key=value`` overrides. The merge is struct-locked, so a misspelled key
    is an error instead of a silently added entry.
    """
    cfg = load_yaml("methods", method)
    cfg["dataset"] = load_yaml("data", dataset)
    OmegaConf.set_struct(cfg, True)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    if OmegaConf.is_missing(cfg.dataset, "root"):
        raise SystemExit("set the dataset folder: dataset.root=/path/to/dataset")
    return to_plain(cfg)


def to_plain(cfg: Any) -> Any:
    """Convert a configuration to plain python containers (what a checkpoint stores)."""
    if isinstance(cfg, DictConfig) or OmegaConf.is_config(cfg):
        return OmegaConf.to_container(cfg, resolve=True)
    if isinstance(cfg, dict):
        return {str(k): to_plain(v) for k, v in cfg.items()}
    if isinstance(cfg, (list, tuple)):
        return [to_plain(v) for v in cfg]
    return cfg
