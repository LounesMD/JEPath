"""ProcTHOR scenarios: the description a ProcTHOR environment is built from.

A scenario names one ProcTHOR-10k house (its JSON file, pinned by md5), the kinematics constants
of an action (world units per metre, move length, turn angle) and the observation (size, vertical
field of view, render quality). It is stored as a small YAML file with ``engine: procthor``; the
house JSON sits beside it, at the relative path the YAML gives::

    benchmark/procthor/scenarios/pth_train_03338.yaml
    benchmark/procthor/scenarios/houses/pth_train_03338.json

``house_json`` is always relative to the YAML's directory, so a scenario copied together with its
house never reads the original's house by accident.

The walkable mask of a house is built from the engine's own reachable lattice (the positions the
agent's centre can take) and dilated by only 6 world units, not by the body radius:
ProcTHOR's interior walls are zero-thickness planes and the lattice ends about 0.2 m from each
side, so points on the two sides of a wall can be as close as 0.41 m (33 units) and a 16-unit
dilation would merge them and erase the wall.

Nothing here imports ai2thor or numpy.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import numbers
import re
from pathlib import Path
from typing import Union

import yaml

SPLITS = ("train", "val", "test")
#: Render-quality names of AI2-THOR 5.0.0.
QUALITIES = (
    "Very Low",
    "Low",
    "Medium",
    "MediumCloseFitShadows",
    "High",
    "Very High",
    "Ultra",
    "High WebGL",
)

ENGINE = "procthor"
_ENGINE_KEY = "engine"
_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_MD5_RE = re.compile(r"[0-9a-f]{32}")

_STR_FIELDS = ("name", "split", "house_json", "house_md5", "quality")
_INT_FIELDS = ("house_index", "obs_width", "obs_height", "frame_skip")
_FLOAT_FIELDS = ("units_per_meter", "step_m", "turn_deg", "fov_deg", "fps", "mask_grid_m")


@dataclasses.dataclass(frozen=True)
class ProcTHORScenario:
    """One ProcTHOR navigation scenario: a house, the kinematics of an action, the observation.

    Attributes:
        name: scenario name; also names the walkable mask of the house.
        split: ProcTHOR-10k split of the house (``train``, ``val`` or ``test``).
        house_index: index of the house in that split.
        house_json: house file, relative to the scenario YAML's directory.
        house_md5: md5 of the house file's bytes.
        units_per_meter: world units per metre (80: AI2-THOR's 0.20 m body radius is 16 units).
        step_m: length of one move, in metres.
        turn_deg: angle of one turn, in degrees.
        fov_deg: Unity's VERTICAL field of view, in degrees (90 at 320 x 240 is 106.3 degrees
            horizontally).
        obs_width, obs_height: frame size, in pixels.
        quality: AI2-THOR render quality.
        frame_skip: composites per action (1: one action is one composite, see
            :mod:`jepath.envs.procthor.kinematics`).
        fps: frame rate of the recorded videos (cosmetic).
        mask_grid_m: grid of the reachable lattice the walkable mask is built from, in metres.
    """

    name: str
    split: str
    house_index: int
    house_json: str
    house_md5: str
    units_per_meter: float = 80.0
    step_m: float = 0.5
    turn_deg: float = 30.0
    fov_deg: float = 90.0
    obs_width: int = 320
    obs_height: int = 240
    quality: str = "Medium"
    frame_skip: int = 1
    fps: float = 5.0
    mask_grid_m: float = 0.1

    def __post_init__(self) -> None:
        for key in _STR_FIELDS:
            if not isinstance(getattr(self, key), str):
                raise ValueError(
                    f"scenario {self.name!r}: {key}={getattr(self, key)!r} must be a string"
                )
        # numbers.Integral / numbers.Real rather than int / float: a numpy scalar passes (and is
        # stored as the builtin, which YAML can write); a bool, or 5.0 for an integer, does not.
        for key in _INT_FIELDS:
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, numbers.Integral):
                raise ValueError(f"scenario {self.name!r}: {key}={value!r} must be an integer")
            object.__setattr__(self, key, int(value))
        for key in _FLOAT_FIELDS:
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise ValueError(f"scenario {self.name!r}: {key}={value!r} must be a number")
            if not math.isfinite(value):
                raise ValueError(f"scenario {self.name!r}: {key}={value!r} must be finite")
            object.__setattr__(self, key, float(value))
        if not _NAME_RE.fullmatch(self.name):
            raise ValueError(
                f"scenario name {self.name!r} must match {_NAME_RE.pattern} (it names files)"
            )
        if self.split not in SPLITS:
            raise ValueError(
                f"scenario {self.name!r}: split={self.split!r}, expected one of {SPLITS}"
            )
        if self.house_index < 0:
            raise ValueError(
                f"scenario {self.name!r}: house_index={self.house_index!r} must be >= 0"
            )
        if not self.house_json or Path(self.house_json).is_absolute():
            raise ValueError(
                f"scenario {self.name!r}: house_json={self.house_json!r} must be a path "
                "RELATIVE to the scenario YAML's directory"
            )
        if not _MD5_RE.fullmatch(self.house_md5):
            raise ValueError(
                f"scenario {self.name!r}: house_md5={self.house_md5!r} must be 32 lowercase "
                "hex digits"
            )
        for key in ("units_per_meter", "step_m", "fps", "mask_grid_m"):
            if getattr(self, key) <= 0:
                raise ValueError(
                    f"scenario {self.name!r}: {key}={getattr(self, key)!r} must be > 0"
                )
        if not 0 < self.turn_deg < 360:
            raise ValueError(
                f"scenario {self.name!r}: turn_deg={self.turn_deg!r} must be in (0, 360)"
            )
        if not 0 < self.fov_deg < 180:
            raise ValueError(
                f"scenario {self.name!r}: fov_deg={self.fov_deg!r} must be in (0, 180)"
            )
        for key in ("obs_width", "obs_height"):
            if getattr(self, key) < 1:
                raise ValueError(
                    f"scenario {self.name!r}: {key}={getattr(self, key)!r} must be >= 1"
                )
        if self.frame_skip < 1:
            raise ValueError(
                f"scenario {self.name!r}: frame_skip={self.frame_skip!r} must be >= 1"
            )
        if self.quality not in QUALITIES:
            raise ValueError(
                f"scenario {self.name!r}: quality={self.quality!r}, expected one of {QUALITIES}"
            )


_FIELD_NAMES = frozenset(f.name for f in dataclasses.fields(ProcTHORScenario))


def file_md5(path: Union[str, Path]) -> str:
    """Hex md5 of the bytes of ``path``."""
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def house_json_path(scenario: ProcTHORScenario, yaml_path: Union[str, Path]) -> Path:
    """Absolute path of the scenario's house file (resolved against the YAML's directory)."""
    return Path(yaml_path).absolute().parent / scenario.house_json


def load_scenario(path: Union[str, Path]) -> ProcTHORScenario:
    """Load a :class:`ProcTHORScenario` from a YAML file.

    The file must carry a top-level ``engine: procthor`` key and only keys the dataclass
    declares; every field is validated, and the house file must exist beside the YAML with the
    md5 the scenario pins. Every error names the file.
    """
    path = Path(path)
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping at the top level")
    if data.get(_ENGINE_KEY) != ENGINE:
        raise ValueError(
            f"{path}: missing or incorrect top-level '{_ENGINE_KEY}: {ENGINE}' key "
            f"(got {data.get(_ENGINE_KEY)!r})"
        )
    kwargs = {k: v for k, v in data.items() if k != _ENGINE_KEY}
    unknown = sorted(set(kwargs) - _FIELD_NAMES)
    if unknown:
        raise ValueError(f"{path}: unknown ProcTHOR scenario key(s): {unknown}")
    try:
        scenario = ProcTHORScenario(**kwargs)
    except (TypeError, ValueError) as err:
        raise type(err)(f"{path}: {err}") from err
    house = house_json_path(scenario, path)
    if not house.is_file():
        raise FileNotFoundError(
            f"{path}: house_json {scenario.house_json!r} not found at {house}"
        )
    found = file_md5(house)
    if found != scenario.house_md5:
        raise ValueError(
            f"{path}: the house file {house} has md5 {found} but the scenario pins "
            f"{scenario.house_md5}: the house was edited or swapped, and every mask and dataset "
            "built from the scenario describes another house"
        )
    return scenario


def write_scenario(scenario: ProcTHORScenario, path: Union[str, Path]) -> None:
    """Write ``scenario`` to ``path`` as YAML, the ``engine`` key first."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {_ENGINE_KEY: ENGINE, **dataclasses.asdict(scenario)}
    path.write_text(yaml.safe_dump(data, sort_keys=False))
