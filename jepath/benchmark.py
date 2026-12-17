"""A benchmark folder (``benchmark/<name>/benchmark.yaml``): its maps, masks and pair sets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from jepath.config import REPO_ROOT

UNPACK_COMMAND = "python scripts/benchmark_files.py unpack"


def packed_folders(folder: Path) -> list[str]:
    """Folders of a benchmark that are still packed in ``benchmark/archives/``.

    The repository ships ``maps/``, ``masks/``, ``pairs/`` and ``scenarios/`` of every benchmark
    as ``benchmark/archives/<benchmark>_<folder>.tar.gz`` (``scripts/benchmark_files.py``).
    """
    prefix = f"{folder.name}_"
    archives = (folder.parent / "archives").glob(f"{prefix}*.tar.gz")
    names = [archive.name[len(prefix) : -len(".tar.gz")] for archive in archives]
    return sorted(name for name in names if not (folder / name).is_dir())


@dataclass(frozen=True)
class Benchmark:
    """A benchmark folder (``benchmark/<name>/benchmark.yaml``): maps, masks and pair sets."""

    name: str
    root: Path
    spec: dict[str, Any]

    @classmethod
    def load(cls, name_or_folder: str) -> "Benchmark":
        """Load ``benchmark/<name>/benchmark.yaml``, or the ``benchmark.yaml`` of a folder."""
        folder = Path(name_or_folder)
        if not folder.is_dir():
            folder = REPO_ROOT / "benchmark" / name_or_folder
        spec_file = folder / "benchmark.yaml"
        if not spec_file.is_file():
            raise FileNotFoundError(f"no benchmark description at {spec_file}")
        packed = packed_folders(spec_file.parent.resolve())
        if packed:
            raise FileNotFoundError(
                f"benchmark {spec_file.parent.name}: {', '.join(packed)} not extracted from "
                f"benchmark/archives/; run `{UNPACK_COMMAND}` once"
            )
        spec = yaml.safe_load(spec_file.read_text())
        return cls(name=str(spec["name"]), root=spec_file.parent, spec=spec)

    def scenario(self, map_name: str) -> Path:
        """Scenario file of a map (what :func:`jepath.envs.make_env` opens)."""
        return self.root / self.spec["maps"].format(map=map_name)

    def mask(self, map_name: str) -> Path:
        """Walkable mask of a map."""
        return self.root / self.spec["masks"].format(map=map_name)

    def pair_set(self, name: str) -> dict[str, Any]:
        """Description of a pair set: ``split``, ``pairs`` (file pattern), ``max_replans``."""
        sets = self.spec["pair_sets"]
        if name not in sets:
            raise KeyError(f"benchmark {self.name} has no pair set {name!r}; sets: {sorted(sets)}")
        return sets[name]

    def pairs_file(self, pair_set: str, map_name: str) -> Path:
        return self.root / self.pair_set(pair_set)["pairs"].format(map=map_name)

    def pairs_dir(self, pair_set: str) -> Path:
        """Folder of a pair set's files: its fingerprint identifies the pairs in ``run.json``."""
        return (self.root / self.pair_set(pair_set)["pairs"]).parent

    def split(self, pair_set: str) -> list[str]:
        """All maps of a pair set's split (``maps`` keeps those that have a pairs file)."""
        return list(self.spec["splits"][self.pair_set(pair_set)["split"]])

    def maps(self, pair_set: str) -> list[str]:
        """Maps of a pair set's split that have a pairs file, in split order."""
        split = self.spec["splits"][self.pair_set(pair_set)["split"]]
        return [m for m in split if self.pairs_file(pair_set, m).is_file()]
