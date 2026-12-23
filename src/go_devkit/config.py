"""Configuration and local dataset directory conventions for go-devkit."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from go_devkit.registry import get_annotation, list_annotations

DEFAULT_DATA_ROOT = Path.home() / "go_dataset"


@dataclass(frozen=True)
class DataPaths:
    """Standardized local layout for The Great Outdoors Dataset."""

    root: Path

    @classmethod
    def resolve(cls, root: str | Path | None = None) -> "DataPaths":
        if root is not None:
            return cls(Path(root).expanduser().resolve())
        env_root = os.environ.get("GO_DATA_ROOT")
        if env_root:
            return cls(Path(env_root).expanduser().resolve())
        return cls(DEFAULT_DATA_ROOT)

    @property
    def bags_dir(self) -> Path:
        return self.root / "bags"

    @property
    def radar_dir(self) -> Path:
        return self.root / "radar_data"

    @property
    def annotations_dir(self) -> Path:
        # Ignore an empty sync directory. Select one release for all modalities.
        v2 = self.root / "annotations_v2"
        if v2.is_dir():
            for pkg in list_annotations():
                if any((v2 / name).exists() for name in self._annotation_names(pkg.key)):
                    return v2
        return self.root / "annotations"

    @property
    def calibration_dir(self) -> Path:
        return self.root / "calibration"

    def find_bag(self, bag_filename: str) -> Path | None:
        aliases = [bag_filename]
        if bag_filename.endswith("_newcal.bag"):
            aliases.append(bag_filename.replace("_newcal.bag", ".bag"))
        if bag_filename.startswith("route1_morning_"):
            aliases.append("tamu_" + bag_filename)
        elif bag_filename.startswith("tamu_route1_morning_"):
            aliases.append(bag_filename.removeprefix("tamu_"))

        for fname in aliases:
            for c in (
                self.bags_dir / fname,
                self.root / fname,
                self.root / "Spring" / fname,
                self.root / "Winter" / fname,
            ):
                if c.is_file():
                    return c
        for search_root in (self.bags_dir, self.root / "Spring", self.root / "Winter"):
            if search_root.is_dir():
                for fname in aliases:
                    for match in search_root.rglob(fname):
                        if match.is_file():
                            return match
        return None

    def find_radar_archive(self, archive_filename: str) -> Path | None:
        stem = archive_filename.removesuffix(".bag.tar.gz").removesuffix(".tar.gz")
        candidates = [
            self.radar_dir / archive_filename,
            self.radar_dir / stem,
            self.root / "radar" / archive_filename,
            self.root / archive_filename,
        ]
        for c in candidates:
            if c.exists():
                return c
        return None

    @staticmethod
    def _annotation_names(package_key: str) -> tuple[str, ...]:
        try:
            filename = get_annotation(package_key).filename
        except KeyError:
            return (package_key,)
        return (Path(filename).stem, package_key, filename)

    def find_annotation_dir(self, package_key: str) -> Path | None:
        primary = self.annotations_dir
        bases = (primary,) if primary.name == "annotations_v2" else (primary, self.root)
        for base in bases:
            for name in self._annotation_names(package_key):
                cand = base / name
                if cand.exists():
                    return cand
        return None

    def require_annotation_dir(self, key: str, task: str) -> Path:
        """Resolve a required package with recovery instructions for interrupted syncs."""
        found = self.find_annotation_dir(key)
        if found is not None:
            return found
        base = self.annotations_dir
        detail = ""
        if base.name == "annotations_v2":
            detail = (
                "The v2 sync may be incomplete. Finish syncing or select a different root. "
                "Files in annotations/ are excluded to keep releases separate. "
            )
        raise FileNotFoundError(
            f"Missing {key} in {base}. {detail}"
            f'Run `go-devkit download --task {task} --out "{self.root}"` to install it.'
        )
