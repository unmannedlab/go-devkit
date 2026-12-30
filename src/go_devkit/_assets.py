"""Translate CLI selections into registry-backed assets for planning, recovery and verification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from go_devkit import download as dl
from go_devkit._splits import (
    SPLITS,
    install_split,
    split_cache,
    split_index,
    split_target,
    verify_tree,
)
from go_devkit._transfer import partial_path
from go_devkit.registry import REGISTRY_DIR, list_annotations, list_sequences


@dataclass(frozen=True)
class Asset:
    kind: str
    key: str
    path: Path
    size: int | None
    digest: str | None
    split: str | None = None

    @property
    def pending(self):
        if self.split:
            return split_cache(self.path).is_dir() and not self.path.exists()
        return bool(
            self.kind != "calibration"
            and (self.digest or (self.kind == "bag" and self.size))
            and partial_path(self.path).is_file()
        )

    def describe(self):
        return {
            "kind": self.kind,
            "key": self.key,
            "path": str(self.path),
            "split": self.split,
            "bytes": self.size,
            "checksum_available": bool(self.digest),
            "pending": self.pending,
            "exists": self.path.exists(),
        }

    def check(self):
        if not self.path.exists():
            return "incomplete" if self.pending else "missing"
        if self.split:
            verify_tree(self.path, self.digest)
            return "verified"
        if not self.path.is_file():
            raise ValueError("Expected a file")
        dl._validate_file_magic(self.path)
        size = self.path.stat().st_size
        if (
            self.kind == "mini"
            and size == dl._PRE_TRANSFER_MINI_SIZE
            and dl._sha256_file(self.path) == dl._PRE_TRANSFER_MINI_SHA256
        ):
            return "verified"
        if self.size is not None and size != self.size:
            raise ValueError(f"Expected {self.size} bytes, found {size}")
        if not self.digest:
            return "unverified"
        if dl._sha256_file(self.path) != self.digest:
            raise ValueError("SHA-256 mismatch")
        return "verified"

    def resume(self, paths):
        if self.kind == "continuous":
            return dl.download_continuous(paths.root)
        if self.kind == "route1-continuous":
            return dl.download_route1_continuous(paths.root)
        if self.kind == "trajectories":
            return dl.download_trajectories(paths.root)
        if self.split:
            return install_split(paths, dl.get_annotation(self.key), self.split)
        if self.path.is_file() and not self.path.is_symlink():
            part = partial_path(self.path)
            if self.digest or (
                not part.is_symlink() and part.is_file() and self.path.samefile(part)
            ):
                # Reuse a verified winner or finish cleaning a published hard link.
                try:
                    if self.kind == "mini":
                        url = dl.MINI_URL
                    elif self.kind == "annotation":
                        url = dl.get_annotation(self.key).url
                    else:
                        seq = dl.get_sequence(self.key)
                        url = seq.radar_url if self.kind == "radar" else seq.bag_url
                    return dl.download_url(
                        url, self.path, expected_size=self.size, expected_sha256=self.digest
                    )
                except ValueError:
                    pass
        if self.path.exists() or self.path.is_symlink():
            raise ValueError(
                f"Partial download beside {self.path}. To replace the original, rerun the original command with --overwrite."
            )
        if self.kind == "mini":
            dl.download_url(
                dl.MINI_URL, self.path, expected_sha256=self.digest, expected_size=self.size
            )
            return dl.download_mini(paths.root)
        if self.kind == "annotation":
            dl.download_annotations([self.key], root=paths.root, extract=False)
            return dl.download_annotations([self.key], root=paths.root)[self.key]
        return dl.download_sequences(
            [self.key],
            root=paths.root,
            include_bag=self.kind == "bag",
            include_radar=self.kind == "radar",
        )[self.key][self.kind]


def _annotations(paths, keys, split):
    for key in dict.fromkeys(keys):
        pkg = dl.get_annotation(key)
        if split:
            blocks, digest = split_index(pkg, split)
            size = sum(b["end"] - b["start"] for b in blocks)
            yield Asset("annotation", key, split_target(paths, pkg, split), size, digest, split)
        else:
            yield Asset(
                "annotation",
                key,
                dl._annotation_destination(paths) / pkg.filename,
                pkg.size_bytes,
                pkg.sha256,
            )


def _raw(paths, seq, bag, radar):
    if bag:
        yield Asset("bag", seq.name, paths.bags_dir / seq.bag, seq.bag_size_bytes, seq.bag_sha256)
    if radar:
        yield Asset(
            "radar",
            seq.name,
            paths.radar_dir / seq.radar_archive,
            seq.radar_size_bytes,
            seq.radar_sha256,
        )


def _calibrations(paths):
    for src in (
        REGISTRY_DIR / "calib_2024.yaml",
        REGISTRY_DIR / "calib_2025.yaml",
        REGISTRY_DIR / "calib_refined.yaml",
        *sorted((REGISTRY_DIR / "radar_sync").glob("*.csv")),
    ):
        base = paths.calibration_dir
        if src.suffix == ".csv":
            base = base / "radar_timestamp_sync"
        yield Asset(
            "calibration", src.name, base / src.name, src.stat().st_size, dl._sha256_file(src)
        )


def selection(paths, task, sequences, annotations, bag, radar, split):
    """With no selector, enumerate the known local cache without scanning arbitrary files."""
    mini = Asset("mini", "mini", paths.root / dl.MINI_FILENAME, dl.MINI_SIZE, dl.MINI_SHA256)
    continuous = Asset(
        "continuous",
        dl.CONTINUOUS_VERSION,
        paths.root / "trajectories" / dl.CONTINUOUS_VERSION / dl.CONTINUOUS_FILENAME,
        dl.CONTINUOUS_SIZE,
        dl.CONTINUOUS_SHA256,
    )
    route1 = Asset(
        "route1-continuous",
        dl.ROUTE1_VERSION,
        paths.root / "trajectories" / dl.ROUTE1_VERSION / dl.ROUTE1_FILENAME,
        dl.ROUTE1_SIZE,
        dl.ROUTE1_SHA256,
    )
    trajectories = Asset(
        "trajectories",
        dl.TRAJECTORY_VERSION,
        paths.root / "trajectories" / dl.TRAJECTORY_VERSION / dl.TRAJECTORY_FILENAME,
        dl.TRAJECTORY_SIZE,
        dl.TRAJECTORY_SHA256,
    )
    if task is not None and (sequences or annotations):
        raise ValueError("Do not combine --task with --sequence or --annotation.")
    if not sequences and (not bag or radar):
        raise ValueError("Use --bag/--no-bag and --with-radar only with --sequence.")
    if task is not None:
        if task not in dl.TASK_PRESETS:
            raise ValueError(f"Unknown task: {task}")
        spec = dl.TASK_PRESETS[task]
        annotations = spec.get("annotations")
        sequences = spec.get("sequences")
        bag, radar = spec.get("include_bag", True), spec.get("include_radar", False)
    if split is not None and (split not in SPLITS or sequences or not annotations):
        raise ValueError("--split requires an annotation task or key and train, val or test.")
    if task == "trajectories":
        yield trajectories
    elif task == "route1-continuous":
        yield route1
    elif task == "continuous":
        yield continuous
    elif task == "mini":
        yield mini
    elif task == "calibrations":
        yield from _calibrations(paths)
    elif sequences or annotations:
        if sequences and not (bag or radar):
            raise ValueError("When using --sequence with --no-bag, pass --with-radar.")
        yield from _annotations(paths, annotations or [], split)
        for seq in dl.select_sequences(sequences or [], bag, radar):
            yield from _raw(paths, seq, bag, radar)
    else:
        yield mini
        yield trajectories
        yield route1
        yield continuous
        yield from _calibrations(paths)
        for which in (None, *SPLITS):
            if which and not (paths.root / "splits" / which / "annotations").is_dir():
                continue
            yield from _annotations(paths, [p.key for p in list_annotations()], which)
        for seq in list_sequences():
            yield from _raw(paths, seq, True, bool(seq.radar_archive))


def verify_assets(assets):
    rows = []
    for item in assets:
        row = item.describe()
        try:
            row["status"] = item.check()
        except (OSError, ValueError) as exc:
            row.update(status="invalid", error=str(exc))
        rows.append(row)
    return rows
