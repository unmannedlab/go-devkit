"""Bundled dataset metadata registry (sequences, annotations, calibrations, sync CSVs, splits)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REGISTRY_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class SequenceMeta:
    name: str
    bag: str
    radar_archive: str | None
    campaign: str
    season: str
    length_km: float
    duration_min: float
    gps_point_count: int
    newcal_tf: bool
    bag_url: str | None
    radar_url: str | None
    radar_sync_status: str
    radar_sync_csv: str | None
    known_issues: tuple[str, ...] = field(default_factory=tuple)
    bag_sha256: str | None = None
    bag_size_bytes: int | None = None
    radar_sha256: str | None = None
    radar_size_bytes: int | None = None

    @property
    def is_clean(self) -> bool:
        return len(self.known_issues) == 0

    @property
    def calibration_file(self) -> Path:
        return REGISTRY_DIR / f"calib_{self.campaign}.yaml"

    @property
    def radar_sync_csv_path(self) -> Path | None:
        if not self.radar_sync_csv:
            return None
        p = REGISTRY_DIR / "radar_sync" / self.radar_sync_csv
        return p if p.is_file() else None

    @property
    def radar_rows_path(self) -> Path | None:
        """Measured radar row times, for recordings whose message headers are not a clock."""
        p = REGISTRY_DIR / "radar_rows" / f"{self.name}.npz"
        return p if p.is_file() else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "bag": self.bag,
            "radar_archive": self.radar_archive,
            "campaign": self.campaign,
            "season": self.season,
            "length_km": self.length_km,
            "duration_min": self.duration_min,
            "gps_point_count": self.gps_point_count,
            "newcal_tf": self.newcal_tf,
            "bag_url": self.bag_url,
            "radar_url": self.radar_url,
            "radar_sync_status": self.radar_sync_status,
            "radar_sync_csv": self.radar_sync_csv,
            "known_issues": list(self.known_issues),
            "is_clean": self.is_clean,
            "bag_sha256": self.bag_sha256,
            "bag_size_bytes": self.bag_size_bytes,
            "radar_sha256": self.radar_sha256,
            "radar_size_bytes": self.radar_size_bytes,
        }


@dataclass(frozen=True)
class AnnotationPackage:
    key: str
    filename: str
    modality: str
    task: str
    url: str
    description: str
    sha256: str | None = None
    size_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "filename": self.filename,
            "modality": self.modality,
            "task": self.task,
            "url": self.url,
            "description": self.description,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }


@lru_cache(maxsize=1)
def _load_sequences_raw() -> dict[str, Any]:
    return yaml.safe_load((REGISTRY_DIR / "sequences.yaml").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_annotations_raw() -> dict[str, Any]:
    return yaml.safe_load((REGISTRY_DIR / "annotations.yaml").read_text(encoding="utf-8"))


def normalize_sequence_name(name: str) -> str:
    """Normalize a bag filename, radar archive filename, or sequence ID to canonical ID."""
    s = Path(name).name
    for suffix in (".bag.tar.gz", ".tar.gz", ".bag"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    if s.startswith("tamu_route1_morning_"):
        s = s.removeprefix("tamu_")
    return s


def list_sequences(
    *,
    campaign: str | None = None,
    season: str | None = None,
    clean_only: bool = False,
    with_radar_only: bool = False,
) -> list[SequenceMeta]:
    """Return sequence metadata records, optionally filtered."""
    raw = _load_sequences_raw()["sequences"]
    out: list[SequenceMeta] = []
    for seq_name, entry in raw.items():
        meta = SequenceMeta(
            name=seq_name,
            bag=entry["bag"],
            radar_archive=entry.get("radar_archive"),
            campaign=str(entry["campaign"]),
            season=str(entry["season"]),
            length_km=float(entry["length_km"]),
            duration_min=float(entry["duration_min"]),
            gps_point_count=int(entry["gps_point_count"]),
            newcal_tf=bool(entry.get("newcal_tf", False)),
            bag_url=entry.get("bag_url"),
            radar_url=entry.get("radar_url"),
            radar_sync_status=str(entry.get("radar_sync_status", "unknown")),
            radar_sync_csv=entry.get("radar_sync_csv"),
            known_issues=tuple(entry.get("known_issues") or ()),
            bag_sha256=entry.get("bag_sha256"),
            bag_size_bytes=entry.get("bag_size_bytes"),
            radar_sha256=entry.get("radar_sha256"),
            radar_size_bytes=entry.get("radar_size_bytes"),
        )
        if campaign is not None and meta.campaign != str(campaign):
            continue
        if season is not None and meta.season.lower() != season.lower():
            continue
        if clean_only and not meta.is_clean:
            continue
        if with_radar_only and meta.radar_archive is None:
            continue
        out.append(meta)
    return out


def get_sequence(name: str) -> SequenceMeta:
    """Look up a single sequence by ID, bag name, or radar archive name."""
    norm = normalize_sequence_name(name)
    for seq in list_sequences():
        if seq.name == norm or seq.bag == name:
            return seq
    raise KeyError(
        f"Unknown sequence '{name}'. Available sequences: {[s.name for s in list_sequences()]}"
    )


def list_annotations() -> list[AnnotationPackage]:
    raw = _load_annotations_raw()["annotations"]
    return [
        AnnotationPackage(
            key=key,
            filename=v["filename"],
            modality=v["modality"],
            task=v["task"],
            url=v["url"],
            description=v["description"],
            sha256=v.get("sha256"),
            size_bytes=v.get("size_bytes"),
        )
        for key, v in raw.items()
    ]


def get_annotation(key: str) -> AnnotationPackage:
    for pkg in list_annotations():
        if pkg.key == key:
            return pkg
    raise KeyError(
        f"Unknown annotation package '{key}'. Available: {[p.key for p in list_annotations()]}"
    )


def list_calibration_assets() -> dict[str, dict[str, Any]]:
    return dict(_load_annotations_raw()["calibrations"])


def load_odometry_tracks() -> dict[str, Any]:
    return yaml.safe_load((REGISTRY_DIR / "splits" / "odometry.yaml").read_text(encoding="utf-8"))[
        "tracks"
    ]


def load_sequence_disjoint_split() -> dict[str, Any]:
    """Load the official cross-modal sequence-disjoint split manifest."""
    return yaml.safe_load(
        (REGISTRY_DIR / "splits" / "sequence_disjoint.yaml").read_text(encoding="utf-8")
    )


def get_hf_bucket() -> str:
    return str(_load_sequences_raw()["hf_bucket"])
