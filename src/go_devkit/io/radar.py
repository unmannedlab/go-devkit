"""Navtech CTS350-X Oxford-format polar PNG radar reader with automatic timestamp sync."""

from __future__ import annotations

import csv
import io
import json
import re
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from go_devkit.calibration import Calibration
from go_devkit.geometry import polar_to_cartesian_bev
from go_devkit.registry import SequenceMeta, get_sequence


@dataclass
class RadarScan:
    """Single 360-degree Navtech polar radar sweep."""

    timestamp_s: float        # Sweep-end timestamp in seconds (synced when sync table applied)
    duration_s: float         # ~0.25 s at 4 Hz
    polar: np.ndarray         # (N_az, N_bins) float32 intensity [0..255]
    azimuths_rad: np.ndarray  # (N_az,) float64 in [0, 2*pi), ROS CCW frame convention
    range_res_m: float        # 0.0438 m/bin
    valid_azimuths: np.ndarray | None = field(default=None)  # (N_az,) bool from Oxford col 10 == 255
    source_name: str = ""
    was_synced: bool = False
    is_sweep_end_stamp: bool = True
    in_lidar_clock: bool = False

    def __post_init__(self) -> None:
        if self.valid_azimuths is None:
            self.valid_azimuths = np.ones(self.polar.shape[0], dtype=bool)
        else:
            self.valid_azimuths = np.asarray(self.valid_azimuths, dtype=bool).ravel()

    @property
    def valid_fraction(self) -> float:
        assert self.valid_azimuths is not None
        return float(np.mean(self.valid_azimuths)) if self.valid_azimuths.size > 0 else 0.0

    def row_timestamps_lidar(self, calib: Calibration) -> np.ndarray:
        """Return per-azimuth LiDAR-clock timestamps for SE(3) motion compensation."""
        n = self.polar.shape[0]
        if self.in_lidar_clock:
            t_start = self.timestamp_s - self.duration_s if self.is_sweep_end_stamp else self.timestamp_s
            if n <= 1:
                return np.array([t_start], dtype=np.float64)
            return t_start + np.linspace(0.0, self.duration_s, n, dtype=np.float64)
        if self.is_sweep_end_stamp:
            return calib.radar_row_timestamps(self.timestamp_s, n_azimuths=n)
        t0 = self.timestamp_s + calib.radar_specs.raw_fftdata_header_offset_s
        if n <= 1:
            return np.array([t0], dtype=np.float64)
        return t0 + np.linspace(0.0, self.duration_s, n, dtype=np.float64)

    def to_cartesian(self, *, resolution_m: float = 0.25, size_px: int = 400) -> np.ndarray:
        """Render a (size_px, size_px) float32 Cartesian BEV image in the radar frame."""
        return polar_to_cartesian_bev(
            self.polar,
            self.azimuths_rad,
            self.range_res_m,
            resolution_m=resolution_m,
            size_px=size_px,
            valid_azimuths=self.valid_azimuths,
        )


def parse_timestamp_from_filename(name: str) -> float | None:
    stem = Path(name).stem
    m = re.search(r"(\d{10}\.\d+)", stem)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d{10,19})", stem)
    if not m:
        return None
    val = m.group(1)
    if len(val) == 10:
        return float(val)
    if len(val) == 13:
        return float(val) * 1e-3
    if len(val) == 16:
        return float(val) * 1e-6
    if len(val) == 19:
        return float(val) * 1e-9
    return None


def decode_oxford_polar_png(
    raw_or_img: bytes | np.ndarray | Image.Image,
    *,
    range_res_m: float = 0.0438,
    encoder_size: int = 5600,
    header_cols: int = 11,
    azimuth_cw: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode an Oxford 400x6011 uint8 Navtech polar PNG into (polar_float32, azimuths_rad, valid_mask).

    Header layout (11 columns):
      - cols 0:8: uint64 little-endian row timestamps (us) in synced archives
      - cols 8:10: uint16 little-endian Navtech azimuth encoder ticks in [0, 5600)
      - col 10: valid flag (255 = valid azimuth, 0 = missing/dropped packet)
      - cols 11:6011: 6000 uint8 range bins @ 0.0438 m/bin
    """
    if isinstance(raw_or_img, (bytes, bytearray)):
        img = np.asarray(Image.open(io.BytesIO(raw_or_img)).convert("L"), dtype=np.uint8)
    elif isinstance(raw_or_img, Image.Image):
        img = np.asarray(raw_or_img.convert("L"), dtype=np.uint8)
    else:
        img = np.asarray(raw_or_img, dtype=np.uint8)

    if img.ndim == 3:
        img = img[..., 0]
    n_az, n_cols = img.shape
    if n_cols <= header_cols:
        raise ValueError(f"Expected Oxford polar width > {header_cols}, got shape {img.shape}")

    enc_bytes = np.ascontiguousarray(img[:, 8:10])
    enc_ticks = enc_bytes.view("<u2").reshape(n_az).astype(np.float64)
    az_rad = (enc_ticks / float(encoder_size)) * 2.0 * np.pi
    if azimuth_cw:
        az_rad = (-az_rad) % (2.0 * np.pi)
    else:
        az_rad = az_rad % (2.0 * np.pi)

    valid_mask = img[:, 10] == 255 if header_cols >= 11 else np.ones(n_az, dtype=bool)
    polar = img[:, header_cols:].astype(np.float32)
    return polar, az_rad, valid_mask


class RadarSyncTable:
    """Mapping table from drifted original PNG microsecond stamps to synced stamps."""

    def __init__(self, orig_to_synced_us: dict[int, int]) -> None:
        self.orig_to_synced_us = orig_to_synced_us
        self.synced_set = set(orig_to_synced_us.values())

    @classmethod
    def from_csv(cls, csv_path: str | Path) -> "RadarSyncTable":
        mapping: dict[int, int] = {}
        with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                mapping[int(row["original_stamp_us"])] = int(row["synced_stamp_us"])
        return cls(mapping)

    def detect_archive_mode(self, stamp_us_list: list[int]) -> str:
        """Detect whether archive filenames are 'already_synced', 'needs_sync', or 'unknown'."""
        if not stamp_us_list:
            return "unknown"
        orig_hits = sum(1 for s in stamp_us_list if s in self.orig_to_synced_us)
        sync_hits = sum(1 for s in stamp_us_list if s in self.synced_set)
        if sync_hits > orig_hits and sync_hits > 0:
            return "already_synced"
        if orig_hits > 0:
            return "needs_sync"
        return "unknown"


class RadarArchive:
    """Lazy reader for Oxford polar radar `.tar.gz` archives or extracted directories.

    Automatically detects whether a sequence's archive has already been re-stamped or
    needs on-the-fly timestamp remapping (and extra-PNG trimming) via the bundled sync CSV.
    """

    def __init__(
        self,
        source: str | Path,
        *,
        sequence: str | SequenceMeta | None = None,
        calib: Calibration | None = None,
        apply_sync: bool = True,
        allow_unsynced: bool = False,
    ) -> None:
        self.source = Path(source)
        if not self.source.exists():
            raise FileNotFoundError(f"Radar archive not found: {self.source}")

        self.meta: SequenceMeta | None = None
        if isinstance(sequence, SequenceMeta):
            self.meta = sequence
        elif isinstance(sequence, str):
            self.meta = get_sequence(sequence)
        else:
            # Try inferring from filename or parent directory name
            for cand in (self.source.name, self.source.parent.name):
                try:
                    self.meta = get_sequence(cand)
                    break
                except KeyError:
                    continue

        if calib is not None:
            self.calib = calib
        elif self.meta is not None:
            self.calib = Calibration.for_sequence(self.meta.name)
        else:
            raise ValueError(
                f"Cannot infer GO sequence/campaign from '{self.source}'. "
                "Pass `sequence=<sequence_id>` or `calib=Calibration.from_campaign('2024'|'2025')` "
                "explicitly to avoid applying the wrong campaign calibration."
            )

        if self.meta is not None and self.calib.campaign != self.meta.campaign:
            raise ValueError("Radar calibration campaign does not match the selected sequence")
        self._is_dir = self.source.is_dir()
        self._allow_unsynced = allow_unsynced
        self._sync_table: RadarSyncTable | None = None
        self._entries: list[tuple[float, Path | tarfile.TarInfo, str, bool]] = []
        self._tar: tarfile.TarFile | None = None
        try:
            if not self._is_dir:
                # Keep the archive open for lazy scan decoding. close() owns it.
                self._tar = tarfile.open(self.source, "r:*")  # noqa: SIM115
            self.clock = self._read_clock()
            self._in_lidar_clock = self.clock == "lidar"
            if (
                apply_sync
                and not self._in_lidar_clock
                and self.meta is not None
                and self.meta.radar_sync_csv_path is not None
            ):
                self._sync_table = RadarSyncTable.from_csv(self.meta.radar_sync_csv_path)
            self._index_entries()
        except BaseException:
            self.close()
            raise

    def _read_clock(self) -> str:
        """Honor clock sidecars before deciding whether to apply a drift CSV."""
        records = []
        if self._tar is None:
            for folder in (self.source, self.source.parent):
                sidecar = folder / "metadata.json"
                if sidecar.is_file():
                    records.append(json.loads(sidecar.read_text(encoding="utf-8")))
                    break
        else:
            for member in self._tar.getmembers():
                if Path(member.name).name != "metadata.json":
                    continue
                if not member.isfile() or member.size > 1024 * 1024:
                    raise ValueError(f"Invalid radar metadata in {self.source}")
                stream = self._tar.extractfile(member)
                if stream is None:
                    raise ValueError(f"Unreadable radar metadata in {self.source}")
                with stream:
                    records.append(json.load(stream))
        clocks = set()
        for record in records:
            if not isinstance(record, dict):
                raise TypeError("Expected a JSON object for radar metadata")
            if "clock" in record:
                if record["clock"] not in ("radar", "lidar"):
                    raise ValueError("Unknown radar clock")
                clocks.add(record["clock"])
            if "lidar_offset_already_applied" in record:
                applied = record["lidar_offset_already_applied"]
                if not isinstance(applied, bool):
                    raise ValueError("Invalid radar clock flag")
                clocks.add("lidar" if applied else "radar")
        if len(clocks) > 1:
            raise ValueError(f"Conflicting radar clocks in {self.source}")
        return next(iter(clocks), "radar")

    def _index_entries(self) -> None:
        raw_items: list[tuple[int, float, Path | tarfile.TarInfo, str]] = []
        if self._is_dir:
            for p in sorted(self.source.rglob("*.png")):
                ts = parse_timestamp_from_filename(p.name)
                if ts is not None:
                    raw_items.append((int(round(ts * 1e6)), ts, p, p.name))
        else:
            assert self._tar is not None
            for m in self._tar.getmembers():
                if not m.isfile() or not m.name.lower().endswith(".png"):
                    continue
                ts = parse_timestamp_from_filename(m.name)
                if ts is not None:
                    raw_items.append((int(round(ts * 1e6)), ts, m, Path(m.name).name))

        stamps_us = [item[0] for item in raw_items]
        mode = self._sync_table.detect_archive_mode(stamps_us) if self._sync_table else "none"
        self.sync_mode = mode

        if mode == "unknown" and self._sync_table is not None and not self._allow_unsynced:
            self.close()
            raise ValueError(
                f"Radar archive '{self.source}' timestamps did not match either original or synced "
                f"entries in '{self.meta.radar_sync_csv if self.meta else 'sync CSV'}'. "
                "Verify sequence name or pass `allow_unsynced=True` to bypass."
            )

        indexed: list[tuple[float, Path | tarfile.TarInfo, str, bool]] = []
        for stamp_us, ts_s, ref, name in raw_items:
            if mode == "needs_sync" and self._sync_table is not None:
                if stamp_us not in self._sync_table.orig_to_synced_us:
                    # Drops extra out-of-bag PNGs (e.g., 2025-01-24-09-44-24_newcal)
                    continue
                synced_us = self._sync_table.orig_to_synced_us[stamp_us]
                indexed.append((synced_us * 1e-6, ref, name, True))
            elif mode == "already_synced":
                indexed.append((ts_s, ref, name, True))
            else:
                indexed.append((ts_s, ref, name, False))

        indexed.sort(key=lambda x: x[0])
        self._entries = indexed

    def close(self) -> None:
        if self._tar is not None:
            self._tar.close()
            self._tar = None

    def __enter__(self) -> "RadarArchive":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def timestamps(self) -> np.ndarray:
        return np.array([e[0] for e in self._entries], dtype=np.float64)

    def __getitem__(self, idx: int) -> RadarScan:
        ts_s, ref, name, was_synced = self._entries[idx]
        if isinstance(ref, Path):
            raw = ref.read_bytes()
        else:
            assert self._tar is not None
            fh = self._tar.extractfile(ref)
            if fh is None:
                raise RuntimeError(f"Failed to read tar member {ref.name}")
            raw = fh.read()
        specs = self.calib.radar_specs
        polar, az, valid_mask = decode_oxford_polar_png(
            raw,
            range_res_m=specs.range_resolution_m,
            encoder_size=specs.encoder_size,
            header_cols=specs.oxford_header_cols,
            azimuth_cw=(specs.azimuth_convention.lower() == "cw"),
        )
        return RadarScan(
            timestamp_s=ts_s,
            duration_s=specs.sweep_duration_s,
            polar=polar,
            azimuths_rad=az,
            range_res_m=specs.range_resolution_m,
            valid_azimuths=valid_mask,
            source_name=name,
            was_synced=was_synced or self._in_lidar_clock,
            is_sweep_end_stamp=True,
            in_lidar_clock=self._in_lidar_clock,
        )

    def iter_scans(
        self,
        *,
        start_s: float | None = None,
        end_s: float | None = None,
        stride: int = 1,
    ) -> Iterator[RadarScan]:
        for i in range(0, len(self._entries), max(1, int(stride))):
            ts_s = self._entries[i][0]
            if start_s is not None and ts_s < start_s:
                continue
            if end_s is not None and ts_s > end_s:
                break
            yield self[i]

    def find_nearest_index(self, target_s: float, max_diff_s: float = 0.25) -> int | None:
        if not self._entries:
            return None
        ts = self.timestamps
        pos = int(np.searchsorted(ts, target_s))
        best_i: int | None = None
        best_d = float("inf")
        for cand in (pos - 1, pos):
            if 0 <= cand < len(ts):
                d = abs(float(ts[cand]) - target_s)
                if d < best_d:
                    best_d = d
                    best_i = cand
        if best_i is not None and best_d <= max_diff_s:
            return best_i
        return None
