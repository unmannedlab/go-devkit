"""Navtech CTS350-X Oxford-format polar PNG radar reader with automatic timestamp sync."""

from __future__ import annotations

import csv
import io
import json
import re
import tarfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from go_devkit.calibration import Calibration
from go_devkit.geometry import polar_to_cartesian_bev
from go_devkit.registry import SequenceMeta, get_sequence


@dataclass(frozen=True)
class RadarRowClock:
    """Host-clock time of every radar row of a recording, see :func:`radar_row_clock`."""

    times_s: np.ndarray
    counter: np.ndarray  # azimuth count since the first row, without the 16-bit wrap
    received_fraction: float
    duplicate_rows: int


def radar_row_clock(
    sweep_counter: np.ndarray,
    receive_s: np.ndarray,
    *,
    tick_s: float = 0.25 / 400,
    chunk_s: float = 6.0,
    delivery_delay_s: float = 0.008,
    max_drift: float | None = 1e-3,
) -> RadarRowClock:
    """Recover when each ``/Navtech/FFTData`` row was measured, even if rows were lost or repeated.

    The message header is not a clock. The driver adds 625 us per *received* row, so the header
    falls behind when rows are lost and runs ahead when they are repeated. Receive times are in
    the right place but jitter by hundreds of milliseconds when the network stalls. The azimuth
    counter in the message (``sweepCounter``, 16 bits) advances on every row the radar emits. Row
    time is that count times 625 us plus the slowly varying lower envelope of the receive delay,
    minus ``delivery_delay_s``.

    max_drift: how fast that envelope may change, in seconds per second. The envelope is the
    delay of a quiet network. On recordings that lost no rows it moves by up to 0.2 ms per second
    against the header clock. A stall that outlasts three chunks lifts it by 10 ms per second and
    more: on recordings that lost data everywhere such stalls last 10 to 40 s and would put the
    rows up to 0.4 s late (2024 ``morning_run_2``, 2025 ``01-23-16-57-14`` and ``01-23-17-19-16``
    over minutes). With the limit no part of the envelope lies above what a quieter moment
    elsewhere allows, which leaves at most 1 ms of error per second to the nearest quiet moment.
    ``None`` switches the limit off.

    delivery_delay_s: how long a row takes to reach the host when the network is quiet. On
    recordings whose headers are a clock the smallest receive-minus-header difference is 8 ms.
    With this default the returned times share the clock of those headers, of the shipped row
    tables and of ``raw_fftdata_header_offset_s``. Pass 0 for the receive envelope itself.

    Rows must be in receive order. Gaps in reception must stay below 20 s, half a counter wrap.
    """
    raw = np.asarray(sweep_counter).astype(np.int64)
    recv = np.asarray(receive_s, dtype=np.float64)
    if raw.ndim != 1 or raw.shape != recv.shape or raw.size < 2:
        raise ValueError("Need matching 1-D counter and receive times for at least two rows")
    if np.any(np.diff(recv) < 0):
        raise ValueError("Rows must be sorted by receive time")
    step = np.diff(raw) % 65536
    step = np.where(step > 32768, step - 65536, step)  # small steps back are repeated rows
    count = np.r_[0, np.cumsum(step)]
    rel = recv - recv[0]
    delay = rel - count * tick_s
    n = max(1, int(rel[-1] / chunk_s))
    chunk = np.minimum((rel / max(rel[-1], 1e-9) * n).astype(int), n - 1)
    knots = []
    for k in range(n):
        idx = np.flatnonzero(chunk == k)
        if idx.size:
            best = idx[np.argmin(delay[idx])]
            knots.append((count[best], delay[best]))
    at, low = np.array(knots, dtype=np.float64).T
    # One quiet moment per chunk is enough, but a chunk without any needs its neighbours.
    low = np.array([np.median(low[max(0, k - 1) : k + 2]) for k in range(low.size)])
    if max_drift is not None and low.size > 1:
        # A stall longer than three chunks lifts all of them: bound each knot by every other.
        at_s = at * tick_s
        low = np.min(low[None, :] + max_drift * np.abs(at_s[:, None] - at_s[None, :]), axis=1)
    order = np.argsort(at, kind="stable")
    times = recv[0] + count * tick_s + np.interp(count, at[order], low[order]) - delivery_delay_s
    distinct = np.unique(count).size
    return RadarRowClock(
        times_s=times,
        counter=count,
        received_fraction=float(distinct / (count.max() - count.min() + 1)),
        duplicate_rows=int(count.size - distinct),
    )


class RadarRowTable:
    """Measured row times for the PNGs of one recording, keyed by either filename stamp."""

    def __init__(
        self,
        original_us: np.ndarray,
        synced_us: np.ndarray,
        first_row_s: np.ndarray,
        rows: np.ndarray,
        ticks: np.ndarray,
        tick_s: float,
    ) -> None:
        if not original_us.size == synced_us.size == first_row_s.size == rows.size:
            raise ValueError("Radar row table columns differ in length")
        if int(rows.sum()) != ticks.size:
            raise ValueError("Radar row table is truncated")
        self.first_row_s = first_row_s
        self.rows = rows.astype(np.int64)
        self.ticks = ticks
        self.tick_s = float(tick_s)
        self._start = np.r_[0, np.cumsum(self.rows)]
        # Original stamps win if a stamp appears in both columns.
        self._index = {int(v): i for i, v in enumerate(synced_us)}
        self._index.update({int(v): i for i, v in enumerate(original_us)})

    @classmethod
    def from_npz(cls, path: str | Path) -> RadarRowTable:
        with np.load(Path(path), allow_pickle=False) as z:
            return cls(**{k: z[k] for k in ("original_us", "synced_us", "first_row_s", "rows", "ticks")},
                       tick_s=float(z["tick_s"]))

    def _find(self, stamp_s: float | None) -> int | None:
        return None if stamp_s is None else self._index.get(round(stamp_s * 1e6))

    def duration_s(self, stamp_s: float | None) -> float | None:
        """Time from the first to the last received row. Over 0.25 s if packets were lost."""
        i = self._find(stamp_s)
        if i is None:
            return None
        return float(self.ticks[self._start[i] : self._start[i + 1]].sum(dtype=np.int64) * self.tick_s)

    def end_time_s(self, stamp_s: float | None) -> float | None:
        i = self._find(stamp_s)
        span = self.duration_s(stamp_s)
        return None if i is None or span is None else float(self.first_row_s[i]) + span

    def row_times(self, stamp_s: float | None, n_rows: int) -> tuple[np.ndarray, int] | None:
        """Row times of one PNG, and how many of its rows belong to that sweep.

        The PNG converter did not clear its image buffer between sweeps. After a sweep with lost
        packets, the rows below the received ones still show earlier sweeps and are flagged valid.
        """
        i = self._find(stamp_s)
        if i is None:
            return None
        n = int(self.rows[i])
        if n > n_rows:
            raise ValueError(f"PNG stamped {stamp_s} has {n_rows} rows, expected at least {n}")
        ticks = np.cumsum(self.ticks[self._start[i] : self._start[i + 1]].astype(np.int64))
        times = self.first_row_s[i] + ticks * self.tick_s
        return np.r_[times, np.full(n_rows - n, times[-1])], n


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
    row_times_s: np.ndarray | None = None  # measured time of each row, before the LiDAR offset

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
        if self.row_times_s is not None:
            offset = 0.0 if self.in_lidar_clock else calib.radar_specs.raw_fftdata_header_offset_s
            return np.asarray(self.row_times_s, dtype=np.float64) + offset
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

    def midpoint_lidar_s(self, calib: Calibration) -> float:
        """Middle of the rows that hold data, on the LiDAR clock."""
        times = self.row_timestamps_lidar(calib)
        if np.any(self.valid_azimuths):
            times = times[self.valid_azimuths]
        return float(0.5 * (times.min() + times.max()))

    def to_cartesian(
        self, *, resolution_m: float = 0.25, size_px: int = 400, range_offset_m: float = 0.0
    ) -> np.ndarray:
        """Render a (size_px, size_px) float32 Cartesian BEV image in the radar frame.

        range_offset_m: added to the bin centres, ``calib.radar_specs.range_offset_m`` of a
        refined calibration (about -0.4 m). The speed-dependent range term is not applied here,
        see :func:`go_devkit.geometry.deskew_radar_to_lidar`.
        """
        return polar_to_cartesian_bev(
            self.polar,
            self.azimuths_rad,
            self.range_res_m,
            resolution_m=resolution_m,
            size_px=size_px,
            valid_azimuths=self.valid_azimuths,
            range_offset_m=range_offset_m,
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


def decode_oxford_row_times(raw: bytes) -> np.ndarray:
    """Per-row stamps in seconds from columns 0-7. Only exports marked ``measured`` hold real ones."""
    img = np.asarray(Image.open(io.BytesIO(raw)).convert("L"), dtype=np.uint8)
    return np.ascontiguousarray(img[:, :8]).view("<u8").ravel().astype(np.float64) * 1e-6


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
        self._row_table: RadarRowTable | None = None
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
                and not self._measured_rows
                and self.meta is not None
                and self.meta.radar_sync_csv_path is not None
            ):
                self._sync_table = RadarSyncTable.from_csv(self.meta.radar_sync_csv_path)
            rows_path = self.meta.radar_rows_path if self.meta is not None else None
            if apply_sync and not self._measured_rows and not self._in_lidar_clock and rows_path:
                self._row_table = RadarRowTable.from_npz(rows_path)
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
        self._measured_rows = False
        self._durations: dict[str, float] = {}  # file stem -> first to last row, measured exports
        for record in records:
            if not isinstance(record, dict):
                raise TypeError("Expected a JSON object for radar metadata")
            self._measured_rows |= record.get("row_times") == "measured"
            spans = record.get("sweep_duration_us", {})
            if not isinstance(spans, dict):
                raise TypeError("Expected a JSON object for sweep_duration_us")
            self._durations.update({str(k): float(v) * 1e-6 for k, v in spans.items()})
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
        if self._measured_rows and not self._in_lidar_clock:
            mode = "already_synced"  # exported with measured row times, no table can improve it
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

        if self._row_table is not None:
            # The sync CSV stamps came from receive times, which are late by up to a second.
            timed = []
            for _, ref, name, _ in indexed:
                end_s = self._row_table.end_time_s(parse_timestamp_from_filename(name))
                if end_s is not None:
                    timed.append((end_s, ref, name, True))
            if len(timed) < len(indexed):
                warnings.warn(
                    f"Skipped {len(indexed) - len(timed)} of {len(indexed)} radar images whose rows "
                    "could not be timed (sweeps with lost or repeated packets: fragments of a few "
                    "rows, and sweeps whose end stamp matches no rotation).",
                    stacklevel=3,
                )
            indexed = timed
        indexed.sort(key=lambda x: x[0])
        self._entries = indexed

    def midpoints_lidar(self) -> np.ndarray:
        """Middle of every sweep on the LiDAR clock, without decoding any image."""
        specs = self.calib.radar_specs
        offset = 0.0 if self._in_lidar_clock else specs.raw_fftdata_header_offset_s
        half = np.full(len(self._entries), 0.5 * specs.sweep_duration_s)
        for i, entry in enumerate(self._entries):
            span = None
            if self._row_table is not None:
                span = self._row_table.duration_s(parse_timestamp_from_filename(entry[2]))
            elif self._measured_rows:
                span = self._durations.get(Path(entry[2]).stem)
            if span is not None:
                half[i] = 0.5 * span
        return self.timestamps + offset - half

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
        row_times = None
        if self._measured_rows:
            row_times = decode_oxford_row_times(raw)
        elif self._row_table is not None:
            measured = self._row_table.row_times(parse_timestamp_from_filename(name), polar.shape[0])
            if measured is not None:
                row_times, fresh = measured
                polar[fresh:] = 0.0
                valid_mask[fresh:] = False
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
            row_times_s=row_times,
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
