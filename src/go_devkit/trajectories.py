"""Reader adapted from the GO v4.0.0 archive for use with devkit dataset roots.

Use FusedTrajectory for exploratory work only. The odometry evaluator and
go_devkit.Trajectory use a separate representation and scoring policy.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

from go_devkit.config import DataPaths
from go_devkit.download import (
    CONTINUOUS_FOLDER,
    CONTINUOUS_VERSION,
    TRAJECTORY_FOLDER,
    TRAJECTORY_VERSION,
)
from go_devkit.registry import normalize_sequence_name

_MANIFEST_SHA256 = "f94395e43aad7c17850c79ceec08b94a2acda07719cfdf9c844d4d62a9d784ac"


def _recording(name: str) -> str:
    # January bags were republished with new TF. The April route lost a prefix.
    name = normalize_sequence_name(name).removesuffix("_newcal")
    if name.startswith("route1_morning_"):
        return "tamu_" + name
    return name


def validate(v):
    if len(v) != 7 or not all(math.isfinite(x) for x in v) or abs(math.hypot(*v[3:]) - 1) > 2e-6:
        raise ValueError("Invalid pose")
    return v


@dataclass(frozen=True)
class Pose:
    recording: str
    interval: int
    epoch_us: int
    xyz_m: tuple
    xyzw: tuple
    status: str
    datum: str
    reasons: tuple
    alerts: tuple
    prior_flags: int
    prior_warnings: tuple
    source_rows: tuple
    rate: str
    scoring: bool = False


class FusedTrajectory:
    """Read verified LiDAR-to-ENU poses by bag name, recording ID or short label.

    Pass the same root as the trajectories download task. Diagnostic estimates
    require explicit opt-in. Always iterate segments separately.
    """

    def _checked(self, path: Path) -> io.StringIO:
        name = path.relative_to(self._root).as_posix()
        data = path.read_bytes()
        if self._manifest.get(name) != hashlib.sha256(data).hexdigest():
            raise ValueError(f"Check failed for {name}")
        return io.StringIO(data.decode("utf-8"), newline="")

    def _load(self, path: Path) -> list[dict[str, str]]:
        with self._checked(path) as stream:
            return list(csv.DictReader(stream))

    def __init__(
        self, name: str, *, root: str | Path | None = None, include_diagnostic: bool = False
    ):
        if type(include_diagnostic) is not bool:
            raise TypeError("Use a boolean for include_diagnostic")
        base = DataPaths.resolve(root).root
        self._root = base / "trajectories" / TRAJECTORY_VERSION / "unpacked" / TRAJECTORY_FOLDER
        if not self._root.is_dir() and (base / TRAJECTORY_FOLDER).is_dir():
            self._root = base / TRAJECTORY_FOLDER  # manual unzip
        manifest = self._root / "SHA256SUMS"
        if not manifest.is_file():
            raise FileNotFoundError(
                f"Missing {manifest}. Run go-devkit download --task trajectories with the same root."
            )
        data = manifest.read_bytes()
        if hashlib.sha256(data).hexdigest() != _MANIFEST_SHA256:
            raise ValueError("Invalid GO trajectory manifest")
        self._manifest = dict(line.split("  ", 1)[::-1] for line in data.decode().splitlines())
        recording = _recording(name)
        rec = [
            r
            for r in self._load(self._root / "recordings.csv")
            if r["lab"] == name or r["recording"] == recording
        ]
        if len(rec) != 1:
            raise KeyError(name)
        d = rec[0]
        self.recording = d["recording"]
        self.folder = self._root / d["year"] / self.recording
        self._data = self._load(self.folder / "poses.csv")
        self._intervals = self._load(self.folder / "intervals.csv")
        self._epochs = [int(r["epoch_us"]) for r in self._data]
        self._selected = {}
        self._blocks = []
        self._groups = {}
        last = None
        for i, r in enumerate(self._data):
            t = self._epochs[i]
            if (i and t <= self._epochs[i - 1]) or int(r["index"]) != i or r["scoring"] != "0":
                raise ValueError("Clock or permission mismatch")
            if r["status"] == "excluded" or (
                r["status"] == "diagnostic" and not include_diagnostic
            ):
                last = None
                continue
            if r["status"] not in ("preview", "diagnostic"):
                raise ValueError("Unknown status")
            p = self._pose(i, i, t, [r[k] for k in ("x", "y", "z", "qx", "qy", "qz", "qw")], "scan")
            group = (p.interval, None if include_diagnostic else r["prior_segment"])
            if group != last:
                self._blocks.append([])
            elif t - self._epochs[i - 1] > 150000:
                raise ValueError("Unmarked gap")
            self._blocks[-1].append(p)
            last = group
            self._groups[t] = len(self._blocks)
            self._selected[t] = p
        self.segments = tuple(tuple(a) for a in self._blocks)
        expected = int(d["estimates" if include_diagnostic else "preview"])
        if len(self._selected) != expected:
            raise ValueError("Wrong count")

    def _pose(self, i, j, t, v, rate):
        a, b = self._data[i], self._data[j]
        if (
            a["interval"] != b["interval"]
            or a["datum"] != b["datum"]
            or "excluded" in (a["status"], b["status"])
        ):
            raise ValueError("Outside support")

        def both(key, sep="|"):
            return tuple(sorted(set(filter(None, (a[key] + sep + b[key]).split(sep)))))

        state = "diagnostic" if "diagnostic" in (a["status"], b["status"]) else "preview"
        xyzq = validate(tuple(map(float, v)))
        return Pose(
            self.recording,
            int(a["interval"]),
            t,
            xyzq[:3],
            xyzq[3:],
            state,
            a["datum"],
            both("reason"),
            both("alerts"),
            int(a["v3_flag"]) | int(b["v3_flag"]),
            both("v3_warning", "+"),
            (i, j),
            rate,
        )

    def at_us(self, t):
        if type(t) is not int:
            raise TypeError("Use exact integer microseconds")
        if t not in self._selected:
            raise KeyError("Absent, damaged or outside selected scope")
        return self._selected[t]

    def slice_us(self, a, b):
        x, y = self.at_us(a), self.at_us(b)
        if b < a or self._groups[a] != self._groups[b]:
            raise ValueError("Reversed or discontinuous slice")
        return tuple(
            self._selected[t] for t in self._epochs[x.source_rows[0] : y.source_rows[0] + 1]
        )

    def dense(self, segment):
        """Original model grid in one zero-based selected segment, no interpolation."""
        if type(segment) is not int or not 0 <= segment < len(self.segments):
            raise IndexError(segment)
        part = self.segments[segment]
        lo, hi = part[0].epoch_us, part[-1].epoch_us
        (entry,) = [r for r in self._intervals if int(r["interval"]) == part[0].interval]
        if not entry["dense_file"]:
            return
        prev = None
        with self._checked(self.folder / entry["dense_file"]) as f:
            for line in f:
                if line.startswith("#"):
                    continue
                ts, *v = line.split()
                sec, frac = ts.split(".")
                if len(frac) != 6:
                    raise ValueError("Invalid time")
                t = int(sec) * 1000000 + int(frac)
                if t < lo:
                    continue
                if t > hi:
                    break
                if prev is not None and abs(t - prev - 10000) > 1:
                    raise ValueError("Broken dense grid")
                prev = t
                j = bisect_left(self._epochs, t)
                i = j if self._epochs[j] == t else j - 1
                if any(self._groups.get(self._epochs[k]) != segment + 1 for k in (i, j)):
                    raise ValueError("Invalid bracket")
                yield self._pose(i, j, t, v, "model_100hz")


_CONTINUOUS_MANIFEST = "bb2505cca29cbe18f588f78459c7719802da3f44730f92f0b15e693b8219135e"


@dataclass(frozen=True)
class ContinuousPose:
    """An experimental pose in the campaign frame, including inferred samples."""

    recording: str
    epoch_us: int
    xyz_m: tuple[float, float, float]
    xyzw: tuple[float, float, float, float]
    source: str
    quality: str
    notes: tuple[str, ...]
    v4_index: int | None
    v4_interval: int | None
    v4_reason: str
    v4_alerts: str
    v3_flag: str
    v3_warning: str
    v3_zone: str
    gap_id: int | None
    radar_distance_s: float | None
    scoring: bool = False


def continuous_poses(name: str, *, root: str | Path | None = None) -> tuple[ContinuousPose, ...]:
    """Return one v4.2 recording with all diagnostic and reconstructed poses.

    Requires the optional continuous download. Use FusedTrajectory to work
    with the original scan intervals. Neither representation permits scoring.
    """
    base = DataPaths.resolve(root).root
    folder = base / "trajectories" / CONTINUOUS_VERSION / "unpacked" / CONTINUOUS_FOLDER
    if not folder.is_dir():
        folder = base / CONTINUOUS_FOLDER
    manifest = folder / "SHA256SUMS"
    if not manifest.is_file():
        raise FileNotFoundError("Run go-devkit download --task continuous with the same root.")
    contents = manifest.read_bytes()
    if hashlib.sha256(contents).hexdigest() != _CONTINUOUS_MANIFEST:
        raise ValueError("Continuous trajectory manifest mismatch")
    hashes = dict(s.split("  ", 1)[::-1] for s in contents.decode().splitlines())

    def read_csv(path: str):
        data = (folder / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes.get(path):
            raise ValueError(f"Check failed for {path}")
        return csv.DictReader(io.StringIO(data.decode()))

    key = _recording(name)
    found = [r for r in read_csv("recordings.csv") if r["lab"] == name or r["recording"] == key]
    if len(found) != 1:
        raise KeyError(name)
    rec = found[0]
    result: list[ContinuousPose] = []
    for r in read_csv(rec["folder"] + "/poses.csv"):
        epoch = int(r["epoch_us"])
        if result and not 0 < epoch - result[-1].epoch_us <= 150_000:
            raise ValueError("Bad continuous timestamp")
        if r["scoring"] != "0" or not r["source"] or not r["quality"]:
            raise ValueError("Invalid continuous flags")
        v = validate(tuple(float(r[k]) for k in ("x", "y", "z", "qx", "qy", "qz", "qw")))
        result.append(
            ContinuousPose(
                recording=rec["recording"],
                epoch_us=epoch,
                xyz_m=v[:3],
                xyzw=v[3:],
                source=r["source"],
                quality=r["quality"],
                notes=tuple(filter(None, r["notes"].split("|"))),
                v4_index=int(r["v4_index"]) if r["v4_index"] else None,
                v4_interval=int(r["v4_interval"]) if r["v4_interval"] else None,
                v4_reason=r["v4_reason"],
                v4_alerts=r["v4_alerts"],
                v3_flag=r["v3_flag"],
                v3_warning=r["v3_warning"],
                v3_zone=r["v3_zone"],
                gap_id=int(r["gap_id"]) if r["gap_id"] else None,
                radar_distance_s=float(r["radar_distance_s"]) if r["radar_distance_s"] else None,
            )
        )
    if len(result) != int(rec["poses"]):
        raise ValueError("Unexpected continuous pose count")
    return tuple(result)
