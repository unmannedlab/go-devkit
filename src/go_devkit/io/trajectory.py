"""SE(3) trajectory representation, WGS-84/ENU conversions, RTK-GPS GT, and TUM/KITTI I/O."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

if TYPE_CHECKING:
    from go_devkit.calibration import Calibration

_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)


def lla_to_ecef(lat_deg: np.ndarray, lon_deg: np.ndarray, alt_m: np.ndarray) -> np.ndarray:
    """Convert WGS-84 (lat, lon, alt) arrays to ECEF (N, 3) in meters."""
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    alt = np.asarray(alt_m, dtype=np.float64)
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    sin_lon, cos_lon = np.sin(lon), np.cos(lon)

    n = _WGS84_A / np.sqrt(1.0 - _WGS84_E2 * sin_lat**2)
    x = (n + alt) * cos_lat * cos_lon
    y = (n + alt) * cos_lat * sin_lon
    z = (n * (1.0 - _WGS84_E2) + alt) * sin_lat
    return np.column_stack((x, y, z))


def lla_to_enu(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    alt_m: np.ndarray,
    ref_lla: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Convert WGS-84 (lat, lon, alt) arrays to local ENU (N, 3) in meters."""
    lat_arr = np.asarray(lat_deg, dtype=np.float64)
    lon_arr = np.asarray(lon_deg, dtype=np.float64)
    alt_arr = np.asarray(alt_m, dtype=np.float64)
    if ref_lla is None:
        ref_lla = (float(lat_arr[0]), float(lon_arr[0]), float(alt_arr[0]))
    ref_ecef = lla_to_ecef(
        np.array([ref_lla[0]]), np.array([ref_lla[1]]), np.array([ref_lla[2]])
    )[0]
    ecef = lla_to_ecef(lat_arr, lon_arr, alt_arr)
    d = ecef - ref_ecef

    lat0 = math.radians(ref_lla[0])
    lon0 = math.radians(ref_lla[1])
    sin_lat, cos_lat = math.sin(lat0), math.cos(lat0)
    sin_lon, cos_lon = math.sin(lon0), math.cos(lon0)

    rot = np.array(
        [
            [-sin_lon, cos_lon, 0.0],
            [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
            [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
        ],
        dtype=np.float64,
    )
    return d @ rot.T, ref_lla


@dataclass
class Trajectory:
    """Time-stamped SE(3) trajectory T_world_sensor(t)."""

    timestamps: np.ndarray  # (M,) float64 seconds, strictly increasing
    poses: np.ndarray       # (M, 4, 4) float64
    ref_lla: tuple[float, float, float] | None = None
    strict: bool = False

    def __post_init__(self) -> None:
        t = np.asarray(self.timestamps, dtype=np.float64).ravel()
        p = np.asarray(self.poses, dtype=np.float64)
        if t.size == 0:
            raise ValueError("Trajectory requires at least one pose.")
        if p.shape != (t.size, 4, 4):
            raise ValueError(f"Expected poses shape ({t.size}, 4, 4), got {p.shape}.")
        if not np.all(np.isfinite(t)) or not np.all(np.isfinite(p)):
            raise ValueError("Trajectory timestamps and poses must be finite.")
        if self.strict and t.size >= 2:
            diffs = np.diff(t)
            if np.any(diffs <= 0.0):
                raise ValueError(
                    "Trajectory timestamps must be strictly increasing with no duplicates in strict mode."
                )
        order = np.argsort(t)
        t, p = t[order], p[order]
        _, unique_idx = np.unique(t, return_index=True)
        self.timestamps = t[unique_idx]
        self.poses = p[unique_idx]
        self._t0 = float(self.timestamps[0])
        self._rel_t = self.timestamps - self._t0
        self._rotations = Rotation.from_matrix(self.poses[:, :3, :3])
        self._slerp = Slerp(self._rel_t, self._rotations) if self.timestamps.size >= 2 else None
        self._translations = self.poses[:, :3, 3]

    def __len__(self) -> int:
        return int(self.timestamps.size)

    @property
    def t_min(self) -> float:
        return float(self.timestamps[0])

    @property
    def t_max(self) -> float:
        return float(self.timestamps[-1])

    @property
    def positions(self) -> np.ndarray:
        return self._translations

    def total_length_m(self) -> float:
        if len(self) < 2:
            return 0.0
        return float(np.sum(np.linalg.norm(np.diff(self._translations, axis=0), axis=1)))

    def interpolate(
        self,
        query_times: np.ndarray,
        dt: float = 0.0,
        *,
        strict_bounds: bool = False,
        max_extrapolation_s: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate (R (K,3,3), t (K,3)) at (query_times + dt).

        When `strict_bounds=True`, raises `ValueError` if any query falls more than
        `max_extrapolation_s` outside `[t_min, t_max]`.
        """
        qt = np.asarray(query_times, dtype=np.float64).ravel()
        shifted = qt + float(dt)
        if strict_bounds:
            tol = max(0.0, float(max_extrapolation_s))
            if np.any(shifted < self.t_min - tol) or np.any(shifted > self.t_max + tol):
                raise ValueError(
                    f"Query timestamps [{float(shifted.min()):.3f}, {float(shifted.max()):.3f}] "
                    f"exceed trajectory support [{self.t_min:.3f}, {self.t_max:.3f}] (tol={tol:.3f}s)."
                )
        if self._slerp is None:
            rots = np.repeat(self.poses[:1, :3, :3], qt.size, axis=0)
            trans = np.repeat(self._translations[:1], qt.size, axis=0)
            return rots, trans
        rel_qt = np.clip(shifted - self._t0, 0.0, float(self._rel_t[-1]))
        rots = self._slerp(rel_qt).as_matrix()
        trans = np.column_stack(
            [np.interp(rel_qt, self._rel_t, self._translations[:, i]) for i in range(3)]
        )
        return rots, trans

    def yaw_rate(self) -> np.ndarray:
        """Compute body-frame angular velocity omega_z (rad/s)."""
        if len(self) < 2:
            return np.zeros(len(self), dtype=np.float64)
        dt = np.diff(self.timestamps)
        dR = np.einsum("nji,njk->nik", self.poses[:-1, :3, :3], self.poses[1:, :3, :3])
        rotvec = Rotation.from_matrix(dR).as_rotvec()
        omega_z = rotvec[:, 2] / np.maximum(dt, 1e-6)
        return np.append(omega_z, omega_z[-1])

    def to_tum(self, path: str | Path) -> Path:
        """Write trajectory in TUM format: `timestamp tx ty tz qx qy qz qw`."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        quats = self._rotations.as_quat()  # xyzw
        with out.open("w", encoding="utf-8") as fh:
            if self.ref_lla is not None:
                fh.write(
                    f"# ref_lla: {self.ref_lla[0]:.9f} {self.ref_lla[1]:.9f} {self.ref_lla[2]:.4f}\n"
                )
            for t, xyz, q in zip(self.timestamps, self._translations, quats):
                fh.write(
                    f"{t:.9f} {xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f} "
                    f"{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}\n"
                )
        return out

    @classmethod
    def from_tum(cls, path: str | Path, *, strict: bool = False) -> "Trajectory":
        p = Path(path)
        ref_lla: tuple[float, float, float] | None = None
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                if s.startswith("# ref_lla:"):
                    parts = s.removeprefix("# ref_lla:").strip().split()
                    if len(parts) == 3:
                        ref_lla = (float(parts[0]), float(parts[1]), float(parts[2]))
                elif not s.startswith("#"):
                    break
        rows = np.loadtxt(p, dtype=np.float64, comments="#")
        if rows.size == 0:
            raise ValueError(f"Empty TUM trajectory file: {p}")
        if rows.ndim == 1:
            rows = rows[None, :]
        if rows.shape[1] < 8:
            raise ValueError(f"Expected 8 columns in TUM file {p}, got {rows.shape[1]}")
        ts = rows[:, 0]
        poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], rows.shape[0], axis=0)
        poses[:, :3, 3] = rows[:, 1:4]
        poses[:, :3, :3] = Rotation.from_quat(rows[:, 4:8]).as_matrix()
        return cls(timestamps=ts, poses=poses, ref_lla=ref_lla, strict=strict)

    def to_kitti(self, path: str | Path) -> Path:
        """Write 12-value flattened 3x4 pose matrices (KITTI odometry format)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        mats = self.poses[:, :3, :].reshape(-1, 12)
        np.savetxt(out, mats, fmt="%.8f")
        return out

    @classmethod
    def from_kitti(cls, path: str | Path, timestamps: np.ndarray | None = None) -> "Trajectory":
        mats = np.loadtxt(Path(path), dtype=np.float64)
        if mats.size == 0:
            raise ValueError(f"Empty KITTI pose file: {path}")
        if mats.ndim == 1:
            mats = mats[None, :]
        if mats.shape[1] != 12:
            raise ValueError(f"Expected 12 columns in KITTI file {path}, got {mats.shape[1]}")
        n = mats.shape[0]
        poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n, axis=0)
        poses[:, :3, :] = mats.reshape(n, 3, 4)
        ts = (
            np.arange(n, dtype=np.float64)
            if timestamps is None
            else np.asarray(timestamps, dtype=np.float64)
        )
        return cls(timestamps=ts, poses=poses)

    def to_npz(self, path: str | Path, **metadata: object) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "timestamps": self.timestamps,
            "poses": self.poses,
            **metadata,
        }
        if self.ref_lla is not None:
            payload["ref_lla"] = np.asarray(self.ref_lla, dtype=np.float64)
        np.savez_compressed(out, **payload)  # type: ignore[arg-type]
        return out

    @classmethod
    def from_npz(cls, path: str | Path) -> "Trajectory":
        with np.load(Path(path), allow_pickle=False) as data:
            ts = np.asarray(data["timestamps"], dtype=np.float64)
            poses = np.asarray(data["poses"], dtype=np.float64)
            ref_lla: tuple[float, float, float] | None = None
            if "ref_lla" in data.files:
                ref_arr = np.asarray(data["ref_lla"], dtype=np.float64).ravel()
                if ref_arr.size == 3 and np.all(np.isfinite(ref_arr)):
                    ref_lla = (float(ref_arr[0]), float(ref_arr[1]), float(ref_arr[2]))
        return cls(timestamps=ts, poses=poses, ref_lla=ref_lla)


def build_rtk_gt_trajectory(
    gps_timestamps: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    alt_m: np.ndarray,
    calib: "Calibration",
    *,
    ref_lla: tuple[float, float, float] | None = None,
    orientations_R: np.ndarray | None = None,
    lever_arm_xyz_m: np.ndarray | None = None,
    time_offset_s: float | None = None,
) -> tuple[Trajectory, tuple[float, float, float]]:
    """Construct LiDAR-clock ENU ground-truth trajectory from RTK GPS fixes.

    Applies calibrated time offset (`t_lidar = t_gps + dt`) and lever-arm compensation
    (`p_lidar = p_gps - R_enu_lidar @ lever_arm_in_lidar`). When `orientations_R` is not
    provided, yaw is estimated smoothly from horizontal ENU velocity along the path.
    """
    enu_gps, ref = lla_to_enu(lat_deg, lon_deg, alt_m, ref_lla=ref_lla)
    dt = float(calib.rtk_gps.time_offset_s if time_offset_s is None else time_offset_s)
    t_lidar = np.asarray(gps_timestamps, dtype=np.float64) + dt
    n = t_lidar.size

    if orientations_R is None:
        if n >= 2:
            dxy = np.gradient(enu_gps[:, :2], axis=0)
            speeds = np.hypot(dxy[:, 0], dxy[:, 1])
            yaws = np.zeros(n, dtype=np.float64)
            # Backfill initial yaw from first moving fix so stationary start isn't 0 rad
            moving = np.flatnonzero(speeds > 0.05)
            last_yaw = (
                math.atan2(float(dxy[moving[0], 1]), float(dxy[moving[0], 0]))
                if moving.size > 0
                else 0.0
            )
            for i in range(n):
                if speeds[i] > 0.05:
                    last_yaw = math.atan2(float(dxy[i, 1]), float(dxy[i, 0]))
                yaws[i] = last_yaw
        else:
            yaws = np.zeros(n, dtype=np.float64)
        # SciPy >= 1.18 requires shape (N, 1) for single-axis Euler arrays
        rots = Rotation.from_euler("z", yaws[:, None]).as_matrix()
    else:
        rots = np.asarray(orientations_R, dtype=np.float64)

    lever = (
        calib.rtk_gps.lever_arm_in_lidar_xyz_m
        if lever_arm_xyz_m is None
        else np.asarray(lever_arm_xyz_m, dtype=np.float64)
    )
    p_lidar = enu_gps - np.einsum("nij,j->ni", rots, lever)

    poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n, axis=0)
    poses[:, :3, :3] = rots
    poses[:, :3, 3] = p_lidar
    return Trajectory(timestamps=t_lidar, poses=poses, ref_lla=ref), ref
