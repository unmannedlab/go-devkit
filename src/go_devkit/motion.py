"""Motion compensation for sensors that do not measure at one instant.

A LiDAR scan takes 0.1 s, a radar sweep 0.25 s and the thermal imager reads out row by row.
Every function here works from a :class:`~go_devkit.io.trajectory.Trajectory` of the LiDAR on the
LiDAR header clock and from the capture time of each point, azimuth or image row.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from go_devkit.geometry import transform_points
from go_devkit.io.trajectory import Trajectory

if TYPE_CHECKING:
    from go_devkit.io.bag import CameraIntrinsics


def densify_with_gyro(
    trajectory: Trajectory,
    gyro_times_s: np.ndarray,
    gyro_rad_s: np.ndarray,
    *,
    R_lidar_imu: np.ndarray | None = None,
    gyro_delay_s: float = 0.0,
    max_gap_s: float = 0.5,
) -> Trajectory:
    """Add gyro-rate poses between the poses of a slower trajectory.

    Scan-matching poses arrive at 10 Hz, so interpolating them loses pitch and roll motion faster
    than a few hertz, which is what blurs row-by-row sensors on rough ground. Between two poses
    the orientation follows the integrated gyro. The mismatch at the far end (bias, noise) is
    spread linearly over the interval, so the original poses are reproduced exactly.

    gyro_rad_s: rates in the frame of the trajectory's body (the LiDAR), unless ``R_lidar_imu`` is
    given. The MicroStrain is mounted upside down (about 180 degrees about y), so its raw rates
    have the wrong sign in roll and yaw: without ``R_lidar_imu`` they make the result worse than
    no gyro at all.
    R_lidar_imu: rotation that takes gyro rates into the trajectory's body frame,
    ``calib.get_transform(calib.reference_frame, "lester/imu_link")[:3, :3]``.
    gyro_delay_s: how late the gyro reports a motion, positive when its stamps are late. It is
    subtracted from ``gyro_times_s``. About 0.005 s for the MicroStrain against the LiDAR clock
    (``-calib.imu_time_offset_s`` of a refined calibration).
    Intervals longer than ``max_gap_s``, or with fewer than two gyro samples, are left alone.
    """
    t = np.asarray(gyro_times_s, dtype=np.float64).ravel() - float(gyro_delay_s)
    w = np.asarray(gyro_rad_s, dtype=np.float64)
    if w.shape != (t.size, 3):
        raise ValueError(f"Expected gyro shape ({t.size}, 3), got {w.shape}")
    if t.size < 2 or len(trajectory) < 4:
        raise ValueError("Need at least two gyro samples and four poses")
    order = np.argsort(t, kind="stable")
    t, w = t[order], w[order]
    keep = np.r_[True, np.diff(t) > 0]
    t, w = t[keep], w[keep]
    if R_lidar_imu is not None:
        w = w @ np.asarray(R_lidar_imu, dtype=np.float64).T

    knots = trajectory.timestamps
    inner = t[(t > knots[0]) & (t < knots[-1])]
    # No knots in long gaps: a drifting gyro there is no better than interpolation.
    seg = np.clip(np.searchsorted(knots, inner, side="right") - 1, 0, knots.size - 2)
    count = np.bincount(seg, minlength=knots.size - 1)
    usable = (np.diff(knots) <= max_gap_s) & (count >= 2)
    inner = inner[usable[seg]]
    times = np.union1d(knots, inner)
    seg = np.clip(np.searchsorted(knots, times, side="right") - 1, 0, knots.size - 2)

    # Chain exact small rotations at midpoint rates, restarting from identity at every knot.
    rate = np.column_stack([np.interp(times, t, w[:, i]) for i in range(3)])
    step = Rotation.from_rotvec(0.5 * (rate[1:] + rate[:-1]) * np.diff(times)[:, None]).as_matrix()
    at_knot = np.searchsorted(times, knots)
    rel = np.empty((times.size, 3, 3))
    rel[at_knot] = np.eye(3)
    longest = int(np.max(np.diff(at_knot)))
    end = np.empty((knots.size - 1, 3, 3))
    for k in range(1, longest + 1):
        idx = at_knot[:-1] + k
        live = idx <= at_knot[1:]
        prev = rel[idx[live] - 1] if k > 1 else np.repeat(np.eye(3)[None], int(live.sum()), 0)
        cur = np.einsum("nij,njk->nik", prev, step[idx[live] - 1])
        last = idx[live] == at_knot[1:][live]
        end[np.flatnonzero(live)[last]] = cur[last]
        rel[idx[live][~last]] = cur[~last]

    R0 = trajectory.poses[:, :3, :3]
    want = np.einsum("nji,njk->nik", R0[:-1], R0[1:])
    miss = Rotation.from_matrix(np.einsum("nji,njk->nik", end, want)).as_rotvec()
    frac = (times - knots[seg]) / np.diff(knots)[seg]
    R = np.einsum(
        "nij,njk,nkl->nil",
        R0[seg],
        rel,
        Rotation.from_rotvec(frac[:, None] * miss[seg]).as_matrix(),
    )
    R[at_knot] = R0

    poses = np.repeat(np.eye(4)[None], times.size, axis=0)
    poses[:, :3, :3] = R
    poses[:, :3, 3] = CubicSpline(knots, trajectory.positions)(times)
    linear = ~usable[seg]
    if np.any(linear):
        poses[linear, :3, 3] = trajectory.interpolate(times[linear])[1]
    return Trajectory(timestamps=times, poses=poses, ref_lla=trajectory.ref_lla)


def deskew_lidar(
    xyz: np.ndarray,
    point_times_s: np.ndarray,
    trajectory: Trajectory,
    *,
    ref_time_s: float | None = None,
    strict_bounds: bool = True,
) -> np.ndarray:
    """Move every point of a scan into the LiDAR frame at one time.

    point_times_s: absolute capture time per point, ``frame.timestamp_s + frame.time_offsets_s``.
    ref_time_s: output frame time (default the middle of the scan). Pass ``None`` for the middle.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    times = np.asarray(point_times_s, dtype=np.float64).ravel()
    if pts.shape != (times.size, 3):
        raise ValueError(f"Expected points shape ({times.size}, 3), got {pts.shape}")
    if times.size == 0:
        return pts.reshape(0, 3)
    ref = 0.5 * (times.min() + times.max()) if ref_time_s is None else float(ref_time_s)
    # A scan has a few thousand distinct firing times, far fewer than points.
    uniq, inverse = np.unique(times, return_inverse=True)
    R, p = trajectory.interpolate(uniq, strict_bounds=strict_bounds)
    R_ref, p_ref = trajectory.interpolate(np.array([ref]), strict_bounds=strict_bounds)
    world = np.einsum("nij,nj->ni", R[inverse], pts) + p[inverse]
    return (world - p_ref[0]) @ R_ref[0]


@dataclass(frozen=True)
class ShutterModel:
    """When each row of an image was captured, on the LiDAR clock.

    ``t(row) = stamp + time_offset_s + (raw_row - (height - 1) / 2) * line_delay_s``

    ``time_offset_s`` refers to the middle row, so it stays comparable with a global shutter
    (``line_delay_s = 0``). A negative line delay means the sensor reads from the bottom up.
    """

    time_offset_s: float = 0.0
    line_delay_s: float = 0.0
    height: int = 0

    def row_times(self, stamp_s: float, raw_rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(raw_rows, dtype=np.float64)
        centre = 0.5 * (self.height - 1)
        return float(stamp_s) + self.time_offset_s + (rows - centre) * self.line_delay_s


def raw_image_rows(uv_rect: np.ndarray, intrinsics: CameraIntrinsics) -> np.ndarray:
    """Sensor row that produced each pixel of a rectified image.

    GO publishes ``image_rect`` topics. Rows were read out before rectification, so a rectified
    row mixes several sensor rows. This applies the ROS plumb_bob model to go back.
    """
    uv = np.asarray(uv_rect, dtype=np.float64).reshape(-1, 2)
    P, K = intrinsics.P, intrinsics.K
    ray = np.column_stack(
        ((uv[:, 0] - P[0, 2]) / P[0, 0], (uv[:, 1] - P[1, 2]) / P[1, 1], np.ones(len(uv)))
    )
    ray = ray @ np.asarray(intrinsics.R, dtype=np.float64)  # rows of R^T
    x, y = ray[:, 0] / ray[:, 2], ray[:, 1] / ray[:, 2]
    d = np.zeros(5)
    given = np.asarray(intrinsics.D, dtype=np.float64).ravel()[:5]
    d[: given.size] = given
    r2 = x * x + y * y
    radial = 1.0 + r2 * (d[0] + r2 * (d[1] + r2 * d[4]))
    yd = y * radial + d[2] * (r2 + 2.0 * y * y) + 2.0 * d[3] * x * y
    return K[1, 1] * yd + K[1, 2]


def project_world_to_rectified(
    xyz_world: np.ndarray,
    trajectory: Trajectory,
    T_cam_lidar: np.ndarray,
    intrinsics: CameraIntrinsics,
    stamp_s: float,
    shutter: ShutterModel | None = None,
    *,
    min_depth_m: float = 0.2,
    iterations: int = 3,
    strict_bounds: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project static world points into a rectified image taken by a moving camera.

    With a rolling shutter the row fixes the capture time and the capture time moves the row, so
    the pose is refined a few times per point. ``T_cam_lidar`` maps LiDAR points into the camera's
    optical frame. Returns the same (uv, depth, valid_mask) as ``project_points_to_camera``.
    """
    pts = np.asarray(xyz_world, dtype=np.float64).reshape(-1, 3)
    shutter = shutter or ShutterModel(height=intrinsics.height)
    if shutter.line_delay_s and shutter.height != intrinsics.height:
        raise ValueError(f"Shutter height {shutter.height} != image height {intrinsics.height}")
    P = intrinsics.P
    centre = 0.5 * (intrinsics.height - 1)
    times = np.full(len(pts), shutter.row_times(stamp_s, np.array(centre)))
    uv = np.zeros((len(pts), 2))
    z = np.zeros(len(pts))
    for _ in range(max(1, int(iterations)) if shutter.line_delay_s else 1):
        R, p = trajectory.interpolate(times, strict_bounds=strict_bounds)
        cam = transform_points(np.einsum("nji,nj->ni", R, pts - p), T_cam_lidar)
        z = cam[:, 2]
        safe = np.where(z > min_depth_m, z, np.inf)
        uv = np.column_stack(
            (P[0, 0] * cam[:, 0] / safe + P[0, 2], P[1, 1] * cam[:, 1] / safe + P[1, 2])
        )
        # Rows outside the sensor would extrapolate the readout. They are discarded below.
        rows = np.clip(raw_image_rows(uv, intrinsics), 0, intrinsics.height - 1)
        times = shutter.row_times(stamp_s, rows)
    valid = (
        (z > min_depth_m)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < intrinsics.width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < intrinsics.height)
    )
    return uv[valid], z[valid], valid
