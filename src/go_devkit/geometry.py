"""Cross-modal projection, radar polar-to-Cartesian conversion, and SE(3) radar deskewing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import map_coordinates

if TYPE_CHECKING:
    from go_devkit.calibration import Calibration
    from go_devkit.io.radar import RadarScan
    from go_devkit.io.trajectory import Trajectory

# Rigid rotation mapping ROS FLU camera_link (X fwd, Y left, Z up) -> optical RDF (X right, Y down, Z fwd)
T_OPTICAL_FROM_FLU = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
T_FLU_FROM_OPTICAL = T_OPTICAL_FROM_FLU.T.copy()


def transform_points(xyz: np.ndarray, T_target_source: np.ndarray) -> np.ndarray:
    """Apply a 4x4 SE(3) transform to an (N, 3) point cloud."""
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.size == 0:
        return pts.reshape(0, 3)
    return pts @ T_target_source[:3, :3].T + T_target_source[:3, 3]


def project_points_to_camera(
    xyz_src: np.ndarray,
    T_cam_src: np.ndarray,
    K: np.ndarray,
    image_shape: tuple[int, int],
    *,
    D: np.ndarray | None = None,
    min_depth_m: float = 0.2,
    optical_from_ros_camera: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D points into a rectified (or distorted) camera image.

    Returns:
        uv: (M, 2) pixel coordinates (u, v) for valid in-bounds points.
        depths: (M,) depth values in meters.
        valid_mask: (N,) boolean mask into xyz_src.
    """
    pts_cam = transform_points(xyz_src, T_cam_src)
    if optical_from_ros_camera:
        pts_cam = np.column_stack((-pts_cam[:, 1], -pts_cam[:, 2], pts_cam[:, 0]))

    z = pts_cam[:, 2]
    in_front = z > float(min_depth_m)
    x = np.divide(pts_cam[:, 0], z, out=np.zeros_like(z), where=in_front)
    y = np.divide(pts_cam[:, 1], z, out=np.zeros_like(z), where=in_front)

    if D is not None and np.any(np.asarray(D) != 0):
        d = np.asarray(D, dtype=np.float64).ravel()
        k1 = d[0] if d.size > 0 else 0.0
        k2 = d[1] if d.size > 1 else 0.0
        p1 = d[2] if d.size > 2 else 0.0
        p2 = d[3] if d.size > 3 else 0.0
        k3 = d[4] if d.size > 4 else 0.0
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x, y = xd, yd

    u = K[0, 0] * x + K[0, 2]
    v = K[1, 1] * y + K[1, 2]
    H, W = int(image_shape[0]), int(image_shape[1])
    valid_mask = in_front & (u >= 0.0) & (u < W) & (v >= 0.0) & (v < H)
    uv = np.column_stack((u[valid_mask], v[valid_mask]))
    return uv, z[valid_mask], valid_mask


def polar_to_cartesian_bev(
    polar: np.ndarray,
    azimuths_rad: np.ndarray,
    range_res_m: float,
    *,
    resolution_m: float = 0.25,
    size_px: int = 400,
    order: int = 1,
    valid_azimuths: np.ndarray | None = None,
    max_az_gap_rad: float = 0.06,
    range_offset_m: float = 0.0,
) -> np.ndarray:
    """Convert a (N_az, N_bins) polar radar sweep into a (size_px, size_px) Cartesian BEV image.

    range_offset_m: added to the range of every bin, ``calib.radar_specs.range_offset_m`` of a
    refined calibration (about -0.4 m, nine bins). This function places bin k at ``k * range_res_m``;
    the fitted offset belongs to bin centres at ``(k + 0.5) * range_res_m``, as in
    :func:`deskew_radar_to_lidar`, so half a bin (2 cm) remains here.

    Convention: image center is sensor origin; +X (forward) points UP (row 0), +Y (left) points LEFT (col 0).
    Invalid azimuth rows (`valid_azimuths == False`) and large missing-sector angular gaps (`> max_az_gap_rad`)
    are masked to 0 instead of smearing returns across missing packets.
    """
    if valid_azimuths is not None:
        vmask = np.asarray(valid_azimuths, dtype=bool).ravel()
        polar_use = polar[vmask]
        az_use = azimuths_rad[vmask]
    else:
        polar_use = polar
        az_use = azimuths_rad

    if polar_use.shape[0] < 2:
        return np.zeros((size_px, size_px), dtype=np.float32)

    half = (size_px - 1) / 2.0
    grid = (np.arange(size_px, dtype=np.float64) - half) * float(resolution_m)
    yy, xx = np.meshgrid(-grid, -grid)  # xx: forward, yy: left

    r_bins = (np.hypot(xx, yy) - float(range_offset_m)) / float(range_res_m)
    theta = np.arctan2(yy, xx) % (2.0 * np.pi)

    az_order = np.argsort(az_use)
    az_sorted = az_use[az_order]
    polar_sorted = polar_use[az_order]
    # Deduplicate identical azimuth angles (keep first valid row)
    az_sorted, uniq_idx = np.unique(az_sorted, return_index=True)
    polar_sorted = polar_sorted[uniq_idx]
    if az_sorted.size < 2:
        return np.zeros((size_px, size_px), dtype=np.float32)

    az_ext = np.concatenate(([az_sorted[-1] - 2.0 * np.pi], az_sorted, [az_sorted[0] + 2.0 * np.pi]))
    polar_ext = np.vstack((polar_sorted[-1:], polar_sorted, polar_sorted[:1]))

    theta_flat = theta.ravel()
    az_idx = np.interp(theta_flat, az_ext, np.arange(az_ext.size, dtype=np.float64)).reshape(
        size_px, size_px
    )
    coords = np.array([az_idx, r_bins])
    bev = map_coordinates(polar_ext.astype(np.float32), coords, order=order, mode="constant", cval=0.0)

    # Zero out pixels falling inside missing-packet angular gaps larger than max_az_gap_rad
    pos = np.searchsorted(az_ext, theta_flat)
    pos = np.clip(pos, 1, az_ext.size - 1)
    gap = az_ext[pos] - az_ext[pos - 1]
    in_gap = (gap > float(max_az_gap_rad)).reshape(size_px, size_px)
    bev[in_gap] = 0.0
    return bev


def deskew_radar_to_lidar(
    scan: "RadarScan",
    trajectory: "Trajectory",
    calib: "Calibration",
    *,
    ref_time_s: float | None = None,
    intensity_threshold: float = 65.0,
    min_range_m: float = 2.5,
    max_range_m: float = 120.0,
    top_k_per_azimuth: int = 4,
    strict_bounds: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract strong valid radar returns and apply full SE(3) motion compensation into LiDAR frame.

    Every row uses its own capture time. Ranges are corrected for the constant offset and, because
    the radar is FMCW, for the Doppler shift of static objects (both from ``calib.radar_specs``).
    """
    n_az, n_bins = scan.polar.shape
    row_times = scan.row_timestamps_lidar(calib)
    valid_az = scan.valid_azimuths if scan.valid_azimuths is not None else np.ones(n_az, dtype=bool)
    if not np.any(valid_az):
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=np.float32)

    t_ref = float(ref_time_s) if ref_time_s is not None else scan.midpoint_lidar_s(calib)

    min_bin = max(0, int(min_range_m / scan.range_res_m))
    max_bin = min(n_bins, int(max_range_m / scan.range_res_m))
    if max_bin <= min_bin:
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=np.float32)

    R_ref, t_ref_pos = trajectory.interpolate(np.array([t_ref]), strict_bounds=strict_bounds)
    T_world_ref = np.eye(4, dtype=np.float64)
    T_world_ref[:3, :3] = R_ref[0]
    T_world_ref[:3, 3] = t_ref_pos[0]
    T_ref_world = np.linalg.inv(T_world_ref)

    R_rows, t_rows = trajectory.interpolate(row_times, strict_bounds=strict_bounds)
    T_lidar_radar = calib.T_lidar_radar
    specs = calib.radar_specs
    closing = np.zeros(n_az)
    if specs.doppler_range_s:
        # Speed of the antenna along each beam, from the trajectory 20 ms either side of the row
        beams = np.column_stack(
            (np.cos(scan.azimuths_rad), np.sin(scan.azimuths_rad), np.zeros(n_az))
        )
        antenna = []
        for h in (-0.02, 0.02):
            R_h, t_h = trajectory.interpolate(row_times, dt=h, strict_bounds=strict_bounds)
            antenna.append(R_h @ T_lidar_radar[:3, 3] + t_h)
        velocity = (antenna[1] - antenna[0]) / 0.04
        closing = np.einsum("ni,nij,nj->n", velocity, R_rows @ T_lidar_radar[:3, :3], beams)

    pts_list: list[np.ndarray] = []
    int_list: list[np.ndarray] = []
    sub = scan.polar[:, min_bin:max_bin]

    for i in range(n_az):
        if not valid_az[i]:
            continue
        row = sub[i]
        above = np.flatnonzero(row >= intensity_threshold)
        if above.size == 0:
            continue
        if above.size > top_k_per_azimuth:
            top_local = np.argpartition(row[above], -top_k_per_azimuth)[-top_k_per_azimuth:]
            above = above[top_local]
        ranges = (above + min_bin + 0.5) * scan.range_res_m
        ranges = ranges + specs.range_offset_m + specs.doppler_range_s * closing[i]
        az = float(scan.azimuths_rad[i])
        pts_r = np.column_stack((ranges * np.cos(az), ranges * np.sin(az), np.zeros_like(ranges)))

        T_world_lidar_i = np.eye(4, dtype=np.float64)
        T_world_lidar_i[:3, :3] = R_rows[i]
        T_world_lidar_i[:3, 3] = t_rows[i]
        T_ref_radar_i = T_ref_world @ T_world_lidar_i @ T_lidar_radar
        pts_list.append(transform_points(pts_r, T_ref_radar_i))
        int_list.append(row[above].astype(np.float32))

    if not pts_list:
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=np.float32)
    return np.vstack(pts_list), np.concatenate(int_list)
