"""Interactive synchronized multimodal viewer powered by Rerun (`rerun-sdk`)."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from go_devkit.geometry import T_FLU_FROM_OPTICAL, deskew_radar_to_lidar
from go_devkit.io.bag import CAMERA_FRAME_MAP, GOSequence


def _set_rerun_time(rr: Any, timeline: str, timestamp_s: float) -> None:
    """Compatible timeline setter across Rerun 0.19..0.27 (`set_time_seconds`) and 0.28+ (`set_time`)."""
    if hasattr(rr, "set_time"):
        rr.set_time(timeline, timestamp=float(timestamp_s))
    else:
        rr.set_time_seconds(timeline, float(timestamp_s))


def visualize_sequence_rerun(
    seq: GOSequence,
    *,
    start_offset_s: float = 0.0,
    duration_s: float | None = 60.0,
    stride: int = 2,
    modalities: tuple[str, ...] = ("lidar", "rgb_left", "lwir", "radar"),
    save_rrd: str | Path | None = None,
    spawn: bool = True,
) -> dict[str, Any]:
    """Stream synchronized LiDAR, RGB, LWIR, raw Radar BEV, deskewed Radar points, and RTK GPS into Rerun.

    Logs full `world/ego` pose transforms, optical RDF camera extrinsics & Pinhole models,
    and clears absent sensor entities each frame so stale data never lingers.
    Requires `pip install 'great-outdoors-devkit[viz]'`.
    """
    try:
        import rerun as rr
    except ImportError as exc:
        raise ImportError(
            "Interactive visualization requires `rerun-sdk`. "
            "Install with: `pip install 'great-outdoors-devkit[viz]'`"
        ) from exc

    rr.init(f"GO-Dataset / {seq.meta.name}", spawn=(spawn and save_rrd is None))
    if save_rrd is not None:
        out_p = Path(save_rrd)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        rr.save(str(out_p))

    gt_traj = None
    gt_warning: str | None = None
    if seq.bag_path is not None and seq.bag_path.is_file():
        try:
            gt_traj, _ = seq.load_rtk_gt_trajectory()
            rr.log(
                "world/rtk_gps_path",
                rr.LineStrips3D([gt_traj.positions.astype(np.float32)]),
                static=True,
            )
        except Exception as exc:
            gt_warning = f"Could not load RTK-GPS trajectory for {seq.meta.name}: {exc}"
            warnings.warn(gt_warning, stacklevel=2)

    # Log static optical RDF camera extrinsics & Pinhole intrinsics relative to world/ego (LiDAR frame)
    intrinsics = seq.read_camera_intrinsics()
    for cam, cam_frame in CAMERA_FRAME_MAP.items():
        try:
            T_ego_cam_link = seq.calib.get_transform(seq.calib.reference_frame, cam_frame)
            T_ego_cam_opt = T_ego_cam_link @ T_FLU_FROM_OPTICAL
            q_xyzw = Rotation.from_matrix(T_ego_cam_opt[:3, :3]).as_quat()
            rr.log(
                f"world/ego/cameras/{cam}",
                rr.Transform3D(
                    translation=T_ego_cam_opt[:3, 3].astype(np.float32),
                    rotation=rr.Quaternion(xyzw=q_xyzw.astype(np.float32)),
                ),
                static=True,
            )
            if cam in intrinsics:
                ci = intrinsics[cam]
                rr.log(
                    f"world/ego/cameras/{cam}",
                    rr.Pinhole(
                        image_from_camera=ci.P[:, :3].astype(np.float32),
                        resolution=[ci.width, ci.height],
                    ),
                    static=True,
                )
        except Exception:
            continue

    logged_frames = 0
    for frame in seq.iter_synced(
        modalities=modalities,
        start_offset_s=start_offset_s,
        duration_s=duration_s,
        stride=stride,
        allow_missing_radar=True,
    ):
        _set_rerun_time(rr, "sensor_time", frame.timestamp_s)

        has_gt_pose = gt_traj is not None and (gt_traj.t_min <= frame.timestamp_s <= gt_traj.t_max)
        if has_gt_pose:
            assert gt_traj is not None
            R_w, t_w = gt_traj.interpolate(np.array([frame.timestamp_s]), strict_bounds=True)
            q_w = Rotation.from_matrix(R_w[0]).as_quat()
            rr.log(
                "world/ego",
                rr.Transform3D(
                    translation=t_w[0].astype(np.float32),
                    rotation=rr.Quaternion(xyzw=q_w.astype(np.float32)),
                ),
            )
        else:
            rr.log("world/ego", rr.Clear(recursive=False))

        if frame.lidar is not None and frame.lidar.xyz.size > 0:
            xyz = frame.lidar.xyz.astype(np.float32)
            z_norm = np.clip((xyz[:, 2] + 2.0) / 6.0, 0.0, 1.0)
            colors = np.stack(
                [
                    (z_norm * 255).astype(np.uint8),
                    ((1.0 - np.abs(z_norm - 0.5) * 2.0) * 255).astype(np.uint8),
                    ((1.0 - z_norm) * 255).astype(np.uint8),
                ],
                axis=1,
            )
            rr.log("world/ego/lidar", rr.Points3D(xyz, colors=colors))
        else:
            rr.log("world/ego/lidar", rr.Clear(recursive=False))

        for cam in ("rgb_left", "rgb_right", "rgb_rear", "lwir"):
            if cam not in modalities:
                continue
            im_frame = getattr(frame, cam, None)
            if im_frame is not None:
                rr.log(f"world/ego/cameras/{cam}", rr.Image(im_frame.image))
            else:
                rr.log(f"world/ego/cameras/{cam}", rr.Clear(recursive=False))

        if "radar" in modalities:
            if frame.radar is not None:
                bev_raw = frame.radar.to_cartesian(resolution_m=0.35, size_px=360)
                rr.log(
                    "world/ego/radar_bev_raw",
                    rr.Image(np.clip(bev_raw, 0, 255).astype(np.uint8)),
                )
                if has_gt_pose:
                    assert gt_traj is not None
                    r_pts, _ = deskew_radar_to_lidar(
                        frame.radar, gt_traj, seq.calib, ref_time_s=frame.timestamp_s
                    )
                    if r_pts.size > 0:
                        rr.log(
                            "world/ego/radar_deskewed_pts",
                            rr.Points3D(
                                r_pts.astype(np.float32),
                                colors=np.tile(
                                    np.array([[255, 165, 0]], dtype=np.uint8), (r_pts.shape[0], 1)
                                ),
                                radii=0.25,
                            ),
                        )
                    else:
                        rr.log("world/ego/radar_deskewed_pts", rr.Clear(recursive=False))
                else:
                    rr.log("world/ego/radar_deskewed_pts", rr.Clear(recursive=False))
            else:
                rr.log("world/ego/radar_bev_raw", rr.Clear(recursive=False))
                rr.log("world/ego/radar_deskewed_pts", rr.Clear(recursive=False))

        logged_frames += 1

    return {
        "sequence": seq.meta.name,
        "logged_frames": logged_frames,
        "save_rrd": str(save_rrd) if save_rrd else None,
        "gt_warning": gt_warning,
    }
