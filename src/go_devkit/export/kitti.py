"""Export a Great Outdoors sequence to KITTI-compatible LiDAR + GT pose directory layout."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm

from go_devkit.geometry import T_OPTICAL_FROM_FLU
from go_devkit.io.bag import CAMERA_FRAME_MAP, GOSequence


def _prepare_output_dir(out: Path, *, overwrite: bool, managed_subdirs: tuple[str, ...]) -> None:
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Output directory '{out}' is not empty. Pass `overwrite=True` to replace managed outputs."
            )
        for sub in managed_subdirs:
            p = out / sub
            if p.is_dir():
                shutil.rmtree(p)
            elif p.is_file():
                p.unlink()
    out.mkdir(parents=True, exist_ok=True)


def export_kitti_sequence(
    seq: GOSequence,
    out_dir: str | Path,
    *,
    start_offset_s: float = 0.0,
    duration_s: float | None = None,
    stride: int = 1,
    include_images: bool = False,
    rebase_to_first: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export LiDAR `.bin` scans, timestamps, `calib.txt`, and RTK-GPS GT poses in KITTI layout."""
    out = Path(out_dir)
    _prepare_output_dir(
        out,
        overwrite=overwrite,
        managed_subdirs=(
            "velodyne",
            "image_2",
            "lwir",
            "times.txt",
            "timestamps_epoch.txt",
            "poses.txt",
            "poses_enu.txt",
            "gt_rtk_tum.txt",
            "calib.txt",
            "associations.json",
            "metadata.json",
        ),
    )

    velodyne_dir = out / "velodyne"
    velodyne_dir.mkdir(parents=True, exist_ok=True)
    if include_images:
        (out / "image_2").mkdir(parents=True, exist_ok=True)
        (out / "lwir").mkdir(parents=True, exist_ok=True)

    gt_traj, ref_lla = seq.load_rtk_gt_trajectory()
    gt_traj.to_tum(out / "gt_rtk_tum.txt")
    intrinsics = seq.read_camera_intrinsics()

    modalities = ("lidar", "rgb_left", "lwir") if include_images else ("lidar",)
    frame_times: list[float] = []
    associations: list[dict[str, Any]] = []
    skipped_out_of_gt = 0
    frame_idx = 0

    for frame in tqdm(
        seq.iter_synced(
            modalities=modalities,
            start_offset_s=start_offset_s,
            duration_s=duration_s,
            stride=stride,
        ),
        desc=f"Exporting KITTI ({seq.meta.name})",
    ):
        assert frame.lidar is not None
        # Skip frames outside RTK-GPS support instead of silently freezing endpoint poses
        if frame.timestamp_s < gt_traj.t_min or frame.timestamp_s > gt_traj.t_max:
            skipped_out_of_gt += 1
            continue

        xyz = frame.lidar.xyz.astype(np.float32)
        if frame.lidar.intensity is not None and frame.lidar.intensity.size == xyz.shape[0]:
            inten = frame.lidar.intensity.astype(np.float32).reshape(-1, 1)
        else:
            inten = np.zeros((xyz.shape[0], 1), dtype=np.float32)
        xyzi = np.hstack((xyz, inten))
        xyzi.tofile(velodyne_dir / f"{frame_idx:06d}.bin")

        assoc: dict[str, Any] = {
            "frame_idx": frame_idx,
            "lidar_timestamp_s": frame.timestamp_s,
            "velodyne": f"velodyne/{frame_idx:06d}.bin",
        }
        if include_images:
            if frame.rgb_left is not None:
                im_rel = f"image_2/{frame_idx:06d}.png"
                Image.fromarray(frame.rgb_left.image).save(out / im_rel)
                assoc["rgb_left"] = im_rel
                assoc["rgb_left_delta_s"] = frame.rgb_left.sync_delta_s
            else:
                assoc["rgb_left"] = None
            if frame.lwir is not None:
                lw_rel = f"lwir/{frame_idx:06d}.png"
                Image.fromarray(frame.lwir.image).save(out / lw_rel)
                assoc["lwir"] = lw_rel
                assoc["lwir_delta_s"] = frame.lwir.sync_delta_s
            else:
                assoc["lwir"] = None

        associations.append(assoc)
        frame_times.append(frame.timestamp_s)
        frame_idx += 1

    if not frame_times:
        raise RuntimeError(
            f"No LiDAR frames within RTK-GPS support [{gt_traj.t_min:.2f}, {gt_traj.t_max:.2f}] "
            f"exported for {seq.meta.name}."
        )

    ts_arr = np.asarray(frame_times, dtype=np.float64)
    np.savetxt(out / "times.txt", ts_arr - ts_arr[0], fmt="%.9f")
    np.savetxt(out / "timestamps_epoch.txt", ts_arr, fmt="%.9f")

    R_gt, t_gt = gt_traj.interpolate(ts_arr, strict_bounds=True)
    poses_enu = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], ts_arr.size, axis=0)
    poses_enu[:, :3, :3] = R_gt
    poses_enu[:, :3, 3] = t_gt
    np.savetxt(out / "poses_enu.txt", poses_enu[:, :3, :].reshape(-1, 12), fmt="%.8f")

    if rebase_to_first:
        T0_inv = np.linalg.inv(poses_enu[0])
        poses_out = np.einsum("ij,njk->nik", T0_inv, poses_enu)
    else:
        poses_out = poses_enu
    np.savetxt(out / "poses.txt", poses_out[:, :3, :].reshape(-1, 12), fmt="%.8f")

    # Write KITTI-format calib.txt (P2 = stereo_left, P3 = stereo_right, Tr = T_cam_lidar)
    calib_lines: list[str] = []
    for kitti_key, cam_key in (("P2", "rgb_left"), ("P3", "rgb_right"), ("P_lwir", "lwir")):
        if cam_key in intrinsics:
            P = intrinsics[cam_key].P.reshape(-1)
            calib_lines.append(f"{kitti_key}: " + " ".join(f"{v:.8e}" for v in P))
    T_cam_link_lidar = seq.calib.get_transform(CAMERA_FRAME_MAP["rgb_left"], seq.calib.reference_frame)
    # KITTI Tr maps LiDAR points into optical RDF camera coordinates (X right, Y down, Z forward)
    T_cam_opt_lidar = T_OPTICAL_FROM_FLU @ T_cam_link_lidar
    calib_lines.append("Tr: " + " ".join(f"{v:.8e}" for v in T_cam_opt_lidar[:3, :].reshape(-1)))
    calib_lines.append(
        "Tr_lidar_radar: " + " ".join(f"{v:.8e}" for v in seq.calib.T_lidar_radar[:3, :].reshape(-1))
    )
    (out / "calib.txt").write_text("\n".join(calib_lines) + "\n", encoding="utf-8")
    (out / "associations.json").write_text(json.dumps(associations, indent=2) + "\n", encoding="utf-8")

    meta_out = {
        "sequence": seq.meta.name,
        "campaign": seq.meta.campaign,
        "known_issues": list(seq.meta.known_issues),
        "pose_frame": "lidar_rebased_to_frame0" if rebase_to_first else "lidar_enu",
        "num_frames": frame_idx,
        "skipped_out_of_gt_support": skipped_out_of_gt,
        "ref_lla": list(ref_lla),
        "calibration": seq.calib.summary_dict(),
    }
    (out / "metadata.json").write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")
    return meta_out
