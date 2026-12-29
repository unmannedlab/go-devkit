"""Opt-in calibration refined per recording.

``Calibration.for_sequence(name)`` returns the published campaign calibration.
``Calibration.for_sequence(name, refined=True)`` replaces what the recording itself could improve:
GPS lever arm and clock, radar mount, clock and range model, camera poses, focal lengths and clocks,
and the MicroStrain IMU rotation. Everything else keeps its published value.

Time base: refined offsets lead to the clock of the LiDAR points, ``stamp + time_offsets_s``. Use
them with trajectories from motion-compensated scans. Odometry that stamps a whole scan with its
start time is 50 to 80 ms early on this clock, and the published offsets absorbed that.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from go_devkit.motion import ShutterModel
from go_devkit.registry import REGISTRY_DIR

if TYPE_CHECKING:
    from go_devkit.io.bag import CameraIntrinsics

CAMERA_LINKS = {
    "rgb_left": "lester/stereo_left_link",
    "rgb_right": "lester/stereo_right_link",
    "rgb_rear": "lester/rear_center_link",
    "lwir": "lester/lwir_front_link",
}


@dataclass(frozen=True)
class CameraRefinement:
    """Focal lengths of the rectified image and the capture time of its rows."""

    fx: float
    fy: float
    shutter: ShutterModel
    source: str  # "recording", or "campaign" if this recording could not determine it

    def intrinsics(self, published: CameraIntrinsics) -> CameraIntrinsics:
        """Published camera info with the refined focal lengths in ``P``. ``K`` and ``D`` stay."""
        P = np.array(published.P, dtype=np.float64)
        P[0, 0], P[1, 1] = self.fx, self.fy
        return replace(published, P=P)


@lru_cache(maxsize=1)
def _load() -> dict[str, Any]:
    path = REGISTRY_DIR / "calib_refined.yaml"
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8"))["recordings"]


def refinement_for(name: str) -> dict[str, Any]:
    """Refinement of one recording, with uncertainties, held-out errors and sources."""
    key = name.removesuffix(".bag").removesuffix("_newcal").replace("tamu_route1_", "route1_")
    try:
        return copy.deepcopy(_load()[key])
    except KeyError:
        raise KeyError(f"No refined calibration for {name!r}") from None


def _pose(T: np.ndarray) -> dict[str, Any]:
    R = Rotation.from_matrix(T[:3, :3])
    return {
        "translation_xyz_m": T[:3, 3].tolist(),
        "quaternion_xyzw": R.as_quat().tolist(),
        "rpy_deg": R.as_euler("xyz", degrees=True).tolist(),
    }


def _matrix(d: dict[str, Any]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(d["quaternion_xyzw"]).as_matrix()
    T[:3, 3] = d["translation_xyz_m"]
    return T


def apply_refinement(
    data: dict[str, Any], entry: dict[str, Any], get_transform: Any
) -> dict[str, Any]:
    """Return a copy of a resolved calibration document with one recording's refinement applied.

    get_transform: ``Calibration.get_transform`` of the published calibration.
    """
    data = copy.deepcopy(data)
    lidar = str(data.get("reference_frame", "lester/ouster_center_link"))
    plate = "lester/sensor_plate_link"
    T_plate_lidar = get_transform(plate, lidar)

    moved: dict[str, np.ndarray] = {}  # frame -> T_lidar_frame
    for camera, c in entry.get("cameras", {}).items():
        moved[CAMERA_LINKS[camera]] = _matrix(c["T_lidar_link"])
    if "imu" in entry:
        T = np.array(get_transform(lidar, "lester/imu_link"))
        T[:3, :3] = Rotation.from_quat(entry["imu"]["quaternion_xyzw"]).as_matrix()
        moved["lester/imu_link"] = T
    for tf in data["tf_static_from_bags"]:
        child = str(tf["child"]).lstrip("/")
        if child in moved:
            T_lidar_parent = get_transform(lidar, str(tf["parent"]).lstrip("/"))
            tf.update(_pose(np.linalg.inv(T_lidar_parent) @ moved.pop(child)))
    if moved:
        raise ValueError(f"The published TF tree has no frames {sorted(moved)}")

    if "radar" in entry:
        r = entry["radar"]
        T = np.array(data["radar"]["T_lidar_radar"]["matrix_4x4"], dtype=np.float64)
        T[:2, 3] = r["xy_m"]
        T[:3, :3] = Rotation.from_euler("z", r["yaw_deg"], degrees=True).as_matrix()
        data["radar"]["T_lidar_radar"] = {**_pose(T), "matrix_4x4": T.tolist()}
        T_plate = T_plate_lidar @ T
        data["radar"]["T_sensor_plate_radar"] = {**_pose(T_plate), "matrix_4x4": T_plate.tolist()}
        sync = data["radar"]["time_sync"]
        sweep = float(data["radar"]["specs"]["sweep_duration_s"])
        sync["raw_fftdata_header_offset_s"] = r["time_offset_s"]
        sync["oxford_png_sweep_start_offset_s"] = r["time_offset_s"] - sweep
        data["radar"]["range_model"] = {
            "range_offset_m": r["range_offset_m"],
            "doppler_range_s": r["doppler_range_s"],
        }
    if "rtk_gps" in entry:
        g = entry["rtk_gps"]
        lever = np.asarray(g["lever_arm_in_lidar_xyz_m"], dtype=np.float64)
        on_plate = T_plate_lidar[:3, :3] @ lever + T_plate_lidar[:3, 3]
        data["rtk_gps"]["lever_arm_in_lidar_xyz_m"] = lever.tolist()
        data["rtk_gps"]["lever_arm_in_sensor_plate_xyz_m"] = on_plate.tolist()
        data["rtk_gps"]["time_offset_s"] = g["time_offset_s"]
    data["refinement"] = entry
    return data


def camera_refinements(entry: dict[str, Any]) -> dict[str, CameraRefinement]:
    return {
        name: CameraRefinement(
            fx=float(c["fx"]),
            fy=float(c["fy"]),
            shutter=ShutterModel(
                float(c["time_offset_s"]), float(c["line_delay_s"]), int(c["image_height"])
            ),
            source=str(c["source"]),
        )
        for name, c in entry.get("cameras", {}).items()
    }
