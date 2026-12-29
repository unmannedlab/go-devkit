"""Campaign-aware sensor calibration, SE(3) TF graph, and time synchronization."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from go_devkit.registry import REGISTRY_DIR, get_sequence, normalize_sequence_name

if TYPE_CHECKING:
    from go_devkit.refined import CameraRefinement


@dataclass(frozen=True)
class RadarSpecs:
    range_resolution_m: float
    range_bins: int
    azimuth_samples: int
    encoder_size: int
    rotation_rate_hz: float
    sweep_duration_s: float
    azimuth_convention: str
    oxford_png_shape: tuple[int, int]
    oxford_header_cols: int
    oxford_png_sweep_start_offset_s: float
    raw_fftdata_header_offset_s: float
    range_offset_m: float = 0.0  # add to bin centres. Constant electronic delay
    doppler_range_s: float = 0.0  # add this times the closing speed. FMCW range-Doppler coupling


@dataclass(frozen=True)
class GPSCalibration:
    topic: str
    rate_hz: float
    lever_arm_in_lidar_xyz_m: np.ndarray  # (3,)
    lever_arm_in_sensor_plate_xyz_m: np.ndarray | None  # Requires a resolved plate pose
    time_offset_s: float  # t_lidar = t_gps + time_offset_s


def _make_se3(xyz: list[float], quat_xyzw: list[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


def invert_se3(T: np.ndarray) -> np.ndarray:
    """Invert a 4x4 SE(3) rigid transformation matrix."""
    T_inv = np.eye(4, dtype=np.float64)
    R_t = T[:3, :3].T
    T_inv[:3, :3] = R_t
    T_inv[:3, 3] = -R_t @ T[:3, 3]
    return T_inv


class Calibration:
    """LiDAR-relative campaign fits, plus the static TF graph for a selected recording."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.raw = data
        self.tf_profile = data.get("tf_profile")
        self.tf_provisional = data.get("tf_provisional", False)
        self.cameras: dict[str, CameraRefinement] = {}  # only filled when refined
        # MicroStrain stamp + this = LiDAR point clock. Only known when refined (about -5 ms).
        self.imu_time_offset_s: float = 0.0
        if "refinement" in data:
            from go_devkit.refined import camera_refinements

            self.cameras = camera_refinements(data["refinement"])
            self.imu_time_offset_s = float(data["refinement"].get("imu", {}).get("time_offset_s", 0.0))
        self.campaign: str = str(data["campaign"])
        self.description: str = str(data.get("description", ""))
        self.reference_frame: str = str(data.get("reference_frame", "lester/ouster_center_link"))

        radar_d = data["radar"]
        specs_d = radar_d["specs"]
        ts_d = radar_d["time_sync"]
        self.radar_specs = RadarSpecs(
            range_resolution_m=float(specs_d["range_resolution_m"]),
            range_bins=int(specs_d["range_bins"]),
            azimuth_samples=int(specs_d["azimuth_samples"]),
            encoder_size=int(specs_d["encoder_size"]),
            rotation_rate_hz=float(specs_d["rotation_rate_hz"]),
            sweep_duration_s=float(specs_d["sweep_duration_s"]),
            azimuth_convention=str(specs_d.get("azimuth_convention", "cw")),
            oxford_png_shape=(
                int(specs_d["oxford_png_shape"][0]),
                int(specs_d["oxford_png_shape"][1]),
            ),
            oxford_header_cols=int(specs_d["oxford_header_cols"]),
            oxford_png_sweep_start_offset_s=float(ts_d["oxford_png_sweep_start_offset_s"]),
            raw_fftdata_header_offset_s=float(ts_d["raw_fftdata_header_offset_s"]),
            range_offset_m=float(radar_d.get("range_model", {}).get("range_offset_m", 0.0)),
            doppler_range_s=float(radar_d.get("range_model", {}).get("doppler_range_s", 0.0)),
        )
        self.T_lidar_radar: np.ndarray = np.asarray(
            radar_d["T_lidar_radar"]["matrix_4x4"], dtype=np.float64
        )
        unresolved = "tf_profiles" in data
        self.T_sensor_plate_radar = (
            None
            if unresolved
            else np.asarray(radar_d["T_sensor_plate_radar"]["matrix_4x4"], dtype=np.float64)
        )

        gps_d = data["rtk_gps"]
        self.rtk_gps = GPSCalibration(
            topic=str(gps_d["topic"]),
            rate_hz=float(gps_d["rate_hz"]),
            lever_arm_in_lidar_xyz_m=np.asarray(
                gps_d["lever_arm_in_lidar_xyz_m"], dtype=np.float64
            ),
            lever_arm_in_sensor_plate_xyz_m=None
            if unresolved
            else np.asarray(gps_d["lever_arm_in_sensor_plate_xyz_m"], dtype=np.float64),
            time_offset_s=float(gps_d["time_offset_s"]),
        )

        # Build undirected adjacency list: edge (u -> v) stores T_u_v (maps p_v -> p_u).
        self._graph: dict[str, list[tuple[str, np.ndarray]]] = {}
        for tf in data.get("tf_static_from_bags", []):
            parent = str(tf["parent"]).lstrip("/")
            child = str(tf["child"]).lstrip("/")
            T_parent_child = _make_se3(tf["translation_xyz_m"], tf["quaternion_xyzw"])
            self._add_edge(parent, child, T_parent_child)

        radar_frame = str(radar_d.get("frame_id", "navtech")).lstrip("/")
        self._add_edge(self.reference_frame, radar_frame, self.T_lidar_radar)

        T_lidar_gps = np.eye(4, dtype=np.float64)
        T_lidar_gps[:3, 3] = self.rtk_gps.lever_arm_in_lidar_xyz_m
        self._add_edge(self.reference_frame, "lester/rtk_gps_link", T_lidar_gps)

    def _add_edge(self, parent: str, child: str, T_parent_child: np.ndarray) -> None:
        self._graph.setdefault(parent, []).append((child, T_parent_child))
        self._graph.setdefault(child, []).append((parent, invert_se3(T_parent_child)))

    @classmethod
    def from_yaml(cls, path: str | Path, *, bag_name: str | None = None) -> "Calibration":
        """Select by exact recording. Legacy winter files cannot resolve a recording."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if data.get("schema_version", 1) not in (1, 2):
            raise ValueError(f"Unsupported calibration schema_version {data['schema_version']}")
        if "tf_profiles" not in data and bag_name is not None:
            if str(data["campaign"]) == "2025":
                raise ValueError("January bag selection requires a YAML with tf_profiles.")
            filename = Path(bag_name).name
            if filename.startswith("tamu_route1_morning_"):
                filename = filename.removeprefix("tamu_")
            if filename not in data["applies_to_bags"]:
                raise ValueError(f"Calibration does not apply to bag {filename!r}")
        if "tf_profiles" in data and bag_name is not None:
            filename = Path(bag_name).name
            matches = [
                (name, profile, group)
                for name, profile in data.pop("tf_profiles").items()
                for group in ("source_bags", "provisional_bags")
                if filename in profile[group]
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Expected one static TF profile for {filename}, found {len(matches)}"
                )
            name, profile, group = matches[0]
            data["tf_profile"] = name
            data["tf_bag"] = filename
            data["geometry_note"] = profile.get("geometry_note")
            data["tf_provisional"] = group == "provisional_bags"
            data["tf_static_from_bags"].extend(profile["tf_static_from_bags"])
            data["radar"]["T_sensor_plate_radar"] = profile["T_sensor_plate_radar"]
            data["rtk_gps"]["lever_arm_in_sensor_plate_xyz_m"] = profile[
                "lever_arm_in_sensor_plate_xyz_m"
            ]
        return cls(data)

    @classmethod
    def from_campaign(cls, campaign: str) -> "Calibration":
        c = str(campaign).strip()
        path = REGISTRY_DIR / f"calib_{c}.yaml"
        if not path.is_file():
            raise ValueError(f"Unsupported campaign '{campaign}'. Expected '2024' or '2025'.")
        return cls.from_yaml(path)

    @classmethod
    def for_sequence(cls, sequence_name: str, *, refined: bool = False) -> "Calibration":
        """Resolve the released sequence or the exact unsuffixed original recording.

        refined: apply the per-recording refinement, see :mod:`go_devkit.refined`. Its time offsets
        lead to the clock of the LiDAR points, so use motion-compensated odometry with it.
        """
        try:
            seq = get_sequence(sequence_name)
            filename = seq.bag
        except KeyError:
            stem = normalize_sequence_name(sequence_name)
            try:
                seq = get_sequence(stem + "_newcal")
            except KeyError:
                raise KeyError(f"Unknown sequence {sequence_name!r}") from None
            filename = stem + ".bag"
        calib = cls.from_yaml(seq.calibration_file, bag_name=filename)
        if not refined:
            return calib
        from go_devkit.refined import apply_refinement, refinement_for

        return cls(apply_refinement(calib.raw, refinement_for(filename), calib.get_transform))

    @property
    def frames(self) -> list[str]:
        return sorted(self._graph.keys())

    def require_resolved(self) -> None:
        """Require recording-specific static TFs before exporting a sensor graph."""
        if "tf_profiles" in self.raw or (self.campaign == "2025" and not self.tf_profile):
            raise ValueError("Select a recording with Calibration.for_sequence(name) before export.")

    def get_transform(self, target_frame: str, source_frame: str) -> np.ndarray:
        """Return 4x4 T_target_source mapping points from source_frame into target_frame."""
        target = target_frame.lstrip("/")
        source = source_frame.lstrip("/")
        if target == source:
            return np.eye(4, dtype=np.float64)
        if "tf_profiles" in self.raw:
            missing = {target, source}.difference(self._graph)
            if missing and missing.issubset(
                tf["child"]
                for profile in self.raw["tf_profiles"].values()
                for tf in profile["tf_static_from_bags"]
            ):
                raise KeyError("Sequence-specific transform. Select Calibration.for_sequence(name).")
        if target not in self._graph:
            raise KeyError(f"Unknown target frame '{target}'. Available: {self.frames}")
        if source not in self._graph:
            raise KeyError(f"Unknown source frame '{source}'. Available: {self.frames}")

        # BFS from target to source accumulating T_target_curr
        q: deque[tuple[str, np.ndarray]] = deque([(target, np.eye(4, dtype=np.float64))])
        visited = {target}
        while q:
            curr, T_target_curr = q.popleft()
            for nxt, T_curr_nxt in self._graph[curr]:
                if nxt in visited:
                    continue
                T_target_nxt = T_target_curr @ T_curr_nxt
                if nxt == source:
                    return T_target_nxt
                visited.add(nxt)
                q.append((nxt, T_target_nxt))
        if "tf_profiles" in self.raw:
            raise KeyError("Sequence-specific transform. Select Calibration.for_sequence(name).")
        raise RuntimeError(f"No TF path between '{target}' and '{source}'.")

    def radar_row_timestamps(
        self,
        t_png_sweep_end_s: float,
        n_azimuths: int | None = None,
    ) -> np.ndarray:
        """Compute per-azimuth LiDAR-clock timestamps for an Oxford polar radar PNG sweep."""
        n = int(n_azimuths or self.radar_specs.azimuth_samples)
        t_start = float(t_png_sweep_end_s) + self.radar_specs.oxford_png_sweep_start_offset_s
        if n <= 1:
            return np.array([t_start], dtype=np.float64)
        frac = np.linspace(0.0, 1.0, n, dtype=np.float64)
        return t_start + frac * self.radar_specs.sweep_duration_s

    def gps_to_lidar_time(self, t_gps_s: np.ndarray | float) -> np.ndarray | float:
        """Convert RTK GPS timestamp(s) to LiDAR clock: t_lidar = t_gps + dt."""
        return t_gps_s + self.rtk_gps.time_offset_s

    def summary_dict(self) -> dict[str, Any]:
        return {
            "campaign": self.campaign,
            "tf_profile": self.tf_profile,
            "geometry_note": self.raw.get("geometry_note"),
            "tf_bag": self.raw.get("tf_bag"),
            "tf_provisional": self.tf_provisional,
            "refined": "refinement" in self.raw,
            "reference_frame": self.reference_frame,
            "frames": self.frames,
            "T_lidar_radar_xyz_m": self.T_lidar_radar[:3, 3].round(5).tolist(),
            "radar_oxford_png_offset_s": self.radar_specs.oxford_png_sweep_start_offset_s,
            "radar_raw_fft_offset_s": self.radar_specs.raw_fftdata_header_offset_s,
            "rtk_gps_lever_arm_in_lidar_xyz_m": self.rtk_gps.lever_arm_in_lidar_xyz_m.round(
                5
            ).tolist(),
            "rtk_gps_time_offset_s": self.rtk_gps.time_offset_s,
        }
