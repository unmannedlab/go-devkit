"""Pure-Python ROS 1 bag reader and unified GOSequence multimodal interface."""

from __future__ import annotations

import io
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from go_devkit.calibration import Calibration
from go_devkit.config import DataPaths
from go_devkit.io.radar import RadarArchive, RadarScan
from go_devkit.io.trajectory import Trajectory, build_rtk_gt_trajectory
from go_devkit.registry import SequenceMeta, get_sequence

_PF_DTYPE = {
    1: np.int8,
    2: np.uint8,
    3: np.int16,
    4: np.uint16,
    5: np.int32,
    6: np.uint32,
    7: np.float32,
    8: np.float64,
}

TOPIC_MAP = {
    "lidar": "/lester/lidar_points",
    "lidar_imu": "/lester/ouster_center/imu",
    "imu": "/lester/imu/data",
    "imu_raw": "/lester/imu/data_raw",
    "odom": "/lester/odom",
    "gps": "/lester/fix",
    "gps_time": "/lester/time_reference",
    "ublox_gps": "/lester/ublox/fix",
    "rgb_left": "/lester/stereo_left/image_rect_color/compressed",
    "rgb_right": "/lester/stereo_right/image_rect_color/compressed",
    "rgb_rear": "/lester/rear_center/image_rect_color/compressed",
    "lwir": "/lester/lwir_front/image_rect/compressed",
    "rgb_left_info": "/lester/stereo_left/camera_info",
    "rgb_right_info": "/lester/stereo_right/camera_info",
    "rgb_rear_info": "/lester/rear_center/camera_info",
    "lwir_info": "/lester/lwir_front/camera_info",
    "radar_fft": "/Navtech/FFTData",
}

def steady_gps_times(
    arrival_s: np.ndarray,
    reference_arrival_s: np.ndarray,
    reference_utc_s: np.ndarray,
    all_arrival_s: np.ndarray | None = None,
) -> np.ndarray:
    """Replace jittery GPS arrival stamps by the receiver's own measurement times.

    ``/lester/fix`` is stamped on arrival, 70 to 130 ms after the measurement. The matching
    ``/lester/time_reference`` message holds the measurement time. The median delay is added back,
    so offsets calibrated against arrival stamps stay valid. Returns the input if most fixes have
    no plausible reference.

    all_arrival_s: arrival stamps of every valid fix of the recording, when ``arrival_s`` is a
    subset chosen by quality. The median delay is then taken over all of them, which is what the
    calibrated offsets refer to: the delay of the good fixes alone differs by up to 14 ms.
    """
    t = np.asarray(arrival_s, dtype=np.float64)
    ref = np.asarray(reference_arrival_s, dtype=np.float64)
    utc = np.asarray(reference_utc_s, dtype=np.float64)
    if t.size == 0 or ref.size == 0:
        return t
    order = np.argsort(ref, kind="stable")
    ref, utc = ref[order], utc[order]

    def pair(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if ref.size > 1:
            i = np.clip(np.searchsorted(ref, t), 1, ref.size - 1)
            i = np.where(np.abs(ref[i - 1] - t) <= np.abs(ref[i] - t), i - 1, i)
        else:
            i = np.zeros(t.size, int)
        delay = t - utc[i]
        return i, delay, (np.abs(ref[i] - t) < 1e-3) & (delay > 0) & (delay < 0.5)

    i, delay, paired = pair(t)
    if paired.mean() < 0.9:
        return t
    median = np.median(delay[paired])
    if all_arrival_s is not None and np.size(all_arrival_s):
        _, all_delay, all_paired = pair(np.asarray(all_arrival_s, dtype=np.float64))
        if all_paired.mean() >= 0.9:
            median = np.median(all_delay[all_paired])
    return np.where(paired, utc[i] + median, t)


CAMERA_FRAME_MAP = {
    "rgb_left": "lester/stereo_left_link",
    "rgb_right": "lester/stereo_right_link",
    "rgb_rear": "lester/rear_center_link",
    "lwir": "lester/lwir_front_link",
}


def _require_rosbags():
    try:
        from rosbags.highlevel import AnyReader
    except ImportError as exc:
        raise ImportError(
            "Reading ROS 1 `.bag` files requires `rosbags`. "
            "Install with: `pip install 'great-outdoors-devkit[bag]'`"
        ) from exc
    return AnyReader


def header_stamp_ns(msg: Any, fallback_ns: int) -> int:
    """Return ROS message header timestamp in integer nanoseconds, falling back to bag receive time."""
    header = getattr(msg, "header", None)
    if header is not None and getattr(header, "stamp", None) is not None:
        stamp = header.stamp
        sec = int(getattr(stamp, "sec", 0))
        nsec = int(getattr(stamp, "nanosec", getattr(stamp, "nsec", 0)))
        total_ns = sec * 1_000_000_000 + nsec
        if total_ns > 1_000_000_000_000_000:  # > 1e6 seconds
            return total_ns
    return int(fallback_ns)


def header_stamp_sec(msg: Any, fallback_ns: int) -> float:
    """Return ROS message header timestamp in seconds, falling back to bag receive time."""
    return float(header_stamp_ns(msg, fallback_ns)) * 1e-9


def decode_point_offsets_s(msg: Any) -> np.ndarray | None:
    """Seconds from the header stamp to each valid point, in the order of ``decode_pointcloud2``.

    Ouster ``t`` counts nanoseconds from the scan start. ``rel_time`` from ``decode_pointcloud2``
    is rescaled to 0..1 and cannot be turned back into seconds, which motion compensation needs.
    """
    fields = {f.name: f for f in getattr(msg, "fields", ())}
    if "t" not in fields:
        return None
    n = int(msg.width) * int(msg.height)
    if fields["t"].datatype != 6:
        raise ValueError("Expected Ouster point times as uint32 nanoseconds")
    endian = ">" if msg.is_bigendian else "<"
    dtype = np.dtype(
        {
            "names": ["x", "y", "z", "t"],
            "formats": [
                f"{endian}{np.dtype(_PF_DTYPE[fields[k].datatype]).str[1:]}"
                for k in ("x", "y", "z", "t")
            ],
            "offsets": [int(fields[k].offset) for k in ("x", "y", "z", "t")],
            "itemsize": int(msg.point_step),
        }
    )
    buf = np.frombuffer(msg.data, dtype=dtype, count=n)
    xyz = np.column_stack((buf["x"], buf["y"], buf["z"])).astype(np.float64)
    valid = np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1) > 0.1)
    return buf["t"][valid].astype(np.float64) * 1e-9


def decode_pointcloud2(msg: Any) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Decode sensor_msgs/PointCloud2 into (xyz (N,3), intensity (N,)|None, rel_time (N,)|None)."""
    n_points = int(msg.width) * int(msg.height)
    if n_points == 0:
        return np.empty((0, 3), dtype=np.float64), None, None

    fields = {f.name: f for f in msg.fields}
    for axis in ("x", "y", "z"):
        if axis not in fields:
            raise ValueError(f"PointCloud2 missing '{axis}'; available={list(fields)}")

    endian = ">" if msg.is_bigendian else "<"
    names = ["x", "y", "z"]
    formats = [f"{endian}{np.dtype(_PF_DTYPE[fields[a].datatype]).str[1:]}" for a in names]
    offsets = [int(fields[a].offset) for a in names]

    int_field = "intensity" if "intensity" in fields else None
    if int_field:
        names.append(int_field)
        formats.append(f"{endian}{np.dtype(_PF_DTYPE[fields[int_field].datatype]).str[1:]}")
        offsets.append(int(fields[int_field].offset))

    time_field = next((c for c in ("t", "time", "timestamp", "time_offset") if c in fields), None)
    if time_field:
        names.append(time_field)
        formats.append(f"{endian}{np.dtype(_PF_DTYPE[fields[time_field].datatype]).str[1:]}")
        offsets.append(int(fields[time_field].offset))

    dtype = np.dtype(
        {"names": names, "formats": formats, "offsets": offsets, "itemsize": int(msg.point_step)}
    )
    buf = np.frombuffer(msg.data, dtype=dtype, count=n_points)
    xyz = np.column_stack((buf["x"], buf["y"], buf["z"])).astype(np.float64, copy=False)
    valid = np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1) > 0.1)

    intensities = buf[int_field][valid].astype(np.float32) if int_field else None
    rel_times = None
    if time_field:
        raw_t = buf[time_field][valid].astype(np.float64)
        if raw_t.size > 0:
            span = float(raw_t.max() - raw_t.min())
            if span > 0:
                rel_times = (raw_t - float(raw_t.min())) / span

    return xyz[valid], intensities, rel_times


@dataclass
class CameraIntrinsics:
    width: int
    height: int
    K: np.ndarray  # (3, 3)
    D: np.ndarray  # (5,) or similar
    P: np.ndarray  # (3, 4)
    frame_id: str
    R: np.ndarray = field(default_factory=lambda: np.eye(3))  # CameraInfo rectification


@dataclass
class LidarFrame:
    timestamp_s: float
    xyz: np.ndarray
    intensity: np.ndarray | None = None
    rel_times: np.ndarray | None = None
    time_offsets_s: np.ndarray | None = None  # seconds after timestamp_s, for deskew_lidar


@dataclass
class ImageFrame:
    timestamp_s: float
    image: np.ndarray  # (H, W, 3) or (H, W) uint8
    camera_name: str
    intrinsics: CameraIntrinsics | None = None
    sync_delta_s: float | None = None


@dataclass
class SyncedFrame:
    timestamp_s: float
    lidar: LidarFrame | None = None
    rgb_left: ImageFrame | None = None
    rgb_right: ImageFrame | None = None
    rgb_rear: ImageFrame | None = None
    lwir: ImageFrame | None = None
    radar: RadarScan | None = None
    radar_sync_delta_s: float | None = None


class GOSequence:
    """High-level interface to a single Great Outdoors sequence (bag + radar + calibration)."""

    def __init__(
        self,
        sequence: str | SequenceMeta,
        *,
        root: str | Path | None = None,
        bag_path: str | Path | None = None,
        radar_path: str | Path | None = None,
        calib: Calibration | None = None,
    ) -> None:
        self.meta = sequence if isinstance(sequence, SequenceMeta) else get_sequence(sequence)
        self.paths = DataPaths.resolve(root)
        self.bag_path = Path(bag_path) if bag_path else self.paths.find_bag(self.meta.bag)
        # A renamed clip has lost its profile provenance. Require an explicit override.
        if calib is None:
            filename = self.meta.bag
            if self.bag_path is not None:
                filename = self.bag_path.name
                allowed = {self.meta.bag}
                if self.meta.newcal_tf:
                    allowed.add(self.meta.bag.removesuffix("_newcal.bag") + ".bag")
                if self.meta.bag.startswith("route1_morning_"):
                    allowed.add("tamu_" + self.meta.bag)
                if filename not in allowed:
                    raise ValueError(
                        f"Cannot match bag {filename!r} to {self.meta.name!r}. "
                        "For a renamed clip, pass calib=Calibration.for_sequence(original_name)."
                    )
            calib = Calibration.for_sequence(filename)
        if calib.campaign != self.meta.campaign:
            raise ValueError(
                f"Calibration campaign {calib.campaign} does not match "
                f"{self.meta.name} ({self.meta.campaign})."
            )
        self.calib = calib
        if radar_path is not None:
            self.radar_path: Path | None = Path(radar_path)
        elif self.meta.radar_archive is not None:
            self.radar_path = self.paths.find_radar_archive(self.meta.radar_archive)
        else:
            self.radar_path = None

    def require_bag(self) -> Path:
        if self.bag_path is None or not self.bag_path.is_file():
            raise FileNotFoundError(
                f"ROS bag '{self.meta.bag}' not found under {self.paths.root}. "
                f"Download with: `go-devkit download -s {self.meta.name}`"
            )
        return self.bag_path

    def open_radar(self, *, apply_sync: bool = True, allow_unsynced: bool = False) -> RadarArchive:
        if self.radar_path is None or not self.radar_path.exists():
            raise FileNotFoundError(
                f"Radar archive '{self.meta.radar_archive}' not found under {self.paths.root}. "
                f"Download with: `go-devkit download -s {self.meta.name} --with-radar --no-bag`"
            )
        return RadarArchive(
            self.radar_path,
            sequence=self.meta,
            calib=self.calib,
            apply_sync=apply_sync,
            allow_unsynced=allow_unsynced,
        )

    def bag_summary(self) -> dict[str, Any]:
        """Return topic counts, duration, and start/end timestamps from the bag header."""
        AnyReader = _require_rosbags()
        bag = self.require_bag()
        with AnyReader([bag]) as reader:
            topics: dict[str, dict[str, Any]] = {}
            for c in reader.connections:
                if c.topic in topics:
                    topics[c.topic]["count"] += int(c.msgcount)
                    topics[c.topic]["connections"] += 1
                else:
                    topics[c.topic] = {
                        "msgtype": c.msgtype,
                        "count": int(c.msgcount),
                        "connections": 1,
                    }
            return {
                "sequence": self.meta.name,
                "bag": str(bag),
                "start_s": float(reader.start_time) * 1e-9,
                "end_s": float(reader.end_time) * 1e-9,
                "duration_s": float(reader.duration) * 1e-9,
                "topics": topics,
            }

    def read_camera_intrinsics(self, *, published: bool = False) -> dict[str, CameraIntrinsics]:
        """Extract first CameraInfo message for each camera stream in the bag.

        With a refined calibration the focal lengths in ``P`` are the refined ones, so that they
        match its camera poses. published=True returns the recorded camera info unchanged.
        """
        AnyReader = _require_rosbags()
        bag = self.require_bag()
        info_topics = {
            TOPIC_MAP[f"{cam}_info"]: cam for cam in ("rgb_left", "rgb_right", "rgb_rear", "lwir")
        }
        found: dict[str, CameraIntrinsics] = {}
        with AnyReader([bag]) as reader:
            conns = [c for c in reader.connections if c.topic in info_topics]
            for conn, _ts, raw in reader.messages(connections=conns):
                cam = info_topics[conn.topic]
                if cam in found:
                    continue
                msg = reader.deserialize(raw, conn.msgtype)
                K = np.asarray(msg.K if hasattr(msg, "K") else msg.k, dtype=np.float64).reshape(3, 3)
                D = np.asarray(msg.D if hasattr(msg, "D") else msg.d, dtype=np.float64).ravel()
                P = np.asarray(msg.P if hasattr(msg, "P") else msg.p, dtype=np.float64).reshape(3, 4)
                found[cam] = CameraIntrinsics(
                    width=int(msg.width),
                    height=int(msg.height),
                    K=K,
                    D=D,
                    P=P,
                    R=np.asarray(msg.R if hasattr(msg, "R") else msg.r, dtype=float).reshape(3, 3),
                    frame_id=str(getattr(msg.header, "frame_id", CAMERA_FRAME_MAP[cam])).lstrip("/"),
                )
                if len(found) == len(conns):
                    break
        if not published:
            for cam, refinement in self.calib.cameras.items():
                if cam in found:
                    found[cam] = refinement.intrinsics(found[cam])
        return found

    def load_rtk_gt_trajectory(
        self,
        *,
        topic: str | None = None,
        ref_lla: tuple[float, float, float] | None = None,
        use_imu_orientation: bool = False,
        max_horizontal_std_m: float = 0.5,
        allow_uncalibrated_topic: bool = False,
        lever_arm_xyz_m: np.ndarray | None = None,
        time_offset_s: float | None = None,
    ) -> tuple[Trajectory, tuple[float, float, float]]:
        """Read RTK GPS (`/lester/fix`) and return calibrated LiDAR-frame ENU ground-truth Trajectory.

        Filters out `NO_FIX` (`status < 0`), non-finite coordinates/altitude, and high-covariance
        fixes (`sqrt(cov_xx + cov_yy) > max_horizontal_std_m`). Uses smoothed ENU GPS course by
        default because embedded IMU orientation is frequently marked unavailable (`cov[0] == -1`)
        or referenced to NED/magnetic north.
        """
        AnyReader = _require_rosbags()
        bag = self.require_bag()
        gps_topic = topic or self.calib.rtk_gps.topic
        if gps_topic != self.calib.rtk_gps.topic:
            if not allow_uncalibrated_topic and (lever_arm_xyz_m is None or time_offset_s is None):
                raise ValueError(
                    f"GPS topic '{gps_topic}' does not match calibrated RTK topic "
                    f"'{self.calib.rtk_gps.topic}'. Provide explicit `lever_arm_xyz_m` and "
                    "`time_offset_s` or set `allow_uncalibrated_topic=True`."
                )
            # Never silently apply SparkFun /lester/fix calibration to an uncalibrated GPS topic
            if lever_arm_xyz_m is None:
                lever_arm_xyz_m = np.zeros(3, dtype=np.float64)
            if time_offset_s is None:
                time_offset_s = 0.0

        gps_t: list[float] = []
        lats: list[float] = []
        lons: list[float] = []
        alts: list[float] = []

        ref_t: list[float] = []
        ref_utc: list[float] = []
        all_gps_t: list[float] = []  # every valid fix, before the quality filter

        imu_t: list[float] = []
        imu_q: list[list[float]] = []

        with AnyReader([bag]) as reader:
            wanted = {gps_topic}
            if gps_topic == TOPIC_MAP["gps"]:
                wanted.add(TOPIC_MAP["gps_time"])
            if use_imu_orientation:
                wanted.add(TOPIC_MAP["imu"])
            conns = [c for c in reader.connections if c.topic in wanted]
            for conn, ts_ns, raw in reader.messages(connections=conns):
                msg = reader.deserialize(raw, conn.msgtype)
                t = header_stamp_sec(msg, ts_ns)
                if conn.topic == gps_topic:
                    status_obj = getattr(msg, "status", None)
                    if status_obj is not None and int(getattr(status_obj, "status", 0)) < 0:
                        continue
                    lat, lon, alt = float(msg.latitude), float(msg.longitude), float(msg.altitude)
                    if not (np.isfinite(lat) and np.isfinite(lon) and np.isfinite(alt)):
                        continue
                    if abs(lat) <= 1e-6 and abs(lon) <= 1e-6:
                        continue
                    all_gps_t.append(t)
                    cov_type = int(getattr(msg, "position_covariance_type", 0))
                    if cov_type > 0 and max_horizontal_std_m is not None:
                        cov = np.asarray(msg.position_covariance, dtype=np.float64).ravel()
                        if cov.size >= 5:
                            var_xy = max(0.0, float(cov[0])) + max(0.0, float(cov[4]))
                            if np.sqrt(var_xy) > float(max_horizontal_std_m):
                                continue
                    gps_t.append(t)
                    lats.append(lat)
                    lons.append(lon)
                    alts.append(alt)
                elif conn.topic == TOPIC_MAP["gps_time"]:
                    ref_t.append(t)
                    ref_utc.append(msg.time_ref.sec + msg.time_ref.nanosec * 1e-9)
                elif conn.topic == TOPIC_MAP["imu"]:
                    ori_cov = getattr(msg, "orientation_covariance", None)
                    if ori_cov is not None and len(ori_cov) > 0 and float(ori_cov[0]) < 0.0:
                        continue  # ROS sentinel: orientation estimate unavailable
                    q = msg.orientation
                    vals = [float(q.x), float(q.y), float(q.z), float(q.w)]
                    if np.all(np.isfinite(vals)) and np.linalg.norm(vals) > 0.5:
                        imu_t.append(t)
                        imu_q.append(vals)

        if not gps_t:
            raise RuntimeError(
                f"No valid RTK GPS fixes found on {gps_topic} in {bag} "
                f"(max_horizontal_std_m={max_horizontal_std_m})."
            )

        # Two fixes of one measurement would give two poses at the same time: keep the first.
        times, keep = np.unique(
            steady_gps_times(gps_t, ref_t, ref_utc, all_gps_t), return_index=True
        )
        gps_t = times.tolist()
        lats, lons, alts = ([v[k] for k in keep] for v in (lats, lons, alts))

        orientations_R: np.ndarray | None = None
        if use_imu_orientation and len(imu_t) >= 2:
            imu_t_arr = np.asarray(imu_t, dtype=np.float64)
            order = np.argsort(imu_t_arr)
            imu_t_arr = imu_t_arr[order]
            imu_q_arr = np.asarray(imu_q, dtype=np.float64)[order]
            _, uid = np.unique(imu_t_arr, return_index=True)
            imu_t_arr = imu_t_arr[uid]
            imu_q_arr = imu_q_arr[uid]
            imu_poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], imu_t_arr.size, axis=0)
            imu_poses[:, :3, :3] = Rotation.from_quat(imu_q_arr).as_matrix()
            imu_traj = Trajectory(timestamps=imu_t_arr, poses=imu_poses)
            dt_use = float(self.calib.rtk_gps.time_offset_s if time_offset_s is None else time_offset_s)
            t_query = np.asarray(gps_t, dtype=np.float64) + dt_use
            R_world_imu, _ = imu_traj.interpolate(t_query)
            T_imu_lidar = self.calib.get_transform("lester/imu_link", self.calib.reference_frame)
            orientations_R = np.einsum("nij,jk->nik", R_world_imu, T_imu_lidar[:3, :3])

        return build_rtk_gt_trajectory(
            np.asarray(gps_t, dtype=np.float64),
            np.asarray(lats, dtype=np.float64),
            np.asarray(lons, dtype=np.float64),
            np.asarray(alts, dtype=np.float64),
            self.calib,
            ref_lla=ref_lla,
            orientations_R=orientations_R,
            lever_arm_xyz_m=lever_arm_xyz_m,
            time_offset_s=time_offset_s,
        )

    def iter_lidar(
        self,
        *,
        start_offset_s: float = 0.0,
        duration_s: float | None = None,
        stride: int = 1,
    ) -> Iterator[LidarFrame]:
        AnyReader = _require_rosbags()
        bag = self.require_bag()
        with AnyReader([bag]) as reader:
            t0_ns = int(reader.start_time) + int(start_offset_s * 1e9)
            t1_ns = None if duration_s is None else t0_ns + int(duration_s * 1e9)
            conns = [c for c in reader.connections if c.topic == TOPIC_MAP["lidar"]]
            idx = 0
            for conn, ts_ns, raw in reader.messages(connections=conns, start=t0_ns, stop=t1_ns):
                if idx % max(1, int(stride)) == 0:
                    msg = reader.deserialize(raw, conn.msgtype)
                    xyz, intensity, rel_t = decode_pointcloud2(msg)
                    yield LidarFrame(
                        timestamp_s=header_stamp_sec(msg, ts_ns),
                        xyz=xyz,
                        intensity=intensity,
                        rel_times=rel_t,
                        time_offsets_s=decode_point_offsets_s(msg),
                    )
                idx += 1

    def iter_synced(
        self,
        *,
        modalities: tuple[str, ...] = ("lidar", "rgb_left", "lwir"),
        start_offset_s: float = 0.0,
        duration_s: float | None = None,
        stride: int = 1,
        max_sync_diff_s: float = 0.15,
        allow_missing_radar: bool = False,
    ) -> Iterator[SyncedFrame]:
        """Stream LiDAR-anchored synchronized multimodal frames using nearest header-time matching.

        Uses a lookahead buffer of `max_sync_diff_s` so cameras arriving slightly after a LiDAR
        message (as well as before) are matched by true minimum `|t_cam - t_lidar|`.
        """
        AnyReader = _require_rosbags()
        bag = self.require_bag()
        cam_mods = [m for m in modalities if m in ("rgb_left", "rgb_right", "rgb_rear", "lwir")]
        want_radar = "radar" in modalities
        if want_radar and (self.radar_path is None or not self.radar_path.exists()):
            if not allow_missing_radar:
                raise FileNotFoundError(
                    f"Radar modality was requested for '{self.meta.name}', but radar archive "
                    f"'{self.meta.radar_archive}' was not found. Pass `allow_missing_radar=True` to omit."
                )
            want_radar = False
        radar_arc = self.open_radar() if want_radar else None
        radar_mid = radar_arc.midpoints_lidar() if radar_arc is not None else np.empty(0)
        intrinsics = self.read_camera_intrinsics() if cam_mods else {}

        topic_to_cam = {TOPIC_MAP[m]: m for m in cam_mods}
        wanted_topics = {TOPIC_MAP["lidar"], *topic_to_cam.keys()}

        # Rolling buffers for true nearest-header-time matching
        cam_buffers: dict[str, deque[tuple[float, bytes]]] = {cam: deque() for cam in cam_mods}
        pending_lidar: deque[LidarFrame] = deque()

        def _emit_lidar(lf: LidarFrame) -> SyncedFrame:
            frame = SyncedFrame(timestamp_s=lf.timestamp_s, lidar=lf)
            for cam in cam_mods:
                buf = cam_buffers[cam]
                best_dt = float("inf")
                best_item: tuple[float, bytes] | None = None
                for ct, cbytes in buf:
                    dt = ct - lf.timestamp_s
                    if abs(dt) < abs(best_dt):
                        best_dt = dt
                        best_item = (ct, cbytes)
                if best_item is not None and abs(best_dt) <= max_sync_diff_s:
                    img_arr = np.asarray(Image.open(io.BytesIO(best_item[1])))
                    setattr(
                        frame,
                        cam,
                        ImageFrame(
                            timestamp_s=best_item[0],
                            image=img_arr,
                            camera_name=cam,
                            intrinsics=intrinsics.get(cam),
                            sync_delta_s=best_dt,
                        ),
                    )
                # Prune images older than lf.timestamp_s - 2 * max_sync_diff_s
                cutoff = lf.timestamp_s - 2.0 * max_sync_diff_s
                while buf and buf[0][0] < cutoff:
                    buf.popleft()

            # Compare the LiDAR stamp with the middle of each sweep, on the LiDAR clock
            if radar_arc is not None and radar_mid.size:
                r_idx = int(np.argmin(np.abs(radar_mid - lf.timestamp_s)))
                if abs(radar_mid[r_idx] - lf.timestamp_s) <= max_sync_diff_s:
                    frame.radar = radar_arc[r_idx]
                    frame.radar_sync_delta_s = float(radar_mid[r_idx] - lf.timestamp_s)
            return frame

        try:
            with AnyReader([bag]) as reader:
                t0_ns = int(reader.start_time) + int(start_offset_s * 1e9)
                t1_ns = None if duration_s is None else t0_ns + int(duration_s * 1e9)
                # Read slightly beyond window boundaries for boundary nearest-neighbor matching
                pad_ns = int(max(max_sync_diff_s, 0.25) * 1e9)
                read_start = max(int(reader.start_time), t0_ns - pad_ns)
                read_stop = None if t1_ns is None else t1_ns + pad_ns

                conns = [c for c in reader.connections if c.topic in wanted_topics]
                lidar_idx = 0
                flush_margin = max(max_sync_diff_s, 0.1) + 0.05

                for conn, ts_ns, raw in reader.messages(
                    connections=conns, start=read_start, stop=read_stop
                ):
                    msg = reader.deserialize(raw, conn.msgtype)
                    t = header_stamp_sec(msg, ts_ns)
                    if conn.topic in topic_to_cam:
                        cam = topic_to_cam[conn.topic]
                        cam_buffers[cam].append((t, bytes(msg.data)))
                    elif conn.topic == TOPIC_MAP["lidar"]:
                        in_window = ts_ns >= t0_ns and (t1_ns is None or ts_ns <= t1_ns)
                        if in_window:
                            if lidar_idx % max(1, int(stride)) == 0:
                                xyz, intensity, rel_t = decode_pointcloud2(msg)
                                offsets = decode_point_offsets_s(msg)
                                pending_lidar.append(LidarFrame(t, xyz, intensity, rel_t, offsets))
                            lidar_idx += 1

                    # Flush LiDAR frames whose lookahead window has elapsed
                    while pending_lidar and (t - pending_lidar[0].timestamp_s) >= flush_margin:
                        yield _emit_lidar(pending_lidar.popleft())

                while pending_lidar:
                    yield _emit_lidar(pending_lidar.popleft())
        finally:
            if radar_arc is not None:
                radar_arc.close()
