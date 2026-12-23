"""Export ROS 1 `.bag` sequences to Foxglove-compatible MCAP with full PointCloud, Image, TF, and RTK GPS."""

from __future__ import annotations

import base64
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from go_devkit.geometry import T_FLU_FROM_OPTICAL
from go_devkit.io.bag import (
    CAMERA_FRAME_MAP,
    GOSequence,
    TOPIC_MAP,
    decode_pointcloud2,
    header_stamp_ns,
)


def _ns_to_foxglove_ts(ts_ns: int) -> dict[str, int]:
    return {"sec": int(ts_ns // 1_000_000_000), "nsec": int(ts_ns % 1_000_000_000)}


def _build_foxglove_frame_transforms(seq: GOSequence, ts_ns: int) -> dict[str, Any]:
    """Build standard `foxglove.FrameTransforms` message containing all calibrated static TFs."""
    ts = _ns_to_foxglove_ts(ts_ns)
    transforms: list[dict[str, Any]] = []

    for tf in seq.calib.raw.get("tf_static_from_bags", []):
        tr = tf["translation_xyz_m"]
        q = tf["quaternion_xyzw"]
        transforms.append(
            {
                "timestamp": ts,
                "parent_frame_id": str(tf["parent"]).lstrip("/"),
                "child_frame_id": str(tf["child"]).lstrip("/"),
                "translation": {"x": float(tr[0]), "y": float(tr[1]), "z": float(tr[2])},
                "rotation": {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])},
            }
        )

    # Inject calibrated LiDAR <-> Radar and LiDAR <-> RTK GPS transforms
    rad_tf = seq.calib.raw["radar"]["T_lidar_radar"]
    r_tr = rad_tf["translation_xyz_m"]
    r_q = rad_tf["quaternion_xyzw"]
    transforms.append(
        {
            "timestamp": ts,
            "parent_frame_id": seq.calib.reference_frame,
            "child_frame_id": str(seq.calib.raw["radar"].get("frame_id", "navtech")).lstrip("/"),
            "translation": {"x": float(r_tr[0]), "y": float(r_tr[1]), "z": float(r_tr[2])},
            "rotation": {
                "x": float(r_q[0]),
                "y": float(r_q[1]),
                "z": float(r_q[2]),
                "w": float(r_q[3]),
            },
        }
    )

    gps_xyz = seq.calib.rtk_gps.lever_arm_in_lidar_xyz_m
    transforms.append(
        {
            "timestamp": ts,
            "parent_frame_id": seq.calib.reference_frame,
            "child_frame_id": "lester/rtk_gps_link",
            "translation": {"x": float(gps_xyz[0]), "y": float(gps_xyz[1]), "z": float(gps_xyz[2])},
            "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        }
    )

    # Add standard optical RDF frames as children of FLU camera *_link frames
    q_opt = Rotation.from_matrix(T_FLU_FROM_OPTICAL[:3, :3]).as_quat()
    for cam_link in CAMERA_FRAME_MAP.values():
        transforms.append(
            {
                "timestamp": ts,
                "parent_frame_id": cam_link,
                "child_frame_id": f"{cam_link}_optical_frame",
                "translation": {"x": 0.0, "y": 0.0, "z": 0.0},
                "rotation": {
                    "x": float(q_opt[0]),
                    "y": float(q_opt[1]),
                    "z": float(q_opt[2]),
                    "w": float(q_opt[3]),
                },
            }
        )
    return {"transforms": transforms}


def export_patched_mcap(
    seq: GOSequence,
    out_mcap: str | Path,
    *,
    start_offset_s: float = 0.0,
    duration_s: float | None = None,
    include_topics: list[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export a sequence to a Foxglove-compatible MCAP using standard `foxglove.*` JSON schemas.

    Writes full renderable payloads:
      - `/tf_static` (`foxglove.FrameTransforms`) with calibrated Radar & RTK GPS extrinsics
      - `/lester/fix` (`foxglove.LocationFix`) time-corrected in integer nanoseconds
      - `/lester/lidar_points` (`foxglove.PointCloud`) with binary float32 XYZI points
      - `/lester/stereo_left/image_rect_color/compressed` & `/lester/lwir_front/image_rect/compressed`
        (`foxglove.CompressedImage`)
      - Embedded MCAP metadata record with full campaign calibration JSON.

    Stages writes to a temporary sibling file and atomically replaces `out_mcap`.
    Requires `pip install 'great-outdoors-devkit[mcap]'`.
    """
    try:
        from mcap.writer import Writer as McapWriter
    except ImportError as exc:
        raise ImportError(
            "MCAP export requires `mcap`. Install with: `pip install 'great-outdoors-devkit[mcap]'`"
        ) from exc
    try:
        from rosbags.highlevel import AnyReader
    except ImportError as exc:
        raise ImportError(
            "MCAP export requires `rosbags`. Install with: `pip install 'great-outdoors-devkit[mcap]'`"
        ) from exc

    bag = seq.require_bag().resolve()
    out_path = Path(out_mcap).resolve()
    if out_path == bag:
        raise ValueError(f"Output MCAP path '{out_path}' must not equal input bag '{bag}'.")
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output MCAP '{out_path}' already exists. Pass `overwrite=True` to overwrite."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cam_topics = {
        TOPIC_MAP["rgb_left"]: ("rgb_left", f"{CAMERA_FRAME_MAP['rgb_left']}_optical_frame"),
        TOPIC_MAP["rgb_right"]: ("rgb_right", f"{CAMERA_FRAME_MAP['rgb_right']}_optical_frame"),
        TOPIC_MAP["rgb_rear"]: ("rgb_rear", f"{CAMERA_FRAME_MAP['rgb_rear']}_optical_frame"),
        TOPIC_MAP["lwir"]: ("lwir", f"{CAMERA_FRAME_MAP['lwir']}_optical_frame"),
    }
    default_topics = {
        TOPIC_MAP["gps"],
        TOPIC_MAP["lidar"],
        TOPIC_MAP["rgb_left"],
        TOPIC_MAP["lwir"],
    }
    wanted = set(include_topics) if include_topics else default_topics

    gps_dt_ns = int(round(seq.calib.rtk_gps.time_offset_s * 1_000_000_000))
    counts: dict[str, int] = {}

    fd, tmp_name = tempfile.mkstemp(dir=out_path.parent, prefix=f".{out_path.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        with tmp_path.open("wb") as fh:
            writer = McapWriter(fh)
            writer.start(profile="foxglove", library="great-outdoors-devkit")

            writer.add_metadata(
                name="go_devkit_calibration",
                data={
                    "sequence": seq.meta.name,
                    "campaign": seq.meta.campaign,
                    "season": seq.meta.season,
                    "known_issues": json.dumps(list(seq.meta.known_issues)),
                    "calibration_json": json.dumps(seq.calib.summary_dict()),
                },
            )

            # Register standard Foxglove JSON schemas
            tf_schema_id = writer.register_schema(
                name="foxglove.FrameTransforms",
                encoding="jsonschema",
                data=json.dumps({"type": "object", "properties": {"transforms": {"type": "array"}}}).encode("utf-8"),
            )
            tf_chan_id = writer.register_channel(
                topic="/tf_static", message_encoding="json", schema_id=tf_schema_id
            )

            gps_schema_id = writer.register_schema(
                name="foxglove.LocationFix",
                encoding="jsonschema",
                data=json.dumps(
                    {
                        "type": "object",
                        "properties": {
                            "timestamp": {"type": "object"},
                            "frame_id": {"type": "string"},
                            "latitude": {"type": "number"},
                            "longitude": {"type": "number"},
                            "altitude": {"type": "number"},
                            "position_covariance": {"type": "array", "items": {"type": "number"}},
                            "position_covariance_type": {"type": "integer"},
                        },
                        "required": [
                            "timestamp",
                            "frame_id",
                            "latitude",
                            "longitude",
                            "altitude",
                            "position_covariance",
                            "position_covariance_type",
                        ],
                    }
                ).encode("utf-8"),
            )
            gps_chan_id = writer.register_channel(
                topic=TOPIC_MAP["gps"], message_encoding="json", schema_id=gps_schema_id
            )

            pc_schema_id = writer.register_schema(
                name="foxglove.PointCloud",
                encoding="jsonschema",
                data=json.dumps(
                    {
                        "type": "object",
                        "properties": {
                            "timestamp": {"type": "object"},
                            "frame_id": {"type": "string"},
                            "pose": {"type": "object"},
                            "point_stride": {"type": "integer"},
                            "fields": {"type": "array"},
                            "data": {"type": "string", "contentEncoding": "base64"},
                        },
                    }
                ).encode("utf-8"),
            )
            pc_chan_id = writer.register_channel(
                topic=TOPIC_MAP["lidar"], message_encoding="json", schema_id=pc_schema_id
            )

            img_schema_id = writer.register_schema(
                name="foxglove.CompressedImage",
                encoding="jsonschema",
                data=json.dumps(
                    {
                        "type": "object",
                        "properties": {
                            "timestamp": {"type": "object"},
                            "frame_id": {"type": "string"},
                            "data": {"type": "string", "contentEncoding": "base64"},
                            "format": {"type": "string"},
                        },
                    }
                ).encode("utf-8"),
            )
            cam_chan_ids: dict[str, int] = {}

            with AnyReader([bag]) as reader:
                t0_ns = int(reader.start_time) + int(round(start_offset_s * 1_000_000_000))
                t1_ns = None if duration_s is None else t0_ns + int(round(duration_s * 1_000_000_000))

                # Write calibrated static FrameTransforms at recording start
                tf_msg = _build_foxglove_frame_transforms(seq, t0_ns)
                writer.add_message(
                    channel_id=tf_chan_id,
                    log_time=t0_ns,
                    publish_time=t0_ns,
                    data=json.dumps(tf_msg).encode("utf-8"),
                )
                counts["/tf_static"] = 1

                identity_pose = {
                    "position": {"x": 0.0, "y": 0.0, "z": 0.0},
                    "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                }
                pc_fields = [
                    {"name": "x", "offset": 0, "type": 7},
                    {"name": "y", "offset": 4, "type": 7},
                    {"name": "z", "offset": 8, "type": 7},
                    {"name": "intensity", "offset": 12, "type": 7},
                ]

                conns = [c for c in reader.connections if c.topic in wanted]
                for conn, ts_ns, raw in tqdm(
                    reader.messages(connections=conns, start=t0_ns, stop=t1_ns),
                    desc=f"Exporting MCAP ({seq.meta.name})",
                ):
                    msg = reader.deserialize(raw, conn.msgtype)
                    pub_ns = header_stamp_ns(msg, ts_ns)

                    if conn.topic == TOPIC_MAP["gps"]:
                        status_obj = getattr(msg, "status", None)
                        if status_obj is not None and int(getattr(status_obj, "status", 0)) < 0:
                            continue
                        lat, lon, alt = float(msg.latitude), float(msg.longitude), float(msg.altitude)
                        if not (np.isfinite(lat) and np.isfinite(lon) and np.isfinite(alt)):
                            continue
                        cov_raw = np.asarray(
                            getattr(msg, "position_covariance", [0.0] * 9), dtype=np.float64
                        ).ravel()
                        cov9 = (
                            [float(x) if np.isfinite(x) else 0.0 for x in cov_raw[:9]]
                            if cov_raw.size >= 9
                            else [0.0] * 9
                        )
                        cov_type = int(getattr(msg, "position_covariance_type", 0))
                        corr_ns = pub_ns + gps_dt_ns
                        payload = {
                            "timestamp": _ns_to_foxglove_ts(corr_ns),
                            "frame_id": "lester/rtk_gps_link",
                            "latitude": lat,
                            "longitude": lon,
                            "altitude": alt,
                            "position_covariance": cov9,
                            "position_covariance_type": cov_type,
                        }
                        writer.add_message(
                            channel_id=gps_chan_id,
                            log_time=corr_ns,
                            publish_time=corr_ns,
                            data=json.dumps(payload).encode("utf-8"),
                        )
                    elif conn.topic == TOPIC_MAP["lidar"]:
                        xyz, intensity, _ = decode_pointcloud2(msg)
                        xyz_f32 = xyz.astype("<f4")
                        inten_f32 = (
                            intensity.astype("<f4").reshape(-1, 1)
                            if intensity is not None and intensity.size == xyz.shape[0]
                            else np.zeros((xyz.shape[0], 1), dtype="<f4")
                        )
                        xyzi_bytes = np.ascontiguousarray(np.hstack((xyz_f32, inten_f32))).tobytes()
                        payload = {
                            "timestamp": _ns_to_foxglove_ts(pub_ns),
                            "frame_id": seq.calib.reference_frame,
                            "pose": identity_pose,
                            "point_stride": 16,
                            "fields": pc_fields,
                            "data": base64.b64encode(xyzi_bytes).decode("ascii"),
                        }
                        writer.add_message(
                            channel_id=pc_chan_id,
                            log_time=pub_ns,
                            publish_time=pub_ns,
                            data=json.dumps(payload).encode("utf-8"),
                        )
                    elif conn.topic in cam_topics:
                        if conn.topic not in cam_chan_ids:
                            cam_chan_ids[conn.topic] = writer.register_channel(
                                topic=conn.topic,
                                message_encoding="json",
                                schema_id=img_schema_id,
                            )
                        _, frame_id = cam_topics[conn.topic]
                        fmt_str = str(getattr(msg, "format", "jpeg")).lower()
                        fmt_clean = "png" if "png" in fmt_str else "jpeg"
                        payload = {
                            "timestamp": _ns_to_foxglove_ts(pub_ns),
                            "frame_id": frame_id,
                            "data": base64.b64encode(bytes(msg.data)).decode("ascii"),
                            "format": fmt_clean,
                        }
                        writer.add_message(
                            channel_id=cam_chan_ids[conn.topic],
                            log_time=pub_ns,
                            publish_time=pub_ns,
                            data=json.dumps(payload).encode("utf-8"),
                        )
                    else:
                        continue
                    counts[conn.topic] = counts.get(conn.topic, 0) + 1

            writer.finish()

        os.replace(tmp_path, out_path)
        return {
            "sequence": seq.meta.name,
            "output_mcap": str(out_path),
            "message_counts": counts,
        }
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
