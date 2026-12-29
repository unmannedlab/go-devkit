"""Export synced Navtech radar sweeps into Oxford Radar RobotCar directory layout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm

from go_devkit.export._staging import staged_export
from go_devkit.io.bag import GOSequence


def export_oxford_radar_sequence(
    seq: GOSequence,
    out_dir: str | Path,
    *,
    stride: int = 1,
    max_scans: int | None = None,
    include_gt: bool = True,
    clock: str = "radar",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export re-stamped Oxford `400x6011` polar PNGs, `radar.timestamps`, and optional GT poses.

    Args:
        clock:
          - 'radar' (default): Matches GO synced radar archive convention (filenames are synced
            radar sweep-end timestamps; apply `calib.radar_specs.oxford_png_sweep_start_offset_s`
            to convert to LiDAR clock).
          - 'lidar': Shifts both PNG filenames and 8-byte uint64 row timestamps directly into
            the LiDAR clock (`scan.row_timestamps_lidar(calib)`), directly aligned with
            `gt/rtk_lidar_gt_tum.txt`.
    """
    clock_l = clock.lower()
    if clock_l not in ("radar", "lidar"):
        raise ValueError(f"clock must be 'radar' or 'lidar', got '{clock}'.")

    inputs = [seq.bag_path] if seq.bag_path is not None else []
    if seq.radar_path is not None:
        inputs.append(seq.radar_path)
        if seq.radar_path.is_dir():
            # The reader can consult either sidecar, even if it does not yet exist.
            inputs.append(seq.radar_path.parent / "metadata.json")
    with (
        staged_export(
            Path(out_dir),
            layout="oxford",
            inputs=inputs,
            overwrite=overwrite,
        ) as out,
        seq.open_radar(apply_sync=True) as arc,
    ):
        gt = None
        if include_gt and seq.bag_path is not None and seq.bag_path.is_file():
            gt = seq.load_rtk_gt_trajectory()

        radar_dir = out / "radar"
        radar_dir.mkdir(parents=True, exist_ok=True)

        timestamps_lines: list[str] = []
        durations_us: dict[str, int] = {}
        exported = 0
        measured = True
        specs = seq.calib.radar_specs

        total = min(len(arc), max_scans) if max_scans else len(arc)
        for scan in tqdm(
            arc.iter_scans(stride=stride), total=total, desc=f"Oxford export ({seq.meta.name})"
        ):
            if max_scans is not None and exported >= max_scans:
                break
            n_az, n_bins = scan.polar.shape
            measured &= scan.row_times_s is not None
            img = np.zeros((n_az, specs.oxford_header_cols + n_bins), dtype=np.uint8)

            if clock_l == "lidar":
                row_ts_s = scan.row_timestamps_lidar(seq.calib)
                row_ts_us = np.round(row_ts_s * 1e6).astype("<u8")
                file_stamp_us = int(row_ts_us[-1])
            elif scan.row_times_s is not None:
                row_ts_s = scan.row_timestamps_lidar(seq.calib) - specs.raw_fftdata_header_offset_s
                row_ts_us = np.round(row_ts_s * 1e6).astype("<u8")
                file_stamp_us = int(row_ts_us[-1])
            else:
                # An Oxford export can itself be a LiDAR-clock input.
                end_s = scan.timestamp_s
                if scan.in_lidar_clock:
                    end_s -= specs.raw_fftdata_header_offset_s
                file_stamp_us = round(end_s * 1e6)
                row_ts_us = np.round(
                    file_stamp_us
                    - specs.sweep_duration_s * 1e6
                    + np.linspace(0.0, specs.sweep_duration_s * 1e6, n_az)
                ).astype("<u8")

            img[:, :8] = np.frombuffer(row_ts_us.tobytes(), dtype=np.uint8).reshape(n_az, 8)
            if scan.row_times_s is not None:
                # A sweep with lost packets spans less or more than the nominal 0.25 s.
                durations_us[str(file_stamp_us)] = int(row_ts_us.max()) - int(row_ts_us.min())

            # Invert ROS CCW convention back to raw Navtech CW encoder ticks
            az_raw = (
                (-scan.azimuths_rad) % (2.0 * np.pi)
                if specs.azimuth_convention.lower() == "cw"
                else scan.azimuths_rad
            )
            ticks = (
                np.round((az_raw / (2.0 * np.pi)) * specs.encoder_size).astype("<u2")
                % specs.encoder_size
            )
            img[:, 8:10] = np.frombuffer(ticks.tobytes(), dtype=np.uint8).reshape(n_az, 2)

            # Preserve exact per-azimuth valid flag (column 10: 255 = valid, 0 = missing packet)
            valid_az = (
                scan.valid_azimuths
                if scan.valid_azimuths is not None
                else np.ones(n_az, dtype=bool)
            )
            img[:, 10] = np.where(valid_az, 255, 0).astype(np.uint8)
            img[:, specs.oxford_header_cols :] = np.clip(np.round(scan.polar), 0, 255).astype(
                np.uint8
            )

            Image.fromarray(img, mode="L").save(
                radar_dir / f"{file_stamp_us}.png", compress_level=1
            )
            timestamps_lines.append(f"{file_stamp_us} 1\n")
            exported += 1

        (out / "radar.timestamps").write_text("".join(timestamps_lines), encoding="utf-8")

        gt_written = False
        ref_lla = None
        if gt is not None:
            gt_traj, ref_lla = gt
            gt_dir = out / "gt"
            gt_dir.mkdir(parents=True, exist_ok=True)
            gt_traj.to_tum(gt_dir / "rtk_lidar_gt_tum.txt")
            gt_written = True

        meta = {
            "sequence": seq.meta.name,
            "campaign": seq.meta.campaign,
            "known_issues": list(seq.meta.known_issues),
            "clock": clock_l,
            "lidar_offset_already_applied": clock_l == "lidar",
            "exported_scans": exported,
            # Tells RadarArchive to trust the per-row stamps in PNG columns 0-7
            "row_times": "measured" if measured and exported else "nominal",
            # First to last row of each image, so that sweep midpoints need no image decoding
            "sweep_duration_us": durations_us if measured and exported else {},
            "gt_exported": gt_written,
            "ref_lla": list(ref_lla) if ref_lla is not None else None,
            "calibration": seq.calib.summary_dict(),
        }
        (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta
