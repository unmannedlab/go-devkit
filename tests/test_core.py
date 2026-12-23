"""Tests for registry, calibration TF graph, ontology, geometry, and trajectory edge cases."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from go_devkit import (
    Calibration,
    Ontology,
    Trajectory,
    deskew_radar_to_lidar,
    get_annotation,
    get_sequence,
    invert_se3,
    list_annotations,
    list_sequences,
    polar_to_cartesian_bev,
    project_points_to_camera,
)
from go_devkit.download import TASK_PRESETS
from go_devkit.io.radar import RadarScan
from go_devkit.io.trajectory import build_rtk_gt_trajectory


def test_registry_sequences_and_annotations() -> None:
    seqs = list_sequences()
    assert len(seqs) == 17
    assert len(list_sequences(campaign="2024")) == 6
    assert len(list_sequences(campaign="2025")) == 11
    assert len(list_sequences(campaign="2025", clean_only=True)) == 5
    # odom-clean / radar-clean must match clean_winter_full track (6 Jan 24 runs)
    assert len(TASK_PRESETS["odom-clean"]["sequences"]) == 6
    assert len(TASK_PRESETS["radar-clean"]["sequences"]) == 6

    s = get_sequence("2025-01-23-11-44-47.bag")
    assert s.name == "2025-01-23-11-44-47"
    assert s.radar_sync_csv_path is not None and s.radar_sync_csv_path.is_file()
    assert "radar_timestamp_drift" in s.known_issues

    anns = {a.key for a in list_annotations()}
    assert {"rgb_segmentation", "rgb_caption", "lwir_segmentation", "lwir_segmentation_refined"} <= anns
    refined = get_annotation("lwir_segmentation_refined")
    assert "annotations_v2/go_lwir_segmentation_refined.zip" in refined.url


def test_calibration_tf_graph_2024_and_2025() -> None:
    c24 = Calibration.for_sequence("tamu_full_stack_morning_run_1_2024-04-24-08-30-42")
    c25 = Calibration.for_sequence("2025-01-24-09-44-24_newcal")
    assert c24.campaign == "2024"
    assert c25.campaign == "2025"

    assert not np.allclose(c24.T_lidar_radar[:3, 3], c25.T_lidar_radar[:3, 3])

    T_lwir_lidar = c25.get_transform("lester/lwir_front_link", "lester/ouster_center_link")
    T_lidar_lwir = c25.get_transform("lester/ouster_center_link", "lester/lwir_front_link")
    assert np.allclose(T_lwir_lidar @ T_lidar_lwir, np.eye(4), atol=1e-5)
    assert np.allclose(invert_se3(T_lwir_lidar), T_lidar_lwir, atol=1e-5)

    t_rows = c25.radar_row_timestamps(1737700000.0)
    assert t_rows.shape == (400,)
    assert math.isclose(t_rows[-1] - t_rows[0], 0.25, abs_tol=1e-6)
    assert math.isclose(
        t_rows[0] - 1737700000.0, c25.radar_specs.oxford_png_sweep_start_offset_s, abs_tol=1e-5
    )


def test_ontology_remapping_and_colorize() -> None:
    ont = Ontology.load()
    assert ont.num_classes == 23
    assert ont.get("snow").id == 22

    raw_mask = np.array([[0, 1, 3, 37], [7, 12, 33, 35]], dtype=np.int64)
    cont = ont.raw_to_contiguous(raw_mask)
    assert cont.tolist() == [[0, 1, 2, 22], [6, 10, 18, 20]]

    trav = ont.to_traversability(cont)
    assert trav[0, 1] == 1
    assert trav[0, 3] == 2
    assert trav[1, 0] == 4
    assert trav[1, 1] == 3

    rellis = ont.to_rellis3d(cont)
    assert rellis[0, 1] == 1
    assert rellis[0, 3] == 0

    rgb = ont.colorize(cont)
    assert rgb.shape == (2, 4, 3) and rgb.dtype == np.uint8


def test_rtk_gt_scipy_euler_and_trajectory_bounds(tmp_path: Path) -> None:
    calib = Calibration.from_campaign("2025")
    # Single fix AND multi-fix must both succeed under SciPy >= 1.18
    t1, ref1 = build_rtk_gt_trajectory(
        np.array([1000.0]), np.array([30.61]), np.array([-96.34]), np.array([100.0]), calib
    )
    assert len(t1) == 1 and ref1[0] == 30.61

    ts = np.linspace(1000.0, 1010.0, 11)
    lats = 30.61 + np.linspace(0.0, 0.001, 11)
    lons = np.full(11, -96.34)
    alts = np.full(11, 100.0)
    traj, ref = build_rtk_gt_trajectory(ts, lats, lons, alts, calib)
    assert len(traj) == 11
    assert traj.ref_lla == ref

    # strict_bounds rejects out-of-support queries
    try:
        traj.interpolate(np.array([traj.t_max + 5.0]), strict_bounds=True)
        raise AssertionError("Expected ValueError for out-of-bounds query")
    except ValueError:
        pass

    # TUM and NPZ round-trip preserve ref_lla without pickle
    tum_p = traj.to_tum(tmp_path / "rtk.txt")
    t_tum = Trajectory.from_tum(tum_p)
    assert t_tum.ref_lla is not None and np.allclose(t_tum.ref_lla, ref, atol=1e-4)

    npz_p = traj.to_npz(tmp_path / "rtk.npz")
    t_npz = Trajectory.from_npz(npz_p)
    assert t_npz.ref_lla is not None and np.allclose(t_npz.ref_lla, ref, atol=1e-6)


def test_projection_and_radar_deskew_with_valid_mask() -> None:
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    pts = np.array([[0.0, 0.0, 10.0], [1.0, 0.0, 10.0], [0.0, 0.0, -5.0]])
    uv, depths, mask = project_points_to_camera(pts, np.eye(4), K, (480, 640))
    assert mask.tolist() == [True, True, False]
    assert np.allclose(uv[0], [320.0, 240.0])
    assert np.allclose(depths, [10.0, 10.0])

    calib = Calibration.from_campaign("2025")
    polar = np.zeros((400, 200), dtype=np.float32)
    polar[:, 50] = 200.0
    az = np.linspace(0.0, 2.0 * np.pi, 400, endpoint=False)
    valid = np.ones(400, dtype=bool)
    valid[200:] = False  # Half sweep dropped
    scan = RadarScan(
        timestamp_s=100.5,
        duration_s=0.25,
        polar=polar,
        azimuths_rad=az,
        range_res_m=0.1,
        valid_azimuths=valid,
    )

    bev = polar_to_cartesian_bev(polar, az, 0.1, resolution_m=0.2, size_px=100, valid_azimuths=valid)
    assert bev.shape == (100, 100)
    assert bev.max() > 100.0
    # Missing half-plane sector must be masked to 0 (no smeared returns)
    assert float(bev[:, 55:].max()) == 0.0

    ts = np.linspace(99.0, 102.0, 31)
    poses = np.repeat(np.eye(4)[None, :, :], len(ts), axis=0)
    poses[:, 0, 3] = (ts - 99.0) * 5.0
    traj = Trajectory(timestamps=ts, poses=poses)
    pts_lidar, inten = deskew_radar_to_lidar(
        scan, traj, calib, intensity_threshold=100.0, min_range_m=1.0, max_range_m=20.0
    )
    assert pts_lidar.shape[0] == 200  # Only valid azimuths extracted
    assert inten.min() >= 100.0
