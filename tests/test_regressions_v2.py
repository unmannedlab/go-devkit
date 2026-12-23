"""Targeted regression tests verifying fixes for all second-pass Codex audit findings."""

from __future__ import annotations

import json
import math
import os
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from go_devkit import Calibration, GOSequence, RadarArchive, Trajectory
from go_devkit.agent import install_agent_skills
from go_devkit.download import _looks_like_html_error, _validate_file_magic, extract_zip
from go_devkit.eval import (
    build_benchmark_report,
    evaluate_captions,
    evaluate_odometry,
    evaluate_place_recognition,
    evaluate_segmentation_dirs,
    validate_report,
)
from go_devkit.export import export_oxford_radar_sequence
from go_devkit.geometry import T_FLU_FROM_OPTICAL, T_OPTICAL_FROM_FLU

_WS_ROOT = Path(__file__).resolve().parents[2]
REAL_RAW_RADAR = Path(
    os.environ.get(
        "GO_TEST_RAW_RADAR",
        str(_WS_ROOT / "scripts/polar_oxford_form_archives/2025-01-23-12-37-23.bag.tar.gz"),
    )
)


def test_optical_frame_transforms() -> None:
    assert np.allclose(T_OPTICAL_FROM_FLU @ T_FLU_FROM_OPTICAL, np.eye(4))
    assert math.isclose(float(np.linalg.det(T_OPTICAL_FROM_FLU[:3, :3])), 1.0, abs_tol=1e-9)
    # +X forward in FLU -> +Z forward in RDF optical
    p_opt = T_OPTICAL_FROM_FLU @ np.array([1.0, 0.0, 0.0, 1.0])
    assert np.allclose(p_opt[:3], [0.0, 0.0, 1.0])


def test_download_magic_html_and_zip_limits(tmp_path: Path) -> None:
    html_bag = tmp_path / "fake.bag"
    html_bag.write_bytes(b"<!DOCTYPE html><html>quota exceeded</html>")
    assert _looks_like_html_error(html_bag)
    try:
        _validate_file_magic(html_bag)
        raise AssertionError("Expected ValueError for HTML disguised as .bag")
    except ValueError:
        pass

    z_path = tmp_path / "many.zip"
    with zipfile.ZipFile(z_path, "w") as zf:
        for i in range(5):
            zf.writestr(f"f{i}.txt", "ok")
    try:
        extract_zip(z_path, tmp_path / "out", max_members=3)
        raise AssertionError("Expected RuntimeError when member count exceeds limit")
    except RuntimeError:
        pass


def test_odometry_stationary_exploit_postgap_and_strict_timestamps() -> None:
    # 95 stationary timestamps + 5 moving timestamps covering 1000 m
    ts = np.arange(100, dtype=np.float64)
    gt_poses = np.repeat(np.eye(4)[None, :, :], 100, axis=0)
    gt_poses[95:, 0, 3] = np.linspace(200.0, 1000.0, 5)
    gt = Trajectory(timestamps=ts, poses=gt_poses)

    # Exploit: submit only the 95 stationary timestamps (95% pose count, 0% path length!)
    est_stat = Trajectory(timestamps=ts[:95], poses=gt_poses[:95])
    try:
        evaluate_odometry(est_stat, gt, strict=True)
        raise AssertionError("Stationary 0m-length prefix must fail strict odometry eval")
    except ValueError:
        pass

    # Caller-supplied exclude_windows must NOT be submittable unless official_exclusions=True
    res_ex = evaluate_odometry(
        Trajectory(timestamps=ts[:2], poses=gt_poses[:2]),
        gt,
        exclude_windows=[(2.0, 100.0)],
        official_exclusions=False,
        strict=True,
    )
    assert res_ex["submittable"] is False

    # Exact post-gap timestamp [0, 1, 4] with max_gap_s=2 must retain all 3 poses
    ts_gap = np.array([0.0, 1.0, 4.0])
    p_gap = np.repeat(np.eye(4)[None, :, :], 3, axis=0)
    p_gap[:, 0, 3] = [0.0, 1.0, 2.0]
    t_gap = Trajectory(timestamps=ts_gap, poses=p_gap)
    res_gap = evaluate_odometry(t_gap, t_gap, max_gap_s=2.0, strict=False)
    assert res_gap["num_poses"] == 3

    # Strict Trajectory rejects duplicate or out-of-order timestamps
    try:
        Trajectory(timestamps=np.array([0.0, 2.0, 1.0]), poses=p_gap, strict=True)
        raise AssertionError("Expected ValueError for unsorted timestamps in strict mode")
    except ValueError:
        pass


def test_submission_validator_rejects_booleans_and_contradictions(tmp_path: Path) -> None:
    bad = tmp_path / "fabricated.json"
    bad.write_text(
        json.dumps(
            {
                "dataset": "Wrong Dataset",
                "devkit_version": "0.1.0",
                "task": "semantic_segmentation",
                "method_name": "cheat",
                "timestamp_utc": "2026-12-23T00:00:00+00:00",
                "submittable": True,
                "provenance": {},
                "results": {
                    "task": "odometry",
                    "strict": False,
                    "submittable": False,
                    "missing_predictions": "oops",
                    "metrics": {"mIoU": True, "total_evaluated_pixels": 0},
                },
            }
        ),
        encoding="utf-8",
    )
    ok, errs = validate_report(bad, require_submittable=True)
    assert not ok
    assert len(errs) >= 5


def test_segmentation_all_invalid_gt_and_short_caption_bleu(tmp_path: Path) -> None:
    gt_dir = tmp_path / "gt"
    pr_dir = tmp_path / "pr"
    gt_dir.mkdir()
    pr_dir.mkdir()
    Image.fromarray(np.full((4, 4), 255, dtype=np.uint8), mode="L").save(gt_dir / "a.png")
    Image.fromarray(np.ones((4, 4), dtype=np.uint8), mode="L").save(pr_dir / "a.png")
    try:
        evaluate_segmentation_dirs(pr_dir, gt_dir, strict=True)
        raise AssertionError("Expected ValueError for all-255 invalid GT mask")
    except ValueError:
        pass

    # Perfect 1- and 2-token captions must score 1.0 on sentence_BLEU-4
    cap = evaluate_captions({"1": "snow", "2": "muddy trail"}, {"1": "snow", "2": "muddy trail"})
    assert math.isclose(cap["metrics"]["sentence_BLEU-4"], 1.0, abs_tol=1e-6)


def test_place_recognition_numpy_rows_and_self_match_guard() -> None:
    db = np.column_stack((np.linspace(0, 50, 6), np.zeros(6), np.zeros(6)))
    # Identical query & db with same_sequence_exclude_frames=0 must be rejected
    try:
        evaluate_place_recognition(
            db, db, np.array([[0], [1], [2], [3], [4], [5]]), np.ones((6, 1)), radius_m=5.0
        )
        raise AssertionError("Expected ValueError for trivial self-retrieval")
    except ValueError:
        pass

    q = db[:3] + np.array([1.0, 0.0, 0.0])
    # NumPy arrays for retrieved_indices/scores must not raise ambiguous truth ValueError
    res = evaluate_place_recognition(
        q,
        db,
        np.array([[0, 1], [1, 2], [2, 3]]),
        np.array([[0.9, 0.4], [0.8, 0.3], [0.7, 0.2]]),
        radius_m=5.0,
        ks=(1, 2),
        strict=True,
    )
    assert res["submittable"] is True and res["metrics"]["AP"] == 1.0


def test_oxford_lidar_clock_roundtrip_and_installer_no_overwrite(tmp_path: Path) -> None:
    # Installer defaults to overwrite=False and preserves user edits
    ws = tmp_path / "ws"
    ws.mkdir()
    install_agent_skills(target="workspace", dest_root=ws, include_plugin=False, include_agents_md=True)
    agents_md = ws / "AGENTS.md"
    agents_md.write_text("# custom user rules\n", encoding="utf-8")
    install_agent_skills(target="workspace", dest_root=ws, include_plugin=False, include_agents_md=True)
    assert agents_md.read_text(encoding="utf-8") == "# custom user rules\n"

    # LiDAR-clock Oxford export round-trips cleanly without double-applying dt offset
    if REAL_RAW_RADAR.is_file():
        seq = GOSequence("2025-01-23-12-37-23", radar_path=REAL_RAW_RADAR)
        with seq.open_radar(apply_sync=True) as orig_arc:
            expected_row_ts = orig_arc[0].row_timestamps_lidar(seq.calib)

        out_dir = tmp_path / "oxford_lidar_clock"
        meta = export_oxford_radar_sequence(
            seq, out_dir, max_scans=2, include_gt=False, clock="lidar"
        )
        assert meta["clock"] == "lidar"
        assert "known_issues" in meta

        with RadarArchive(out_dir / "radar", sequence="2025-01-23-12-37-23") as re_arc:
            assert re_arc.clock == "lidar"
            re_row_ts = re_arc[0].row_timestamps_lidar(seq.calib)
            assert np.allclose(re_row_ts, expected_row_ts, atol=1e-5)
