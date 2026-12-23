"""Tests (including adversarial anti-gaming tests) for segmentation, odometry, caption, PR, submission."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from go_devkit.eval import (
    ConfusionMatrix,
    build_benchmark_report,
    evaluate_captions,
    evaluate_odometry,
    evaluate_place_recognition,
    evaluate_segmentation_dirs,
    validate_report,
    write_report,
)
from go_devkit.io.trajectory import Trajectory


def test_segmentation_eval_and_anti_gaming(tmp_path: Path) -> None:
    gt_dir = tmp_path / "gt"
    pr_dir = tmp_path / "pred"
    gt_dir.mkdir()
    pr_dir.mkdir()

    gt = np.array([[0, 1, 1, 2], [2, 3, 6, 22]], dtype=np.uint8)
    pr = np.array([[0, 1, 1, 2], [2, 3, 6, 1]], dtype=np.uint8)
    Image.fromarray(gt, mode="L").save(gt_dir / "frame_001.png")
    Image.fromarray(pr, mode="L").save(pr_dir / "frame_001.png")

    res = evaluate_segmentation_dirs(pr_dir, gt_dir, strict=True)
    assert res["submittable"] is True
    assert res["metrics"]["per_class_iou"]["grass"] == 1.0
    assert res["metrics"]["per_class_iou"]["snow"] == 0.0

    # Invalid predicted ID (255) must penalize pixel accuracy & IoU instead of disappearing
    cm = ConfusionMatrix(5, ignore_index=0)
    cm.update(np.array([1, 255]), np.array([1, 2]), strict_labels=False)
    stats = cm.compute()
    assert stats["invalid_prediction_pixels"] == 1
    assert math.isclose(stats["pixel_accuracy"], 0.5, abs_tol=1e-6)
    assert stats["per_class_iou"]["2"] == 0.0

    # Strict mode rejects out-of-range prediction IDs
    try:
        cm.update(np.array([1, 255]), np.array([1, 2]), strict_labels=True)
        raise AssertionError("Expected ValueError for invalid class ID 255")
    except ValueError:
        pass

    # Hallucinated FP-only class (class 4 not in GT) must be penalized as IoU=0.0 in mIoU
    cm_fp = ConfusionMatrix(5, ignore_index=0)
    cm_fp.update(np.array([1, 4]), np.array([1, 1]))
    fp_stats = cm_fp.compute()
    assert fp_stats["per_class_iou"]["4"] == 0.0
    assert fp_stats["mIoU"] < 0.5

    # Missing prediction must fail strict mode and mark partial mode non-submittable
    Image.fromarray(gt, mode="L").save(gt_dir / "frame_002.png")
    try:
        evaluate_segmentation_dirs(pr_dir, gt_dir, strict=True)
        raise AssertionError("Expected ValueError for missing prediction in strict mode")
    except ValueError:
        pass
    partial = evaluate_segmentation_dirs(pr_dir, gt_dir, strict=False)
    assert partial["submittable"] is False
    assert partial["missing_predictions"] == 1


def test_odometry_eval_anti_gaming_and_exclusions(tmp_path: Path) -> None:
    ts = np.linspace(1000.0, 1100.0, 201)
    gt_poses = np.repeat(np.eye(4)[None, :, :], len(ts), axis=0)
    gt_poses[:, 0, 3] = np.linspace(0.0, 250.0, len(ts))
    gt_poses[:, 1, 3] = 20.0 * np.sin(np.linspace(0.0, np.pi, len(ts)))
    gt = Trajectory(timestamps=ts, poses=gt_poses)

    angle = np.deg2rad(35.0)
    R = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    est_poses = gt_poses.copy()
    est_poses[:, :3, :3] = np.einsum("ij,njk->nik", R, gt_poses[:, :3, :3])
    est_poses[:, :3, 3] = gt_poses[:, :3, 3] @ R.T + np.array([10.0, -5.0, 2.0])
    est = Trajectory(timestamps=ts, poses=est_poses)

    tum_p = gt.to_tum(tmp_path / "gt.txt")
    gt_reloaded = Trajectory.from_tum(tum_p)
    res = evaluate_odometry(est, gt_reloaded, align="se3", segment_lengths_m=(100.0, 200.0))
    assert res["submittable"] is True
    assert res["coverage_ratio"] == 1.0
    assert res["ate_3d"]["rmse_m"] < 1e-3
    assert res["kitti"]["kitti_trans_err_pct"] < 1e-2

    # 2-pose fragment must be REJECTED in strict mode!
    frag = Trajectory(timestamps=ts[:2], poses=est_poses[:2])
    try:
        evaluate_odometry(frag, gt, align="se3", strict=True)
        raise AssertionError("Expected ValueError for 2-pose fragment")
    except ValueError:
        pass
    frag_res = evaluate_odometry(frag, gt, align="se3", strict=False)
    assert frag_res["submittable"] is False
    assert frag_res["coverage_ratio"] < 0.05

    # Excluded window splits trajectory into 2 contiguous runs (never bridged across)
    ex_res = evaluate_odometry(
        est, gt, align="se3", exclude_windows=[(1040.0, 1060.0)], segment_lengths_m=(50.0,)
    )
    assert ex_res["num_contiguous_runs"] == 2

    # RPE delta <= 0 must raise ValueError
    try:
        evaluate_odometry(est, gt, rpe_delta_s=0.0)
        raise AssertionError("Expected ValueError for rpe_delta_s=0")
    except ValueError:
        pass

    # Submission validator accepts valid report and rejects NaN / non-submittable / invalid metrics
    rep = build_benchmark_report("odometry", res, method_name="test-slam", provenance={"sequence": "test"})
    rep_path = write_report(rep, tmp_path / "report.json")
    ok, errs = validate_report(rep_path)
    assert ok and not errs

    bad_nan = tmp_path / "bad_nan.json"
    bad_nan.write_text('{"task": "odometry", "results": {"ate_3d": {"rmse_m": NaN}}}', encoding="utf-8")
    ok_nan, errs_nan = validate_report(bad_nan)
    assert not ok_nan and errs_nan

    bad_partial = write_report(
        build_benchmark_report("odometry", frag_res, method_name="frag"),
        tmp_path / "partial.json",
    )
    ok_p, _ = validate_report(bad_partial, require_submittable=True)
    assert not ok_p


def test_captioning_and_place_recognition_eval() -> None:
    refs = {
        "img_01": "Snow-covered trail with tire tracks leads toward a garage, flanked by bare trees and a utility pole under a clear sky.",
        "img_02": "Muddy dirt path through thick grass and bushes with a puddle ahead.",
    }
    preds = {
        "img_01": "Snow trail with tracks heading to a building with trees and a pole under clear sky.",
        "img_02": "Muddy dirt road beside grass and bushes with a puddle.",
    }
    cap_res = evaluate_captions(preds, refs, caption_type="short", strict=True)
    assert cap_res["submittable"] is True
    assert "Token-F1" in cap_res["metrics"]
    assert cap_res["metrics"]["ROUGE-L"] > 0.5
    assert cap_res["metrics"]["terrain_concept_f1"] > 0.85

    # Missing prediction rejected in strict mode
    try:
        evaluate_captions({"img_01": preds["img_01"]}, refs, strict=True)
        raise AssertionError("Expected ValueError for missing caption prediction")
    except ValueError:
        pass

    # Place recognition: include a no-revisit query with high-confidence false closure!
    db_xyz = np.column_stack((np.linspace(0, 100, 11), np.zeros(11), np.zeros(11)))
    q_xyz = np.vstack((db_xyz[:4] + np.array([1.0, 0.0, 0.0]), np.array([[500.0, 500.0, 0.0]])))
    retrieved = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 1]]
    scores = [[0.9, 0.5], [0.85, 0.5], [0.8, 0.5], [0.75, 0.5], [0.99, 0.5]]  # Last is FP!
    pr_res = evaluate_place_recognition(q_xyz, db_xyz, retrieved, scores, radius_m=5.0, ks=(1, 2))
    assert pr_res["queries_with_gt_revisit"] == 4
    assert pr_res["queries_without_gt_revisit"] == 1
    assert math.isclose(pr_res["metrics"]["Recall@1"], 1.0, abs_tol=1e-6)
    # Because the top-ranked score (0.99) is a false positive on a novel place, AP must be < 1.0!
    assert pr_res["metrics"]["AP"] < 0.85

    # Duplicate retrieved indices rejected
    try:
        evaluate_place_recognition(q_xyz, db_xyz, [[0, 0], [1], [2], [3], [0]], radius_m=5.0)
        raise AssertionError("Expected ValueError for duplicate indices")
    except ValueError:
        pass
