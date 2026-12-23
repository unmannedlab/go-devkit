"""Odometry & SLAM evaluation on a canonical GT grid (ATE 3D/XY, RPE, KITTI drift, coverage checks)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from go_devkit.io.trajectory import Trajectory


def umeyama_align(
    src_xyz: np.ndarray,
    dst_xyz: np.ndarray,
    *,
    with_scale: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Find rigid (or Sim(3)) transform (R, t, s) minimizing || s * R @ src + t - dst ||^2."""
    src = np.asarray(src_xyz, dtype=np.float64)
    dst = np.asarray(dst_xyz, dtype=np.float64)
    n = src.shape[0]
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    cov = (dst_c.T @ src_c) / float(n)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    if with_scale:
        var_src = float(np.sum(src_c**2) / float(n))
        scale = float(np.trace(np.diag(D) @ S) / max(var_src, 1e-12))
    else:
        scale = 1.0
    t = mu_dst - scale * (R @ mu_src)
    return R, t, scale


def _apply_alignment(poses: np.ndarray, R: np.ndarray, t: np.ndarray, scale: float) -> np.ndarray:
    aligned = poses.copy()
    aligned[:, :3, :3] = np.einsum("ij,njk->nik", R, poses[:, :3, :3])
    aligned[:, :3, 3] = scale * (poses[:, :3, 3] @ R.T) + t
    return aligned


def _rot_angle_deg(R_err: np.ndarray) -> float:
    tr = float(np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(tr))


def _split_contiguous_runs(
    timestamps: np.ndarray,
    valid_mask: np.ndarray,
    max_gap_s: float,
) -> list[np.ndarray]:
    """Return index arrays of contiguous valid runs broken by masked intervals or large gaps."""
    idx = np.flatnonzero(valid_mask)
    if idx.size == 0:
        return []
    runs: list[list[int]] = [[int(idx[0])]]
    for prev_i, cur_i in zip(idx[:-1], idx[1:]):
        if (cur_i != prev_i + 1) or (float(timestamps[cur_i] - timestamps[prev_i]) > max_gap_s):
            runs.append([int(cur_i)])
        else:
            runs[-1].append(int(cur_i))
    return [np.asarray(r, dtype=np.int64) for r in runs if len(r) >= 2]


def _runs_path_length(poses: np.ndarray, runs: Sequence[np.ndarray]) -> float:
    total = 0.0
    for r in runs:
        if r.size >= 2:
            total += float(np.sum(np.linalg.norm(np.diff(poses[r, :3, 3], axis=0), axis=1)))
    return total


def compute_kitti_drift(
    est_poses: np.ndarray,
    gt_poses: np.ndarray,
    segment_lengths_m: Sequence[float] = (100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0),
    *,
    run_slices: Sequence[np.ndarray] | None = None,
    step_distance_m: float = 10.0,
) -> dict[str, Any]:
    """Compute KITTI-style translational (%) and rotational (deg/100m) relative drift."""
    for sl in segment_lengths_m:
        if not np.isfinite(sl) or float(sl) <= 0.0:
            raise ValueError(f"Segment length must be finite and positive, got {sl}")

    runs = list(run_slices) if run_slices is not None else [np.arange(gt_poses.shape[0], dtype=np.int64)]
    t_errs: list[float] = []
    r_errs: list[float] = []
    per_length: dict[str, dict[str, float]] = {}

    for seg_len in segment_lengths_m:
        seg_t: list[float] = []
        seg_r: list[float] = []
        for r_idx in runs:
            if r_idx.size < 2:
                continue
            r_gt = gt_poses[r_idx]
            r_est = est_poses[r_idx]
            gt_xyz = r_gt[:, :3, 3]
            cum_dist = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(gt_xyz, axis=0), axis=1))))
            if cum_dist[-1] < float(seg_len):
                continue

            next_start_d = 0.0
            for i in range(len(cum_dist) - 1):
                if cum_dist[i] < next_start_d:
                    continue
                next_start_d = float(cum_dist[i]) + float(step_distance_m)
                target_d = float(cum_dist[i]) + float(seg_len)
                j = int(np.searchsorted(cum_dist, target_d))
                if j >= len(cum_dist):
                    break
                d_actual = float(cum_dist[j] - cum_dist[i])
                if d_actual < 0.9 * float(seg_len):
                    continue
                d_gt = np.linalg.inv(r_gt[i]) @ r_gt[j]
                d_est = np.linalg.inv(r_est[i]) @ r_est[j]
                err = np.linalg.inv(d_est) @ d_gt
                trans_pct = 100.0 * float(np.linalg.norm(err[:3, 3])) / d_actual
                rot_deg_100m = 100.0 * _rot_angle_deg(err[:3, :3]) / d_actual
                seg_t.append(trans_pct)
                seg_r.append(rot_deg_100m)

        if seg_t:
            per_length[f"{int(seg_len)}m"] = {
                "trans_err_pct": round(float(np.mean(seg_t)), 4),
                "rot_err_deg_per_100m": round(float(np.mean(seg_r)), 4),
                "num_segments": len(seg_t),
            }
            t_errs.extend(seg_t)
            r_errs.extend(seg_r)

    return {
        "kitti_trans_err_pct": round(float(np.mean(t_errs)), 4) if t_errs else None,
        "kitti_rot_err_deg_per_100m": round(float(np.mean(r_errs)), 4) if r_errs else None,
        "per_segment_length": per_length,
    }


def evaluate_odometry(
    est: Trajectory,
    gt: Trajectory,
    *,
    align: str = "se3",
    rpe_delta_s: float = 1.0,
    segment_lengths_m: Sequence[float] = (100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0),
    exclude_windows: Sequence[tuple[float, float]] | None = None,
    official_exclusions: bool = False,
    min_coverage_ratio: float = 0.95,
    max_gap_s: float = 2.0,
    strict: bool = True,
) -> dict[str, Any]:
    """Evaluate estimated SE(3) trajectory against RTK-GPS GT on the canonical GT timestamp grid.

    Enforces pose-count coverage, path-length coverage, and start/end endpoint coverage in
    `strict=True` mode so stationary fragments or truncated routes cannot score as official.
    Caller-supplied `exclude_windows` mark `submittable=False` unless `official_exclusions=True`.
    """
    if not np.isfinite(rpe_delta_s) or float(rpe_delta_s) <= 0.0:
        raise ValueError(f"rpe_delta_s must be finite and positive, got {rpe_delta_s}")
    if not np.isfinite(max_gap_s) or float(max_gap_s) <= 0.0:
        raise ValueError(f"max_gap_s must be finite and positive, got {max_gap_s}")

    exclusions = [(float(w0), float(w1)) for (w0, w1) in (exclude_windows or ())]
    gt_allowed = np.ones(len(gt), dtype=bool)
    for w0, w1 in exclusions:
        gt_allowed &= ~((gt.timestamps >= w0) & (gt.timestamps <= w1))
    if int(np.sum(gt_allowed)) < 2:
        raise ValueError("Fewer than 2 valid GT poses remain after applying exclude_windows.")

    allowed_gt_runs = _split_contiguous_runs(gt.timestamps, gt_allowed, max_gap_s=float("inf"))
    allowed_gt_len = _runs_path_length(gt.poses, allowed_gt_runs)
    full_gt_len = float(gt.total_length_m())

    # Determine which allowed GT timestamps are supported by the estimator
    in_est_span = gt_allowed & (gt.timestamps >= est.t_min) & (gt.timestamps <= est.t_max)
    est_supported = np.zeros(len(gt), dtype=bool)
    if np.any(in_est_span):
        idx_span = np.flatnonzero(in_est_span)
        t_q = gt.timestamps[idx_span]
        pos = np.searchsorted(est.timestamps, t_q)
        left_i = np.clip(pos - 1, 0, len(est) - 1)
        right_i = np.clip(pos, 0, len(est) - 1)
        bracket_gap = est.timestamps[right_i] - est.timestamps[left_i]
        nearest_dist = np.minimum(
            np.abs(t_q - est.timestamps[left_i]),
            np.abs(est.timestamps[right_i] - t_q),
        )
        # Accept exact estimator timestamp matches even right after a gap, or interpolated points within max_gap_s
        ok = (nearest_dist <= 1e-6) | ((bracket_gap <= float(max_gap_s)) & (nearest_dist <= float(max_gap_s)))
        est_supported[idx_span[ok]] = True

    if int(np.sum(est_supported)) < 2:
        raise ValueError(
            f"Insufficient overlap between estimated [{est.t_min:.2f}, {est.t_max:.2f}] "
            f"and GT [{gt.t_min:.2f}, {gt.t_max:.2f}] within max_gap_s={max_gap_s}."
        )

    eval_indices = np.flatnonzero(est_supported)
    eval_t = gt.timestamps[eval_indices]
    gt_poses = gt.poses[eval_indices]
    est_R, est_t = est.interpolate(eval_t, strict_bounds=True)
    est_poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], eval_t.size, axis=0)
    est_poses[:, :3, :3] = est_R
    est_poses[:, :3, 3] = est_t

    gt_runs_full = _split_contiguous_runs(gt.timestamps, est_supported, max_gap_s=float(max_gap_s))
    idx_map = {int(orig_i): new_i for new_i, orig_i in enumerate(eval_indices)}
    run_slices = [np.asarray([idx_map[int(i)] for i in r], dtype=np.int64) for r in gt_runs_full]

    eval_len = _runs_path_length(gt_poses, run_slices)
    pose_coverage = float(np.sum(est_supported) / max(int(np.sum(gt_allowed)), 1))
    length_coverage = (
        float(eval_len / allowed_gt_len) if allowed_gt_len > 1e-6 else pose_coverage
    )
    allowed_times = gt.timestamps[gt_allowed]
    start_gap_s = abs(float(eval_t[0] - allowed_times[0]))
    end_gap_s = abs(float(allowed_times[-1] - eval_t[-1]))
    endpoints_covered = (start_gap_s <= float(max_gap_s)) and (end_gap_s <= float(max_gap_s))
    coverage_ratio = min(pose_coverage, length_coverage)
    est_max_gap = float(np.max(np.diff(est.timestamps))) if len(est) >= 2 else float("inf")

    if strict:
        if pose_coverage < float(min_coverage_ratio) or length_coverage < float(min_coverage_ratio):
            raise ValueError(
                f"Incomplete trajectory coverage: pose_coverage={pose_coverage:.3f}, "
                f"length_coverage={length_coverage:.3f} (required >= {min_coverage_ratio:.3f}). "
                "Pass `strict=False` for partial/exploratory evaluation."
            )
        if not endpoints_covered:
            raise ValueError(
                f"Trajectory misses sequence endpoints (start_gap={start_gap_s:.2f}s, "
                f"end_gap={end_gap_s:.2f}s, max_gap_s={max_gap_s:.2f}s). "
                "Pass `strict=False` for partial/exploratory evaluation."
            )

    scale = 1.0
    if align == "se3":
        R_al, t_al, scale = umeyama_align(est_poses[:, :3, 3], gt_poses[:, :3, 3], with_scale=False)
        est_aligned = _apply_alignment(est_poses, R_al, t_al, scale)
    elif align == "sim3":
        R_al, t_al, scale = umeyama_align(est_poses[:, :3, 3], gt_poses[:, :3, 3], with_scale=True)
        est_aligned = _apply_alignment(est_poses, R_al, t_al, scale)
    elif align == "start":
        T_delta = gt_poses[0] @ np.linalg.inv(est_poses[0])
        est_aligned = np.einsum("ij,njk->nik", T_delta, est_poses)
    elif align == "none":
        est_aligned = est_poses.copy()
    else:
        raise ValueError(f"Unknown align mode '{align}'. Expected 'se3', 'sim3', 'start', or 'none'.")

    diff_3d = est_aligned[:, :3, 3] - gt_poses[:, :3, 3]
    err_3d = np.linalg.norm(diff_3d, axis=1)
    err_xy = np.linalg.norm(diff_3d[:, :2], axis=1)

    rpe_t: list[float] = []
    rpe_r: list[float] = []
    for r_slice in run_slices:
        rt = eval_t[r_slice]
        for li in range(rt.size):
            lj = int(np.searchsorted(rt, rt[li] + float(rpe_delta_s)))
            if lj >= rt.size:
                break
            if abs((rt[lj] - rt[li]) - float(rpe_delta_s)) > 0.5 * float(rpe_delta_s):
                continue
            gi = int(r_slice[li])
            gj = int(r_slice[lj])
            d_gt = np.linalg.inv(gt_poses[gi]) @ gt_poses[gj]
            d_est = np.linalg.inv(est_aligned[gi]) @ est_aligned[gj]
            rel = np.linalg.inv(d_est) @ d_gt
            rpe_t.append(float(np.linalg.norm(rel[:3, 3])))
            rpe_r.append(_rot_angle_deg(rel[:3, :3]))

    kitti = compute_kitti_drift(
        est_aligned, gt_poses, segment_lengths_m=segment_lengths_m, run_slices=run_slices
    )

    custom_exclusions_used = bool(exclusions) and not official_exclusions
    submittable = bool(
        strict
        and not custom_exclusions_used
        and pose_coverage >= float(min_coverage_ratio)
        and length_coverage >= float(min_coverage_ratio)
        and endpoints_covered
    )
    return {
        "task": "odometry",
        "align": align,
        "strict": strict,
        "submittable": submittable,
        "gt_attitude_note": "Default RTK-GPS GT derives heading from horizontal course (roll=pitch=0); treat translational metrics as primary on stationary/reverse segments.",
        "exclude_windows": exclusions,
        "official_exclusions": bool(official_exclusions),
        "scale": round(float(scale), 6),
        "num_poses": int(eval_t.size),
        "total_gt_poses": int(np.sum(gt_allowed)),
        "pose_coverage_ratio": round(pose_coverage, 6),
        "length_coverage_ratio": round(length_coverage, 6),
        "coverage_ratio": round(coverage_ratio, 6),
        "endpoints_covered": endpoints_covered,
        "num_contiguous_runs": len(run_slices),
        "max_est_gap_s": round(est_max_gap, 4) if np.isfinite(est_max_gap) else None,
        "overlap_duration_s": round(float(eval_t[-1] - eval_t[0]), 3),
        "evaluated_length_m": round(eval_len, 3),
        "allowed_gt_length_m": round(allowed_gt_len, 3),
        "gt_length_m": round(full_gt_len, 3),
        "ate_3d": {
            "rmse_m": round(float(np.sqrt(np.mean(err_3d**2))), 4),
            "mean_m": round(float(np.mean(err_3d)), 4),
            "median_m": round(float(np.median(err_3d)), 4),
            "max_m": round(float(np.max(err_3d)), 4),
        },
        "ate_xy": {
            "rmse_m": round(float(np.sqrt(np.mean(err_xy**2))), 4),
            "mean_m": round(float(np.mean(err_xy)), 4),
            "median_m": round(float(np.median(err_xy)), 4),
            "max_m": round(float(np.max(err_xy)), 4),
        },
        "rpe": {
            "delta_s": float(rpe_delta_s),
            "trans_rmse_m": round(float(np.sqrt(np.mean(np.square(rpe_t)))), 4) if rpe_t else None,
            "rot_rmse_deg": round(float(np.sqrt(np.mean(np.square(rpe_r)))), 4) if rpe_r else None,
            "num_pairs": len(rpe_t),
        },
        "kitti": kitti,
    }
