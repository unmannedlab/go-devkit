"""Place recognition & cross-season loop closure evaluation (Recall@N, AP, F1-max)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree


def build_revisit_ground_truth(
    query_xyz: np.ndarray,
    db_xyz: np.ndarray,
    *,
    radius_m: float = 25.0,
    same_sequence_exclude_frames: int = 0,
) -> list[set[int]]:
    """Return for each query index the set of database indices within `radius_m` (horizontal XY).

    Coordinates `query_xyz` and `db_xyz` MUST share the same metric reference frame
    (e.g., ENU computed with the same `ref_lla` or ECEF). For single-traversal loop closure,
    set `same_sequence_exclude_frames > 0` to exclude trivial temporal neighbors `|q - d| <= N`.
    """
    if not np.isfinite(radius_m) or float(radius_m) <= 0.0:
        raise ValueError(f"radius_m must be finite and positive, got {radius_m}")
    q_arr = np.asarray(query_xyz, dtype=np.float64)
    d_arr = np.asarray(db_xyz, dtype=np.float64)
    if q_arr.ndim != 2 or q_arr.shape[1] < 2 or d_arr.ndim != 2 or d_arr.shape[1] < 2:
        raise ValueError("query_xyz and db_xyz must be 2D arrays with at least 2 columns (X, Y).")
    if not np.all(np.isfinite(q_arr[:, :2])) or not np.all(np.isfinite(d_arr[:, :2])):
        raise ValueError("query_xyz and db_xyz must contain finite coordinates.")

    tree = cKDTree(d_arr[:, :2])
    neighbors = tree.query_ball_point(q_arr[:, :2], r=float(radius_m))
    excl = max(0, int(same_sequence_exclude_frames))
    out: list[set[int]] = []
    for qi, nbrs in enumerate(neighbors):
        if excl > 0:
            out.append({int(di) for di in nbrs if abs(int(di) - qi) > excl})
        else:
            out.append({int(di) for di in nbrs})
    return out


def evaluate_place_recognition(
    query_xyz: np.ndarray,
    db_xyz: np.ndarray,
    retrieved_indices: Sequence[Sequence[int]],
    retrieved_scores: Sequence[Sequence[float]] | None = None,
    *,
    radius_m: float = 25.0,
    ks: Sequence[int] = (1, 5, 10),
    same_sequence_exclude_frames: int = 0,
    shared_ref_lla: tuple[float, float, float] | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Evaluate top-K retrieval indices (and similarity scores for AP / F1-max).

    Thresholded `AP` and `F1_max` include queries with *no* ground-truth revisit as negative
    examples (`label=0`) so high-confidence false loop closures are properly penalized.
    """
    q_arr = np.asarray(query_xyz, dtype=np.float64)
    d_arr = np.asarray(db_xyz, dtype=np.float64)
    if (
        q_arr.shape == d_arr.shape
        and np.array_equal(q_arr[:, :2], d_arr[:, :2])
        and int(same_sequence_exclude_frames) <= 0
    ):
        raise ValueError(
            "query_xyz and db_xyz are identical with same_sequence_exclude_frames=0, "
            "which permits trivial self-retrieval. Set `same_sequence_exclude_frames > 0`."
        )
    if strict and retrieved_scores is None:
        raise ValueError(
            "Official strict place-recognition evaluation requires `retrieved_scores` to compute AP and F1_max. "
            "Pass `strict=False` to evaluate Recall@K only."
        )

    gt_positives = build_revisit_ground_truth(
        q_arr,
        d_arr,
        radius_m=radius_m,
        same_sequence_exclude_frames=same_sequence_exclude_frames,
    )
    n_db = int(np.asarray(db_xyz).shape[0])
    if len(retrieved_indices) != len(gt_positives):
        raise ValueError(
            f"retrieved_indices length ({len(retrieved_indices)}) != query count ({len(gt_positives)})"
        )
    if retrieved_scores is not None and len(retrieved_scores) != len(gt_positives):
        raise ValueError(
            f"retrieved_scores length ({len(retrieved_scores)}) != query count ({len(gt_positives)})"
        )

    # Validate retrieved indices & scores strictly
    for qi, cand_list in enumerate(retrieved_indices):
        seen: set[int] = set()
        for idx in cand_list:
            if isinstance(idx, (bool, float)) or not isinstance(idx, (int, np.integer)):
                raise ValueError(f"Query {qi} contains non-integer index {idx!r}")
            ii = int(idx)
            if ii < 0 or ii >= n_db:
                raise ValueError(f"Query {qi} retrieved out-of-bounds index {ii} (n_db={n_db})")
            if ii in seen:
                raise ValueError(f"Query {qi} contains duplicate retrieved index {ii}")
            seen.add(ii)
        if retrieved_scores is not None:
            sc_list = retrieved_scores[qi]
            if len(sc_list) != len(cand_list):
                raise ValueError(
                    f"Query {qi}: len(retrieved_scores)={len(sc_list)} != len(retrieved_indices)={len(cand_list)}"
                )
            if any(not np.isfinite(float(s)) for s in sc_list):
                raise ValueError(f"Query {qi} contains non-finite retrieval score.")

    valid_queries = [i for i, pos in enumerate(gt_positives) if len(pos) > 0]
    if not valid_queries:
        raise ValueError(f"No queries have positive database matches within {radius_m} m.")

    recall_at_k: dict[str, float] = {}
    for k in ks:
        if int(k) <= 0:
            raise ValueError(f"k must be positive, got {k}")
        hits = 0
        for qi in valid_queries:
            top_k = [int(x) for x in list(retrieved_indices[qi])[: int(k)]]
            if any(idx in gt_positives[qi] for idx in top_k):
                hits += 1
        recall_at_k[f"Recall@{int(k)}"] = round(hits / len(valid_queries), 6)

    ap: float | None = None
    f1_max: float | None = None
    if retrieved_scores is not None:
        # Include ALL queries (both revisit and no-revisit) so false closures hurt precision!
        scores_list: list[float] = []
        labels_list: list[int] = []
        for qi in range(len(gt_positives)):
            if len(retrieved_indices[qi]) == 0:
                continue
            top1_idx = int(retrieved_indices[qi][0])
            top1_score = float(retrieved_scores[qi][0])
            scores_list.append(top1_score)
            labels_list.append(1 if top1_idx in gt_positives[qi] else 0)

        if scores_list:
            sc = np.asarray(scores_list, dtype=np.float64)
            lb = np.asarray(labels_list, dtype=np.int64)
            order = np.argsort(-sc, kind="mergesort")
            sc_s = sc[order]
            lb_s = lb[order]

            # Group identical scores into single operating points
            distinct_ends = np.flatnonzero(np.diff(sc_s))
            group_ends = np.concatenate((distinct_ends, [sc_s.size - 1]))
            tp = np.cumsum(lb_s)[group_ends]
            fp = np.cumsum(1 - lb_s)[group_ends]

            total_pos = float(len(valid_queries))
            prec = tp / np.maximum(tp + fp, 1)
            rec = tp / total_pos
            ap = round(float(np.sum(np.diff(np.concatenate(([0.0], rec))) * prec)), 6)
            denom = prec + rec
            f1s = np.divide(2.0 * prec * rec, denom, out=np.zeros_like(denom), where=denom > 0)
            f1_max = round(float(np.max(f1s)), 6)

    submittable = bool(strict and ap is not None and f1_max is not None)
    return {
        "task": "place_recognition",
        "strict": strict,
        "submittable": submittable,
        "radius_m": float(radius_m),
        "same_sequence_exclude_frames": int(same_sequence_exclude_frames),
        "shared_ref_lla": list(shared_ref_lla) if shared_ref_lla is not None else None,
        "total_queries": len(gt_positives),
        "queries_with_gt_revisit": len(valid_queries),
        "queries_without_gt_revisit": len(gt_positives) - len(valid_queries),
        "metrics": {
            **recall_at_k,
            "AP": ap,
            "F1_max": f1_max,
        },
    }
