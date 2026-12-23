"""Semantic segmentation evaluation (mIoU, per-class IoU, FW-IoU, traversability IoU)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from go_devkit.io.annotations import IMAGE_EXTS, load_mask_array
from go_devkit.ontology import Ontology


class ConfusionMatrix:
    """Fast vectorized confusion matrix that explicitly penalizes invalid predicted class IDs."""

    def __init__(self, num_classes: int, ignore_index: int = 0) -> None:
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        # Last column index `num_classes` accumulates out-of-range / invalid predictions
        self.mat = np.zeros((self.num_classes, self.num_classes + 1), dtype=np.int64)

    @property
    def invalid_prediction_pixels(self) -> int:
        return int(self.mat[:, self.num_classes].sum())

    def update(self, pred: np.ndarray, target: np.ndarray, *, strict_labels: bool = False) -> None:
        p_arr = np.asarray(pred, dtype=np.int64)
        t_arr = np.asarray(target, dtype=np.int64)
        if p_arr.shape != t_arr.shape:
            raise ValueError(f"Prediction shape {p_arr.shape} != target shape {t_arr.shape}")

        p = p_arr.ravel()
        t = t_arr.ravel()
        bad_gt = (t != self.ignore_index) & ((t < 0) | (t >= self.num_classes))
        if strict_labels and np.any(bad_gt):
            bad_vals = np.unique(t[bad_gt]).tolist()[:10]
            raise ValueError(
                f"Ground-truth mask contains out-of-range class IDs {bad_vals} "
                f"(valid range: [0, {self.num_classes - 1}])."
            )
        valid_gt = (t != self.ignore_index) & (t >= 0) & (t < self.num_classes)
        if not np.any(valid_gt):
            return

        t_v = t[valid_gt]
        p_v = p[valid_gt]
        bad_pred = (p_v < 0) | (p_v >= self.num_classes)
        if strict_labels and np.any(bad_pred):
            bad_vals = np.unique(p_v[bad_pred]).tolist()[:10]
            raise ValueError(
                f"Predicted mask contains out-of-range class IDs {bad_vals} "
                f"(valid range: [0, {self.num_classes - 1}])."
            )
        p_mapped = np.where(bad_pred, self.num_classes, p_v)
        cols = self.num_classes + 1
        inds = t_v * cols + p_mapped
        self.mat += np.bincount(inds, minlength=self.num_classes * cols).reshape(
            self.num_classes, cols
        )

    def compute(self, class_names: list[str] | None = None) -> dict[str, Any]:
        valid_cols = self.mat[:, : self.num_classes]
        tp = np.diag(valid_cols).astype(np.float64)
        # gt_sum includes invalid predictions (row sum over all num_classes + 1 columns)
        gt_sum = self.mat.sum(axis=1).astype(np.float64)
        pred_sum = valid_cols.sum(axis=0).astype(np.float64)
        union = gt_sum + pred_sum - tp

        per_class_iou: dict[str, float | None] = {}
        valid_ious: list[float] = []
        fw_num = 0.0
        total_gt = float(gt_sum.sum())

        for cid in range(self.num_classes):
            if cid == self.ignore_index:
                continue
            cname = class_names[cid] if class_names and cid < len(class_names) else str(cid)
            # Include any class with nonzero union (penalizes FP-only hallucinated classes as IoU=0.0)
            if union[cid] == 0:
                per_class_iou[cname] = None
                continue
            iou = float(tp[cid] / union[cid])
            per_class_iou[cname] = round(iou, 6)
            valid_ious.append(iou)
            fw_num += gt_sum[cid] * iou

        miou = float(np.mean(valid_ious)) if valid_ious else 0.0
        fw_iou = float(fw_num / total_gt) if total_gt > 0 else 0.0
        pix_acc = float(tp.sum() / total_gt) if total_gt > 0 else 0.0

        return {
            "mIoU": round(miou, 6),
            "fwIoU": round(fw_iou, 6),
            "pixel_accuracy": round(pix_acc, 6),
            "evaluated_classes": len(valid_ious),
            "total_evaluated_pixels": int(total_gt),
            "invalid_prediction_pixels": self.invalid_prediction_pixels,
            "per_class_iou": per_class_iou,
        }


def _collect_mask_map(root: Path, suffixes: tuple[str, ...]) -> dict[str, Path]:
    """Index mask files by normalized relative path without extension; ignore macOS metadata and color overlays."""
    mapping: dict[str, Path] = {}
    ignored_dirs = {"__macosx", "masks_color", "color_masks", "overlays", "overlay"}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS or p.name.startswith("."):
            continue
        rel = p.relative_to(root)
        if any(part.startswith(".") or part.lower() in ignored_dirs for part in rel.parts[:-1]):
            continue
        stem = rel.stem
        for suf in suffixes:
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
                break
        parent_str = "" if str(rel.parent) == "." else str(rel.parent).replace("\\", "/") + "/"
        key = f"{parent_str}{stem}"
        if key in mapping:
            raise ValueError(
                f"Duplicate mask key '{key}' in '{root}': '{mapping[key]}' and '{p}'"
            )
        mapping[key] = p
    return mapping


def evaluate_segmentation_dirs(
    pred_dir: str | Path,
    gt_dir: str | Path,
    *,
    ontology: Ontology | None = None,
    raw_gt_ids: bool = False,
    raw_pred_ids: bool = False,
    strict: bool = True,
) -> dict[str, Any]:
    """Evaluate predicted segmentation masks against ground-truth masks.

    When `strict=True` (official benchmark mode):
      - All GT samples must have a matching prediction (zero missing samples).
      - All predicted pixel IDs must fall within `[0, num_classes - 1]`.
      - Duplicate relative mask keys are rejected.
    Set `strict=False` for partial/exploratory runs (marks `submittable=False`).
    """
    ont = ontology or Ontology.load()
    pred_root = Path(pred_dir)
    gt_root = Path(gt_dir)

    gt_files = _collect_mask_map(gt_root, ("_label", "_mask", "_gt"))
    pred_files = _collect_mask_map(pred_root, ("_pred", "_label", "_mask"))
    if not gt_files:
        raise ValueError(f"No ground-truth mask files found in '{gt_root}'.")

    # Fallback to basename match only if GT and pred use flat vs nested single-folder layouts without duplicates
    if not (set(gt_files.keys()) & set(pred_files.keys())):
        gt_base = {Path(k).name: v for k, v in gt_files.items()}
        pr_base = {Path(k).name: v for k, v in pred_files.items()}
        if len(gt_base) == len(gt_files) and len(pr_base) == len(pred_files):
            gt_files, pred_files = gt_base, pr_base

    missing_preds = sorted(set(gt_files.keys()) - set(pred_files.keys()))
    extra_preds = sorted(set(pred_files.keys()) - set(gt_files.keys()))
    if strict and missing_preds:
        raise ValueError(
            f"Incomplete segmentation submission: {len(missing_preds)}/{len(gt_files)} GT masks "
            f"missing predictions (e.g. {missing_preds[:5]}). Pass `strict=False` for partial eval."
        )

    cm_full = ConfusionMatrix(ont.num_classes, ignore_index=ont.ignore_index)
    n_trav = max(ont.traversability_groups.keys()) + 1
    cm_trav = ConfusionMatrix(n_trav, ignore_index=0)
    trav_names = [ont.traversability_groups.get(i, str(i)) for i in range(n_trav)]

    matched = 0
    for key, gt_p in sorted(gt_files.items()):
        pr_p = pred_files.get(key)
        if pr_p is None:
            continue
        gt_mask = load_mask_array(gt_p, ontology=ont, raw_ids=raw_gt_ids)
        pr_mask = load_mask_array(pr_p, ontology=ont, raw_ids=raw_pred_ids)
        cm_full.update(pr_mask, gt_mask, strict_labels=strict)
        # Preserve out-of-range predictions as invalid in traversability too
        valid_pr = (pr_mask >= 0) & (pr_mask < ont.num_classes)
        pr_trav = np.where(valid_pr, ont.to_traversability(np.clip(pr_mask, 0, ont.num_classes - 1)), -1)
        cm_trav.update(pr_trav, ont.to_traversability(gt_mask), strict_labels=False)
        matched += 1

    if matched == 0:
        raise ValueError(f"Zero matching mask keys between '{pred_root}' and '{gt_root}'.")

    full_metrics = cm_full.compute(ont.class_names)
    if strict and full_metrics["total_evaluated_pixels"] == 0:
        raise ValueError("Zero non-void ground-truth pixels were evaluated across matched masks.")

    submittable = bool(
        strict
        and len(missing_preds) == 0
        and cm_full.invalid_prediction_pixels == 0
        and full_metrics["total_evaluated_pixels"] > 0
    )
    return {
        "task": "semantic_segmentation",
        "ontology": ont.name,
        "strict": strict,
        "submittable": submittable,
        "matched_samples": matched,
        "total_gt_samples": len(gt_files),
        "missing_predictions": len(missing_preds),
        "extra_predictions": len(extra_preds),
        "metrics": full_metrics,
        "traversability_metrics": cm_trav.compute(trav_names),
    }
