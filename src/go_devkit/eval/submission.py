"""Standardized benchmark report formatting and strict submission validation."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXPECTED_DATASET = "The Great Outdoors Dataset"
VALID_TASKS = {"semantic_segmentation", "odometry", "captioning", "place_recognition"}
REQUIRED_REPORT_FIELDS = {
    "dataset",
    "devkit_version",
    "task",
    "method_name",
    "timestamp_utc",
    "submittable",
    "provenance",
    "results",
}


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _check_finite_recursive(obj: Any, path: str, errors: list[str]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            errors.append(f"Non-finite float at '{path}': {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite_recursive(v, f"{path}.{k}", errors)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite_recursive(v, f"{path}[{i}]", errors)


def build_benchmark_report(
    task: str,
    results: dict[str, Any],
    *,
    method_name: str = "unnamed",
    modalities: list[str] | None = None,
    provenance: dict[str, Any] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    from go_devkit import __version__

    if task not in VALID_TASKS:
        raise ValueError(f"Unknown benchmark task '{task}'. Expected one of {sorted(VALID_TASKS)}.")

    submittable = bool(results.get("submittable", True)) and bool(results.get("strict", True))
    return {
        "dataset": EXPECTED_DATASET,
        "devkit_version": __version__,
        "task": task,
        "method_name": method_name,
        "modalities": modalities or [],
        "submittable": submittable,
        "provenance": provenance or {},
        "notes": notes,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }


def write_report(report: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def validate_report(
    path: str | Path,
    *,
    require_submittable: bool = True,
) -> tuple[bool, list[str]]:
    """Strictly validate a benchmark submission JSON file against the GO leaderboard schema."""
    errors: list[str] = []
    p = Path(path)
    if not p.is_file():
        return False, [f"Report file does not exist: {p}"]
    try:
        raw_text = p.read_text(encoding="utf-8")
        data = json.loads(
            raw_text,
            parse_constant=lambda c: (_ for _ in ()).throw(
                ValueError(f"Non-standard JSON constant: {c}")
            ),
        )
    except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        return False, [f"Failed to read/parse strict JSON: {exc}"]

    if not isinstance(data, dict):
        return False, ["Top-level JSON must be an object."]

    missing = REQUIRED_REPORT_FIELDS - set(data.keys())
    if missing:
        errors.append(f"Missing required top-level keys: {sorted(missing)}")

    if data.get("dataset") != EXPECTED_DATASET:
        errors.append(f"Unexpected dataset field: {data.get('dataset')!r} (expected {EXPECTED_DATASET!r})")

    task = data.get("task")
    if task not in VALID_TASKS:
        errors.append(f"Invalid or unsupported task: {task!r} (expected one of {sorted(VALID_TASKS)})")

    ts_raw = data.get("timestamp_utc")
    if not isinstance(ts_raw, str):
        errors.append("'timestamp_utc' must be an ISO-8601 string.")
    else:
        try:
            datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
        except ValueError:
            errors.append(f"Invalid ISO-8601 timestamp_utc: {ts_raw!r}")

    if not isinstance(data.get("provenance"), dict):
        errors.append("'provenance' must be a JSON object.")

    results = data.get("results")
    if not isinstance(results, dict) or not results:
        errors.append("'results' must be a non-empty JSON object.")
        return False, errors

    if results.get("task") != task:
        errors.append(f"Mismatched results.task ({results.get('task')!r}) vs top-level task ({task!r}).")

    if require_submittable:
        if data.get("submittable") is not True:
            errors.append("Top-level 'submittable' must be True for official submission.")
        if results.get("submittable") is not True:
            errors.append("'results.submittable' must be True for official submission.")
        if results.get("strict", True) is not True:
            errors.append("'results.strict' must be True for official submission.")

    _check_finite_recursive(data, "$", errors)

    if task == "semantic_segmentation":
        m = results.get("metrics")
        if not isinstance(m, dict) or "mIoU" not in m:
            errors.append("semantic_segmentation results missing 'metrics.mIoU'.")
        else:
            miou = m["mIoU"]
            if not _is_number(miou) or not (0.0 <= float(miou) <= 1.0):
                errors.append(f"mIoU out of [0, 1] range: {miou!r}")
            pix = m.get("total_evaluated_pixels")
            if require_submittable and (not _is_int(pix) or int(pix) <= 0):
                errors.append(f"total_evaluated_pixels must be > 0, got {pix!r}")
        miss = results.get("missing_predictions")
        if require_submittable and (not _is_int(miss) or miss != 0):
            errors.append(f"semantic_segmentation missing_predictions must be integer 0, got {miss!r}")

    elif task == "odometry":
        ate = results.get("ate_3d")
        if not isinstance(ate, dict) or "rmse_m" not in ate:
            errors.append("odometry results missing 'ate_3d.rmse_m'.")
        elif not _is_number(ate["rmse_m"]) or float(ate["rmse_m"]) < 0.0:
            errors.append(f"ate_3d.rmse_m must be >= 0, got {ate['rmse_m']!r}")
        cov = results.get("coverage_ratio")
        if not _is_number(cov) or not (0.0 < float(cov) <= 1.0):
            errors.append(f"odometry coverage_ratio must be in (0, 1], got {cov!r}")
        elif require_submittable and float(cov) < 0.95:
            errors.append(f"odometry coverage_ratio {cov} < 0.95 required for official submission.")
        if require_submittable and results.get("endpoints_covered") is not True:
            errors.append("odometry report must have endpoints_covered=True.")

    elif task == "captioning":
        m = results.get("metrics")
        if not isinstance(m, dict) or "ROUGE-L" not in m or "terrain_concept_f1" not in m:
            errors.append("captioning results missing required metrics ('ROUGE-L', 'terrain_concept_f1').")
        else:
            for k in ("ROUGE-L", "Token-F1", "terrain_concept_f1"):
                if k in m and (not _is_number(m[k]) or not (0.0 <= float(m[k]) <= 1.0)):
                    errors.append(f"captioning metric '{k}' out of [0, 1]: {m[k]!r}")
        miss = results.get("missing_predictions")
        if require_submittable and (not _is_int(miss) or miss != 0):
            errors.append(f"captioning missing_predictions must be integer 0, got {miss!r}")

    elif task == "place_recognition":
        m = results.get("metrics")
        if not isinstance(m, dict) or "Recall@1" not in m:
            errors.append("place_recognition results missing 'metrics.Recall@1'.")
        else:
            r1 = m["Recall@1"]
            if not _is_number(r1) or not (0.0 <= float(r1) <= 1.0):
                errors.append(f"Recall@1 out of [0, 1]: {r1!r}")
            if require_submittable:
                for k in ("AP", "F1_max"):
                    v = m.get(k)
                    if not _is_number(v) or not (0.0 <= float(v) <= 1.0):
                        errors.append(f"place_recognition metric '{k}' must be in [0, 1], got {v!r}")

    return len(errors) == 0, errors
