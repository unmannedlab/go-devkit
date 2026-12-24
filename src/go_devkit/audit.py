"""Release-gate dataset audit engine for The Great Outdoors (GO) Dataset (`go-devkit audit`)."""

from __future__ import annotations

import hashlib
import io
import json
import re
import tarfile
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation

from go_devkit.calibration import Calibration
from go_devkit.config import DataPaths
from go_devkit.ontology import Ontology
from go_devkit.registry import (
    REGISTRY_DIR,
    list_annotations,
    list_sequences,
    load_sequence_disjoint_split,
)

AUDIT_SCHEMA_VERSION = "1.0.0"

_ANNOTATOR_NOTE_PATTERNS = (
    re.compile(r"\bnot\s+a\b", re.IGNORECASE),
    re.compile(r"\bwrong\s+label\b", re.IGNORECASE),
    re.compile(r"\b(todo|fixme|xxx)\b", re.IGNORECASE),
    re.compile(r"\bnote:\s*", re.IGNORECASE),
    re.compile(r"\bcorrection:\s*", re.IGNORECASE),
)

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class AuditCheck:
    id: str
    phase: str
    status: str  # PASS | WARN | FAIL | NOT_RUN | NOT_APPLICABLE | EXPECTED_DEGRADED
    summary: str
    expected: Any = None
    observed: Any = None
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "phase": self.phase,
            "status": self.status,
            "summary": self.summary,
            "expected": self.expected,
            "observed": self.observed,
            "evidence": self.evidence,
        }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _audit_phase0_governance(workspace_root: Path | None) -> list[AuditCheck]:
    checks: list[AuditCheck] = []
    pkg_repo = Path(__file__).resolve().parent.parent.parent
    required = ["LICENSE", "NOTICE", "CITATION.cff"]
    missing = [f for f in required if not (pkg_repo / f).is_file()]
    checks.append(
        AuditCheck(
            id="phase0.license_and_citation",
            phase="phase0",
            status="PASS" if not missing else "FAIL",
            summary=(
                "First-party LICENSE, NOTICE, and CITATION.cff present in go-devkit."
                if not missing
                else f"Missing legal/citation artifacts: {missing}"
            ),
            expected=required,
            observed=[f for f in required if f not in missing],
        )
    )

    if workspace_root is None or not workspace_root.is_dir():
        checks.append(
            AuditCheck(
                id="phase0.workspace_credentials",
                phase="phase0",
                status="NOT_RUN",
                summary="Workspace root not provided for credential scan.",
            )
        )
        return checks

    secret_names = {"client_secret.json", "token.json", ".env", "id_rsa", "id_ed25519"}
    found_secrets: list[str] = []
    loose_perms: list[str] = []
    for p in sorted(workspace_root.rglob("*")):
        if not p.is_file():
            continue
        if any(part in (".git", ".venv", "vendor", "_site", "__pycache__") for part in p.parts):
            continue
        if p.name in secret_names:
            rel = str(p.relative_to(workspace_root))
            mode = p.stat().st_mode & 0o777
            found_secrets.append(f"{rel} (mode {oct(mode)})")
            if mode & 0o077:
                loose_perms.append(rel)

    checks.append(
        AuditCheck(
            id="phase0.workspace_credentials",
            phase="phase0",
            status="PASS" if not found_secrets else ("FAIL" if loose_perms else "WARN"),
            summary=(
                "No credential files found inside workspace."
                if not found_secrets
                else (
                    f"Found {len(found_secrets)} OAuth/credential file(s) inside workspace "
                    "(move outside workspace and rotate before publishing)."
                )
            ),
            expected="0 credential files inside publishable workspace",
            observed={"found": found_secrets, "group_or_world_readable": loose_perms},
            evidence=found_secrets,
        )
    )
    return checks


def _audit_zip_hygiene(paths: DataPaths, *, verify_registry_hashes: bool = True) -> AuditCheck:
    anns = list_annotations()
    if not paths.annotations_dir.is_dir():
        return AuditCheck(
            id="phase1.zip_hygiene",
            phase="phase1",
            status="NOT_RUN",
            summary=f"Annotations directory not found at {paths.annotations_dir}.",
        )

    per_zip: dict[str, Any] = {}
    any_appledouble = False
    any_hash_fail = False
    any_unsafe = False
    inspected = 0

    for pkg in anns:
        zp = paths.annotations_dir / pkg.filename
        if not zp.is_file():
            continue
        inspected += 1
        actual_size = zp.stat().st_size
        actual_sha = _sha256_file(zp)
        hash_ok = (pkg.sha256 is None or actual_sha == pkg.sha256) and (
            pkg.size_bytes is None or actual_size == pkg.size_bytes
        )
        if verify_registry_hashes and not hash_ok:
            any_hash_fail = True

        appledouble = 0
        unsafe = 0
        total_members = 0
        dup_names = 0
        corrupt_member: str | None = None
        seen: set[str] = set()
        with zipfile.ZipFile(zp, "r") as zf:
            for info in zf.infolist():
                total_members += 1
                nm = info.filename
                if nm in seen:
                    dup_names += 1
                seen.add(nm)
                parts = Path(nm).parts
                if "__MACOSX" in parts or Path(nm).name.startswith("._"):
                    appledouble += 1
                if nm.startswith("/") or ".." in parts:
                    unsafe += 1
            corrupt_member = zf.testzip()
        if appledouble > 0:
            any_appledouble = True
        if unsafe > 0 or dup_names > 0 or corrupt_member is not None:
            any_unsafe = True

        per_zip[pkg.filename] = {
            "size_bytes": actual_size,
            "sha256": actual_sha,
            "sha256_matches_registry": hash_ok if verify_registry_hashes else None,
            "total_members": total_members,
            "appledouble_members": appledouble,
            "duplicate_members": dup_names,
            "unsafe_paths": unsafe,
            "corrupt_crc_member": corrupt_member,
        }

    if inspected == 0:
        return AuditCheck(
            id="phase1.zip_hygiene",
            phase="phase1",
            status="NOT_RUN",
            summary="No annotation ZIP files present locally.",
        )

    status = "FAIL" if (any_hash_fail or any_unsafe or any_appledouble) else "PASS"
    hash_label = (
        "SKIPPED (remediated staging)"
        if not verify_registry_hashes
        else ("OK" if not any_hash_fail else "MISMATCH")
    )
    return AuditCheck(
        id="phase1.zip_hygiene",
        phase="phase1",
        status=status,
        summary=(
            f"Inspected {inspected} annotation ZIPs: checksums={hash_label}, "
            f"AppleDouble clutter={'FOUND (repackage recommended)' if any_appledouble else 'none'}."
        ),
        expected={"sha256_matches_registry": True if verify_registry_hashes else "skipped", "appledouble_members": 0, "unsafe_paths": 0},
        observed=per_zip,
    )


def _audit_raw_segmentation_package(
    pkg_dir: Path,
    *,
    pkg_label: str,
    ont: Ontology,
) -> tuple[list[AuditCheck], dict[str, list[tuple[str, int, str]]]]:
    """Audit raw segmentation images/masks/masks_color independently of devkit remapping.

    Returns (checks, split_records) where split_records[split] = [(stem, timestamp_ns, pixel_sha256)].
    """
    checks: list[AuditCheck] = []
    split_records: dict[str, list[tuple[str, int, str]]] = {}
    valid_raw_ids = {c.raw_id for c in ont.classes}
    color_lut = np.zeros((256, 3), dtype=np.uint8)
    for cls in ont.classes:
        color_lut[cls.raw_id] = np.array(cls.color, dtype=np.uint8)

    sub = pkg_dir / pkg_label
    base = sub if sub.is_dir() else pkg_dir
    if not (base / "images").is_dir() or not (base / "masks").is_dir():
        return [
            AuditCheck(
                id=f"phase1.{pkg_label}_raw",
                phase="phase1",
                status="NOT_RUN",
                summary=f"Extracted {pkg_label} directory not found at {base}.",
            )
        ], {}

    counts: dict[str, dict[str, int]] = {}
    bad_dims: list[str] = []
    unknown_id_files: list[dict[str, Any]] = []
    corrupt_files: list[str] = []
    manifest_mismatches: list[str] = []
    img_modes: Counter[str] = Counter()
    img_sizes: Counter[str] = Counter()
    color_mismatch_frames = 0
    color_missing_frames = 0
    color_checked_frames = 0
    has_masks_color_dir = (base / "masks_color").is_dir()
    per_split_class_pixels: dict[str, Counter[int]] = {}
    per_split_class_images: dict[str, Counter[int]] = {}

    for sp in ("train", "val", "test"):
        im_dir = base / "images" / sp
        mk_dir = base / "masks" / sp
        mc_dir = base / "masks_color" / sp
        man_p = base / f"{sp}.txt"

        im_files = {
            p.stem: p
            for p in sorted(im_dir.iterdir())
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _IMAGE_EXTS
        } if im_dir.is_dir() else {}
        mk_files = {
            p.stem: p
            for p in sorted(mk_dir.iterdir())
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _IMAGE_EXTS
        } if mk_dir.is_dir() else {}

        counts[sp] = {"images": len(im_files), "masks": len(mk_files)}
        if set(im_files.keys()) != set(mk_files.keys()):
            manifest_mismatches.append(
                f"{sp}: images({len(im_files)}) != masks({len(mk_files)})"
            )
        if man_p.is_file():
            raw_lines = [
                ln.strip()
                for ln in man_p.read_text(encoding="utf-8", errors="ignore").splitlines()
                if ln.strip()
            ]
            if len(raw_lines) != len(set(raw_lines)):
                manifest_mismatches.append(
                    f"{sp}.txt contains {len(raw_lines) - len(set(raw_lines))} duplicate line(s)"
                )
            expected_rels = {f"images/{sp}/{p.name}" for p in im_files.values()}
            if set(raw_lines) != expected_rels:
                manifest_mismatches.append(
                    f"{sp}.txt exact paths ({len(raw_lines)}) != images/{sp} ({len(expected_rels)})"
                )
        else:
            manifest_mismatches.append(f"{sp}.txt missing")

        pix_cnt: Counter[int] = Counter()
        img_cnt: Counter[int] = Counter()
        recs: list[tuple[str, int, str]] = []

        for stem in sorted(set(im_files.keys()) & set(mk_files.keys())):
            im_p = im_files[stem]
            mk_p = mk_files[stem]
            try:
                with Image.open(im_p) as im:
                    im_size = im.size
                    img_modes[im.mode] += 1
                    img_sizes[f"{im_size[0]}x{im_size[1]}"] += 1
                    im_arr = np.asarray(im)
                    pix_hash = hashlib.sha256(im_arr.tobytes()).hexdigest()
                with Image.open(mk_p) as mk:
                    mk_size = mk.size
                    mk_arr = np.asarray(mk)
            except Exception as exc:
                corrupt_files.append(f"{sp}/{stem}: {exc}")
                continue

            if im_size != mk_size or mk_arr.ndim != 2:
                bad_dims.append(f"{sp}/{stem}: img={im_size}, mask={mk_size}, ndim={mk_arr.ndim}")

            vals, vcnts = np.unique(mk_arr, return_counts=True)
            unknown = [int(v) for v in vals if int(v) not in valid_raw_ids]
            if unknown:
                unknown_id_files.append({"file": f"{sp}/{stem}.png", "unknown_ids": unknown})
            for v, c in zip(vals.tolist(), vcnts.tolist()):
                pix_cnt[int(v)] += int(c)
                img_cnt[int(v)] += 1

            # Check full-array masks_color parity against authoritative ontology palette
            mc_p = mc_dir / f"{stem}.png"
            if has_masks_color_dir:
                color_checked_frames += 1
                if not mc_p.is_file():
                    color_missing_frames += 1
                else:
                    with Image.open(mc_p) as mc:
                        mc_arr = np.asarray(mc)[..., :3]
                    if mk_arr.dtype == np.uint8 and not unknown:
                        expected_rgb = color_lut[mk_arr]
                        if mc_arr.shape != expected_rgb.shape or not np.array_equal(mc_arr, expected_rgb):
                            color_mismatch_frames += 1
                    else:
                        color_mismatch_frames += 1

            ts_ns = int(stem) if stem.isdigit() else 0
            recs.append((stem, ts_ns, pix_hash))

        per_split_class_pixels[sp] = pix_cnt
        per_split_class_images[sp] = img_cnt
        split_records[sp] = recs

    raw_ok = not (corrupt_files or bad_dims or unknown_id_files or manifest_mismatches)
    checks.append(
        AuditCheck(
            id=f"phase1.{pkg_label}_raw_integrity",
            phase="phase1",
            status="PASS" if raw_ok else "FAIL",
            summary=(
                f"{pkg_label}: {sum(c['images'] for c in counts.values())} paired samples; "
                f"corrupt={len(corrupt_files)}, bad_dims={len(bad_dims)}, "
                f"unknown_raw_ids={len(unknown_id_files)}, manifest_mismatches={len(manifest_mismatches)}."
            ),
            expected={"corrupt": 0, "bad_dims": 0, "unknown_raw_ids": 0, "manifest_mismatches": 0},
            observed={
                "splits": counts,
                "image_modes": dict(img_modes),
                "image_sizes": dict(img_sizes),
                "corrupt": len(corrupt_files),
                "bad_dims": len(bad_dims),
                "unknown_raw_ids": len(unknown_id_files),
            },
            evidence=(corrupt_files + bad_dims + manifest_mismatches)[:10],
        )
    )

    if len(img_modes) > 1:
        checks.append(
            AuditCheck(
                id=f"phase1.{pkg_label}_image_mode_heterogeneity",
                phase="phase1",
                status="WARN",
                summary=f"{pkg_label} mixes multiple image channel modes: {dict(img_modes)}.",
                expected="Uniform image mode across splits (or explicit documentation)",
                observed=dict(img_modes),
            )
        )

    if color_checked_frames > 0:
        bad_color_total = color_mismatch_frames + color_missing_frames
        checks.append(
            AuditCheck(
                id=f"phase1.{pkg_label}_masks_color_palette_parity",
                phase="phase1",
                status="PASS" if bad_color_total == 0 else "WARN",
                summary=(
                    f"{pkg_label} masks_color full-array parity matches ontology.yaml on "
                    f"{color_checked_frames - bad_color_total}/{color_checked_frames} frames "
                    f"(mismatched={color_mismatch_frames}, missing={color_missing_frames})."
                ),
                expected={"mismatched_frames": 0, "missing_frames": 0},
                observed={
                    "checked_frames": color_checked_frames,
                    "mismatched_frames": color_mismatch_frames,
                    "missing_frames": color_missing_frames,
                },
            )
        )

    # Check rare/missing classes per split
    rare_notes: list[str] = []
    for sp in ("train", "val", "test"):
        for cls in ont.classes:
            if cls.raw_id == 0:
                continue
            px = per_split_class_pixels[sp].get(cls.raw_id, 0)
            ni = per_split_class_images[sp].get(cls.raw_id, 0)
            if px == 0:
                rare_notes.append(f"{sp}:{cls.name}(id={cls.raw_id}) absent")
            elif px < 10_000 or ni < 5:
                rare_notes.append(f"{sp}:{cls.name}(id={cls.raw_id}) low support ({ni} imgs, {px} px)")

    checks.append(
        AuditCheck(
            id=f"phase2.{pkg_label}_class_support",
            phase="phase2",
            status="PASS" if not rare_notes else "WARN",
            summary=(
                f"{pkg_label}: {len(rare_notes)} split-class combinations are absent or below rare-class support threshold."
            ),
            expected="All non-void classes present with >=10,000 px and >=5 images per split",
            observed={"flagged_count": len(rare_notes)},
            evidence=rare_notes[:15],
        )
    )

    # Audit bag_split_report.json internal consistency if present
    bsr_p = base / "bag_split_report.json"
    if bsr_p.is_file():
        bsr = json.loads(bsr_p.read_text(encoding="utf-8"))
        sec_key = "segmentation" if pkg_label == "rgb_segmentation" else "lwir"
        sec = bsr.get(sec_key, {})
        bsr_issues: list[str] = []
        split_bags: dict[str, set[str]] = {}
        for sp in ("train", "val", "test"):
            sp_d = sec.get(sp, {})
            rep_cnt = sp_d.get("count")
            src_sum = sum(sp_d.get("sources", {}).values()) if isinstance(sp_d.get("sources"), dict) else None
            cam_sum = sum(sp_d.get("cameras", {}).values()) if isinstance(sp_d.get("cameras"), dict) else None
            bag_sum = sum(sp_d.get("bags", {}).values()) if isinstance(sp_d.get("bags"), dict) else None
            if isinstance(sp_d.get("bags"), dict):
                split_bags[sp] = set(sp_d["bags"].keys())
            if rep_cnt != counts[sp]["images"]:
                bsr_issues.append(f"{sp}: report count={rep_cnt} != disk={counts[sp]['images']}")
            if src_sum is not None and rep_cnt != src_sum:
                bsr_issues.append(f"{sp}: report count={rep_cnt} != sum(sources)={src_sum}")
            if cam_sum is not None and rep_cnt != cam_sum:
                bsr_issues.append(f"{sp}: report count={rep_cnt} != sum(cameras)={cam_sum}")
            if bag_sum is not None and rep_cnt != bag_sum:
                bsr_issues.append(f"{sp}: report count={rep_cnt} != sum(bags)={bag_sum}")
        # Verify claimed bag disjointness when allow_val_test_bag_overlap is False
        allow_overlap = bsr.get("split_strategy", {}).get(
            "allow_val_test_bag_overlap", bsr.get("allow_val_test_bag_overlap", True)
        )
        if allow_overlap is False and split_bags:
            for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
                shared = sorted(split_bags.get(a, set()) & split_bags.get(b, set()))
                if shared:
                    bsr_issues.append(f"shared bags between {a} and {b}: {shared}")
        checks.append(
            AuditCheck(
                id=f"phase1.{pkg_label}_bag_split_report_consistency",
                phase="phase1",
                status="PASS" if not bsr_issues else "WARN",
                summary=(
                    f"bag_split_report.json ({sec_key}) internally consistent."
                    if not bsr_issues
                    else f"bag_split_report.json ({sec_key}) has {len(bsr_issues)} internal count discrepancy(ies)."
                ),
                expected="count == disk_count == sum(sources) == sum(cameras)",
                observed={"issues": bsr_issues},
                evidence=bsr_issues,
            )
        )

    return checks, split_records


def _audit_refined_lwir(paths: DataPaths, ont: Ontology) -> list[AuditCheck]:
    ref_dir = paths.find_annotation_dir("lwir_segmentation_refined")
    lwir_dir = paths.find_annotation_dir("lwir_segmentation")
    if ref_dir is None or lwir_dir is None:
        return [
            AuditCheck(
                id="phase1.lwir_refined_raw",
                phase="phase1",
                status="NOT_RUN",
                summary="Refined LWIR or base LWIR directory not found locally.",
            )
        ]

    base_lwir = lwir_dir / "lwir_segmentation" if (lwir_dir / "lwir_segmentation").is_dir() else lwir_dir
    valid_raw_ids = {c.raw_id for c in ont.classes}

    total = 0
    matched = 0
    bad_dims: list[str] = []
    unknown_details: list[dict[str, Any]] = []
    total_unknown_pixels = 0
    agree_pixels = 0
    total_pixels = 0
    high_delta_frames: list[str] = []

    for sp in ("train", "val", "test"):
        sp_masks = sorted(
            p
            for p in ref_dir.rglob("*.png")
            if not p.name.startswith(".") and p.parent.name.lower() == sp
        )
        for rp in sp_masks:
            total += 1
            bp_im = base_lwir / "images" / sp / rp.name
            bp_mk = base_lwir / "masks" / sp / rp.name
            if bp_im.is_file() and bp_mk.is_file():
                matched += 1
            else:
                continue

            rm = np.asarray(Image.open(rp))
            bm = np.asarray(Image.open(bp_mk))
            if rm.shape != bm.shape:
                bad_dims.append(f"{sp}/{rp.name}: refined={rm.shape} != base={bm.shape}")
                continue

            vals, cnts = np.unique(rm, return_counts=True)
            unk = {int(v): int(c) for v, c in zip(vals.tolist(), cnts.tolist()) if int(v) not in valid_raw_ids}
            if unk:
                total_unknown_pixels += sum(unk.values())
                unknown_details.append({"file": f"{sp}/{rp.name}", "unknown_id_pixels": unk})

            eq = int(np.sum(rm == bm))
            agree_pixels += eq
            total_pixels += int(rm.size)
            frac_diff = 1.0 - (eq / float(rm.size))
            if frac_diff > 0.50:
                high_delta_frames.append(f"{sp}/{rp.name} (changed={frac_diff:.1%})")

    ok = (matched == total) and not bad_dims and not unknown_details
    return [
        AuditCheck(
            id="phase1.lwir_refined_raw_integrity",
            phase="phase1",
            status="PASS" if ok else "FAIL",
            summary=(
                f"Refined LWIR: {matched}/{total} same-split matches; "
                f"{len(unknown_details)} mask(s) contain {total_unknown_pixels} pixels of unknown raw ID(s); "
                f"overall pixel agreement with projected LWIR={agree_pixels / max(total_pixels, 1):.4f}."
            ),
            expected={"matched_ratio": 1.0, "unknown_raw_id_files": 0, "bad_dims": 0},
            observed={
                "total_refined_masks": total,
                "matched_same_split": matched,
                "unknown_raw_id_files": len(unknown_details),
                "unknown_raw_id_pixels": total_unknown_pixels,
                "projected_vs_refined_pixel_agreement": round(agree_pixels / max(total_pixels, 1), 6),
                "high_change_frames_gt_50pct": len(high_delta_frames),
            },
            evidence=(
                [f"{d['file']}: {d['unknown_id_pixels']}" for d in unknown_details]
                + [f"high_delta: {x}" for x in high_delta_frames[:10]]
            ),
        )
    ]


def _audit_captions_raw(paths: DataPaths) -> tuple[list[AuditCheck], dict[str, list[tuple[str, int, str]]]]:
    cap_dir = paths.find_annotation_dir("rgb_caption")
    if cap_dir is None:
        return [
            AuditCheck(
                id="phase1.captions_raw",
                phase="phase1",
                status="NOT_RUN",
                summary="RGB caption directory not found locally.",
            )
        ], {}

    base = cap_dir / "rgb_caption" if (cap_dir / "rgb_caption").is_dir() else cap_dir
    counts: dict[str, int] = {}
    missing_triplets: list[str] = []
    annotator_notes: list[str] = []
    missing_terminal_punct: list[str] = []
    short_texts: dict[str, list[str]] = {}
    long_texts: dict[str, list[str]] = {}
    split_records: dict[str, list[tuple[str, int, str]]] = {}

    for sp in ("train", "val", "test"):
        man_p = base / f"{sp}.txt"
        if not man_p.is_file():
            missing_triplets.append(f"{sp}.txt missing")
            counts[sp] = 0
            split_records[sp] = []
            continue
        raw_lines = [
            ln.strip()
            for ln in man_p.read_text(encoding="utf-8", errors="ignore").splitlines()
            if ln.strip()
        ]
        if len(raw_lines) != len(set(raw_lines)):
            missing_triplets.append(f"{sp}.txt has duplicate entries")
        stems = [Path(ln).stem for ln in raw_lines]
        counts[sp] = len(stems)
        recs: list[tuple[str, int, str]] = []
        for ln, stem in zip(raw_lines, stems):
            im_p = base / ln
            if not im_p.is_file():
                missing_triplets.append(f"{sp}/{ln} (missing image path)")
                continue
            sf = base / "short_captions" / sp / f"{stem}.txt"
            lf = base / "long_captions" / sp / f"{stem}.txt"
            if not (sf.is_file() and lf.is_file()):
                missing_triplets.append(f"{sp}/{stem}")
                continue
            s_txt = sf.read_text(encoding="utf-8").strip()
            l_txt = lf.read_text(encoding="utf-8").strip()
            if not s_txt or not l_txt:
                missing_triplets.append(f"{sp}/{stem} (empty)")
                continue

            for kind, txt in (("short", s_txt), ("long", l_txt)):
                for pat in _ANNOTATOR_NOTE_PATTERNS:
                    if pat.search(txt):
                        annotator_notes.append(f"{kind}/{sp}/{stem}.txt: {txt[:140]}")
                        break
                if txt and txt[-1] not in ".!?\"'":
                    missing_terminal_punct.append(f"{kind}/{sp}/{stem}.txt")

            short_texts.setdefault(s_txt.lower(), []).append(f"{sp}/{stem}")
            long_texts.setdefault(l_txt.lower(), []).append(f"{sp}/{stem}")
            ts_ns = int(stem) if stem.isdigit() else 0
            with Image.open(im_p) as im:
                pix_hash = hashlib.sha256(np.asarray(im).tobytes()).hexdigest()
            recs.append((stem, ts_ns, pix_hash))
        split_records[sp] = recs

    cross_split_reused_short = [
        (txt[:80], occ)
        for txt, occ in short_texts.items()
        if len({o.split("/")[0] for o in occ}) > 1
    ]
    cross_split_reused_long = [
        (txt[:80], occ)
        for txt, occ in long_texts.items()
        if len({o.split("/")[0] for o in occ}) > 1
    ]

    status = "FAIL" if (missing_triplets or annotator_notes) else ("WARN" if (missing_terminal_punct or cross_split_reused_short) else "PASS")
    return [
        AuditCheck(
            id="phase1.captions_raw_integrity",
            phase="phase1",
            status=status,
            summary=(
                f"Captions: {sum(counts.values())} triplets ({counts}); missing={len(missing_triplets)}, "
                f"potential_annotator_notes={len(annotator_notes)}, "
                f"missing_terminal_punct={len(missing_terminal_punct)}, "
                f"cross_split_reused_short={len(cross_split_reused_short)}."
            ),
            expected={"missing_triplets": 0, "annotator_notes": 0},
            observed={
                "splits": counts,
                "missing_triplets": len(missing_triplets),
                "annotator_notes": len(annotator_notes),
                "missing_terminal_punct": len(missing_terminal_punct),
                "cross_split_reused_short": len(cross_split_reused_short),
                "cross_split_reused_long": len(cross_split_reused_long),
            },
            evidence=(
                missing_triplets
                + annotator_notes
                + [f"reused_short: {txt} -> {occ}" for txt, occ in cross_split_reused_short[:5]]
            )[:15],
        )
    ], split_records


def _audit_split_leakage(
    label: str,
    split_records: dict[str, list[tuple[str, int, str]]],
    *,
    min_gap_s: float = 300.0,
) -> list[AuditCheck]:
    if not split_records:
        return []

    # 1. Exact decoded-pixel SHA-256 duplicates across splits
    hash_to_splits: dict[str, list[str]] = {}
    for sp, recs in split_records.items():
        for stem, _ts, h in recs:
            hash_to_splits.setdefault(h, []).append(f"{sp}/{stem}")
    cross_dups = [occ for occ in hash_to_splits.values() if len({o.split("/")[0] for o in occ}) > 1]

    # 2. Symmetric temporal proximity leakage across all split pairs
    def _within_window(src_sp: str, ref_sps: tuple[str, ...], window_s: float) -> tuple[int, float | None]:
        ref_ts = np.sort(
            np.array(
                [ts for sp in ref_sps for _, ts, _ in split_records.get(sp, []) if ts > 0],
                dtype=np.int64,
            )
        )
        if ref_ts.size == 0:
            return 0, None
        win_ns = int(window_s * 1e9)
        hits = 0
        min_gap_ns: int | None = None
        for _, ts, _ in split_records.get(src_sp, []):
            if ts <= 0:
                continue
            pos = int(np.searchsorted(ref_ts, ts))
            best = min(
                abs(int(ref_ts[pos - 1]) - ts) if pos > 0 else 10**18,
                abs(int(ref_ts[pos]) - ts) if pos < ref_ts.size else 10**18,
            )
            if min_gap_ns is None or best < min_gap_ns:
                min_gap_ns = best
            if best <= win_ns:
                hits += 1
        return hits, (None if min_gap_ns is None else min_gap_ns / 1e9)

    test_n = len(split_records.get("test", []))
    val_n = len(split_records.get("val", []))
    t2v_gap, g_t2v = _within_window("test", ("val",), min_gap_s)
    v2tr_gap, g_v2tr = _within_window("val", ("train",), min_gap_s)
    t2tr_gap, g_t2tr = _within_window("test", ("train",), min_gap_s)
    t2v_30s, _ = _within_window("test", ("val",), 30.0)
    v2tr_30s, _ = _within_window("val", ("train",), 30.0)
    t2tr_30s, _ = _within_window("test", ("train",), 30.0)

    gaps = [g for g in (g_t2v, g_v2tr, g_t2tr) if g is not None]
    global_min_gap = round(min(gaps), 3) if gaps else None

    has_leak = bool(cross_dups) or (t2v_gap > 0) or (v2tr_gap > 0) or (t2tr_gap > 0)
    return [
        AuditCheck(
            id=f"phase2.{label}_split_independence",
            phase="phase2",
            status="FAIL" if has_leak else "PASS",
            summary=(
                f"{label}: exact_cross_split_dups={len(cross_dups)}, "
                f"within_{int(min_gap_s)}s(test->val={t2v_gap}/{test_n}, val->train={v2tr_gap}/{val_n}, "
                f"test->train={t2tr_gap}/{test_n}), min_cross_split_gap={global_min_gap}s."
            ),
            expected={"exact_cross_split_dups": 0, f"within_{int(min_gap_s)}s_cross_split": 0},
            observed={
                "exact_cross_split_dups": len(cross_dups),
                "min_gap_threshold_s": min_gap_s,
                "observed_min_cross_split_gap_s": global_min_gap,
                f"test_within_{int(min_gap_s)}s_of_val": f"{t2v_gap}/{test_n}",
                f"val_within_{int(min_gap_s)}s_of_train": f"{v2tr_gap}/{val_n}",
                f"test_within_{int(min_gap_s)}s_of_train": f"{t2tr_gap}/{test_n}",
                "test_within_30s_of_val": f"{t2v_30s}/{test_n}",
                "val_within_30s_of_train": f"{v2tr_30s}/{val_n}",
                "test_within_30s_of_train": f"{t2tr_30s}/{test_n}",
            },
            evidence=[str(d) for d in cross_dups[:10]],
        )
    ]


def _audit_cross_modal_split_consistency(
    rgb_recs: dict[str, list[tuple[str, int, str]]],
    lwir_recs: dict[str, list[tuple[str, int, str]]],
    cap_recs: dict[str, list[tuple[str, int, str]]],
) -> list[AuditCheck]:
    """Verify cross-modal split parity (RGB<->Captions exact stems, RGB<->LWIR simultaneous frames, & registry intervals)."""
    if not (rgb_recs or lwir_recs or cap_recs):
        return []

    mismatches: list[str] = []
    rgb_sp_by_stem = {stem: sp for sp, recs in rgb_recs.items() for stem, _, _ in recs}
    cap_sp_by_stem = {stem: sp for sp, recs in cap_recs.items() for stem, _, _ in recs}

    # 1. Shared stems between RGB segmentation and RGB captions must share identical split
    for stem in sorted(set(rgb_sp_by_stem) & set(cap_sp_by_stem)):
        if rgb_sp_by_stem[stem] != cap_sp_by_stem[stem]:
            mismatches.append(f"rgb_vs_caption stem {stem}: rgb={rgb_sp_by_stem[stem]} != cap={cap_sp_by_stem[stem]}")

    # 2. Simultaneous RGB <-> LWIR frames (within 0.5 s) must share identical split
    if rgb_recs and lwir_recs:
        rgb_pairs = sorted((ts, sp, stem) for sp, recs in rgb_recs.items() for stem, ts, _ in recs if ts > 0)
        rgb_ts_arr = np.array([p[0] for p in rgb_pairs], dtype=np.int64)
        for sp, recs in lwir_recs.items():
            for stem, ts, _ in recs:
                if ts <= 0 or rgb_ts_arr.size == 0:
                    continue
                pos = int(np.searchsorted(rgb_ts_arr, ts))
                cands = []
                if pos > 0:
                    cands.append((abs(int(rgb_ts_arr[pos - 1]) - ts), rgb_pairs[pos - 1]))
                if pos < rgb_ts_arr.size:
                    cands.append((abs(int(rgb_ts_arr[pos]) - ts), rgb_pairs[pos]))
                dt_ns, (_, rgb_sp, rgb_stem) = min(cands, key=lambda x: x[0])
                if dt_ns <= 500_000_000 and rgb_sp != sp:
                    mismatches.append(
                        f"rgb_vs_lwir sync ({dt_ns / 1e6:.1f}ms): lwir={sp}/{stem} != rgb={rgb_sp}/{rgb_stem}"
                    )

    # 3. Validate against bundled sequence_disjoint.yaml session intervals
    reg_split = load_sequence_disjoint_split()
    intervals = reg_split.get("session_intervals_ns", [])
    reg_mismatches = 0
    for mod_name, recs_d in (("rgb", rgb_recs), ("lwir", lwir_recs), ("caption", cap_recs)):
        for sp, recs in recs_d.items():
            for stem, ts, _ in recs:
                if ts <= 0:
                    continue
                matched_iv = next(
                    (iv for iv in intervals if int(iv["t_min_ns"]) <= ts <= int(iv["t_max_ns"])),
                    None,
                )
                if matched_iv is not None and matched_iv["split"] != sp:
                    reg_mismatches += 1
                    if len(mismatches) < 20:
                        mismatches.append(
                            f"registry_interval({mod_name}): {sp}/{stem} != {matched_iv['split']} ({matched_iv['name']})"
                        )

    return [
        AuditCheck(
            id="phase2.cross_modal_split_consistency",
            phase="phase2",
            status="PASS" if not mismatches else "FAIL",
            summary=(
                "Cross-modal RGB/LWIR/Caption split membership is 100% consistent and matches sequence_disjoint.yaml."
                if not mismatches
                else f"Found {len(mismatches)} cross-modal or registry split mismatch(es)."
            ),
            expected={"cross_modal_mismatches": 0, "registry_interval_mismatches": 0},
            observed={"mismatches": len(mismatches), "registry_interval_mismatches": reg_mismatches},
            evidence=mismatches[:15],
        )
    ]


def _audit_local_radar_archives(
    radar_dirs: list[Path],
    *,
    sample_scans_per_archive: int = 12,
) -> list[AuditCheck]:
    archives: list[tuple[str, Path]] = []
    for d in radar_dirs:
        if d.is_dir():
            for p in sorted(d.glob("*.bag.tar.gz")):
                archives.append((d.name, p))
    if not archives:
        return [
            AuditCheck(
                id="phase4.local_radar_archives",
                phase="phase4",
                status="NOT_RUN",
                summary="No local radar `.bag.tar.gz` archives found to audit.",
            )
        ]

    results: dict[str, Any] = {}
    bad_row_spans: list[str] = []
    bad_shapes: list[str] = []
    low_valid_clean: list[str] = []

    seq_by_bag = {s.bag: s for s in list_sequences()}
    for tag, tgz in archives:
        key = f"{tag}/{tgz.name}"
        bag_name = tgz.name.removesuffix(".tar.gz")
        seq_meta = seq_by_bag.get(bag_name)
        is_known_loss = seq_meta is not None and ("radar_partial_packet_loss" in seq_meta.known_issues)

        with tarfile.open(tgz, "r|*") as tf:
            row_spans_us: list[int] = []
            valid_fracs: list[float] = []
            bad_flags = 0
            bad_ticks = 0
            sampled = 0
            for m in tf:
                if not m.isfile() or not m.name.endswith(".png"):
                    continue
                fh = tf.extractfile(m)
                if fh is None:
                    continue
                raw = fh.read()
                arr = np.asarray(Image.open(io.BytesIO(raw)).convert("L"), dtype=np.uint8)
                sampled += 1
                if arr.shape != (400, 6011):
                    bad_shapes.append(f"{key}/{Path(m.name).name}: shape={arr.shape}")
                else:
                    col10 = arr[:, 10]
                    if not np.all((col10 == 0) | (col10 == 255)):
                        bad_flags += 1
                    valid_fracs.append(float(np.mean(col10 == 255)))
                    ticks = np.ascontiguousarray(arr[:, 8:10]).view("<u2").reshape(400)
                    if np.any(ticks[col10 == 255] >= 5600):
                        bad_ticks += 1
                    row_ts = np.ascontiguousarray(arr[:, :8]).view("<u8").reshape(400)
                    if int(row_ts[-1]) > 10**15 and int(row_ts[0]) > 10**15:
                        row_spans_us.append(int(row_ts[-1]) - int(row_ts[0]))
                if sampled >= sample_scans_per_archive:
                    break
            if sampled == 0:
                bad_shapes.append(f"{key}: 0 PNGs")
                continue

        med_span = int(np.median(row_spans_us)) if row_spans_us else None
        med_valid = round(float(np.median(valid_fracs)), 4) if valid_fracs else 0.0
        is_legacy_raw_zero = (med_span == 0) and ("synced" not in tag.lower())
        if med_span is not None and abs(med_span - 250_000) > 1_000 and not is_legacy_raw_zero:
            bad_row_spans.append(f"{key}: median_row_span={med_span} us (expected 250000 +- 1000)")
        if not is_known_loss and med_valid < 0.90:
            low_valid_clean.append(f"{key}: median_valid_frac={med_valid}")

        results[key] = {
            "sampled": sampled,
            "size_bytes": tgz.stat().st_size,
            "median_valid_fraction": med_valid,
            "median_row_span_us": med_span,
            "legacy_raw_zero_row_timestamps": is_legacy_raw_zero,
            "bad_flags": bad_flags,
            "bad_ticks": bad_ticks,
            "known_packet_loss": is_known_loss,
        }

    status = "FAIL" if (bad_row_spans or bad_shapes or low_valid_clean) else "PASS"
    return [
        AuditCheck(
            id="phase4.local_radar_archives",
            phase="phase4",
            status=status,
            summary=(
                f"Audited {len(archives)} local radar archives: bad_shapes={len(bad_shapes)}, "
                f"bad_row_spans={len(bad_row_spans)}, unexpected_low_valid={len(low_valid_clean)}."
            ),
            expected={"shape": [400, 6011], "row_span_us": "250000 +- 1000", "clean_valid_frac": ">=0.90"},
            observed=results,
            evidence=(bad_shapes + bad_row_spans + low_valid_clean)[:15],
        )
    ]


def _audit_calibrations_and_website(website_root: Path | None) -> list[AuditCheck]:
    checks: list[AuditCheck] = []
    cal_errors: list[str] = []

    for camp in ("2024", "2025"):
        c = Calibration.from_campaign(camp)
        # Validate T_lidar_radar SE(3) + quaternion/RPY/matrix agreement
        T = c.T_lidar_radar
        det_r = float(np.linalg.det(T[:3, :3]))
        if abs(det_r - 1.0) > 1e-5:
            cal_errors.append(f"calib_{camp}: det(R_lidar_radar)={det_r}")
        q = np.asarray(c.raw["radar"]["T_lidar_radar"]["quaternion_xyzw"], dtype=np.float64)
        if abs(float(np.linalg.norm(q)) - 1.0) > 1e-5:
            cal_errors.append(f"calib_{camp}: |q_lidar_radar|={np.linalg.norm(q)}")
        R_q = Rotation.from_quat(q).as_matrix()
        if not np.allclose(R_q, T[:3, :3], atol=1e-4):
            cal_errors.append(f"calib_{camp}: quaternion vs matrix_4x4 mismatch")

        # Check the resolved plate pose, including the two late Jan 23 recordings.
        for seq in list_sequences(campaign=camp):
            try:
                active = Calibration.for_sequence(seq.name)
                plate = active.get_transform("lester/sensor_plate_link", active.reference_frame)
                if not np.allclose(plate @ T, active.T_sensor_plate_radar, atol=1e-5):
                    cal_errors.append(f"{seq.name}: radar plate composition mismatch")
                gps = active.rtk_gps
                xyz = plate[:3, :3] @ gps.lever_arm_in_lidar_xyz_m + plate[:3, 3]
                if not np.allclose(xyz, gps.lever_arm_in_sensor_plate_xyz_m, atol=1e-5):
                    cal_errors.append(f"{seq.name}: GPS plate composition mismatch")
                for camera in ("stereo_left", "stereo_right", "rear_center", "lwir_front"):
                    active.get_transform(f"lester/{camera}_link", active.reference_frame)
            except (ValueError, KeyError, RuntimeError) as exc:
                cal_errors.append(f"{seq.name}: {exc}")

        if website_root is not None:
            site_cal = website_root / "calibration" / f"calib_{camp}.yaml"
            reg_cal = REGISTRY_DIR / f"calib_{camp}.yaml"
            if not site_cal.is_file():
                cal_errors.append(f"calib_{camp}.yaml missing from website at {site_cal}")
            elif site_cal.read_bytes() != reg_cal.read_bytes():
                cal_errors.append(f"calib_{camp}.yaml differs between website and go-devkit registry")

    checks.append(
        AuditCheck(
            id="phase5.calibration_structure_and_parity",
            phase="phase5",
            status="PASS" if not cal_errors else "FAIL",
            summary=(
                "2024 & 2025 calibrations pass SE(3), composition, and website-to-devkit byte parity."
                if not cal_errors
                else f"Calibration structural/parity issues: {len(cal_errors)}"
            ),
            expected="Finite SE(3), det=1, composition <=1mm, byte parity with site",
            observed={"errors": cal_errors},
            evidence=cal_errors,
        )
    )

    if website_root is not None and website_root.is_dir():
        site_issues: list[str] = []
        ann_md = website_root / "annotation.md"
        if ann_md.is_file() and "Twenty-two classes" in ann_md.read_text(encoding="utf-8"):
            site_issues.append("annotation.md heading says 'Twenty-two classes' while listing 23 classes")
        gl_p = website_root / "google_link.json"
        if gl_p.is_file():
            gl = json.loads(gl_p.read_text(encoding="utf-8"))
            ann_names = {a["name"] for a in gl.get("annotations", [])}
            if "go_lwir_segmentation_refined.zip" not in ann_names:
                site_issues.append("google_link.json omits go_lwir_segmentation_refined.zip")
            drive_bags = [b["name"] for b in gl.get("bags", []) if "drive.google.com" in b.get("link", "")]
            if drive_bags:
                site_issues.append(f"{len(drive_bags)}/17 raw bags still point to Google Drive (not yet on HF bucket)")
        checks.append(
            AuditCheck(
                id="phase6.website_and_manifest_parity",
                phase="phase6",
                status="PASS" if not site_issues else "WARN",
                summary=(
                    "Website documentation and download manifests match go-devkit."
                    if not site_issues
                    else f"Found {len(site_issues)} website/manifest parity item(s)."
                ),
                observed={"issues": site_issues},
                evidence=site_issues,
            )
        )
    else:
        checks.append(
            AuditCheck(
                id="phase6.website_and_manifest_parity",
                phase="phase6",
                status="NOT_RUN",
                summary="Website root not provided.",
            )
        )

    return checks


def run_dataset_audit(
    *,
    data_root: str | Path | None = None,
    workspace_root: str | Path | None = None,
    website_root: str | Path | None = None,
    radar_dirs: list[str | Path] | None = None,
    verify_registry_hashes: bool = True,
    min_split_gap_s: float = 300.0,
) -> dict[str, Any]:
    """Run all applicable local release-gate audit checks and return a schema-versioned report."""
    paths = DataPaths.resolve(data_root)
    ont = Ontology.load()
    ws_p = Path(workspace_root).resolve() if workspace_root else None
    site_p = Path(website_root).resolve() if website_root else None

    checks: list[AuditCheck] = []
    checks.extend(_audit_phase0_governance(ws_p))
    checks.append(_audit_zip_hygiene(paths, verify_registry_hashes=verify_registry_hashes))

    rgb_recs: dict[str, list[tuple[str, int, str]]] = {}
    rgb_dir = paths.find_annotation_dir("rgb_segmentation")
    if rgb_dir is not None:
        rgb_checks, rgb_recs = _audit_raw_segmentation_package(rgb_dir, pkg_label="rgb_segmentation", ont=ont)
        checks.extend(rgb_checks)
        checks.extend(_audit_split_leakage("rgb_segmentation", rgb_recs, min_gap_s=min_split_gap_s))
    else:
        checks.append(
            AuditCheck("phase1.rgb_segmentation_raw_integrity", "phase1", "NOT_RUN", "RGB segmentation not found locally.")
        )

    lwir_recs: dict[str, list[tuple[str, int, str]]] = {}
    lwir_dir = paths.find_annotation_dir("lwir_segmentation")
    if lwir_dir is not None:
        lwir_checks, lwir_recs = _audit_raw_segmentation_package(lwir_dir, pkg_label="lwir_segmentation", ont=ont)
        checks.extend(lwir_checks)
        checks.extend(_audit_split_leakage("lwir_segmentation", lwir_recs, min_gap_s=min_split_gap_s))
    else:
        checks.append(
            AuditCheck("phase1.lwir_segmentation_raw_integrity", "phase1", "NOT_RUN", "LWIR segmentation not found locally.")
        )

    checks.extend(_audit_refined_lwir(paths, ont))

    cap_checks, cap_recs = _audit_captions_raw(paths)
    checks.extend(cap_checks)
    checks.extend(_audit_split_leakage("rgb_caption", cap_recs, min_gap_s=min_split_gap_s))
    checks.extend(_audit_cross_modal_split_consistency(rgb_recs, lwir_recs, cap_recs))

    # Phase 3: raw bags (NOT_RUN if no local bags found)
    local_bags = [s.name for s in list_sequences() if paths.find_bag(s.bag) is not None]
    checks.append(
        AuditCheck(
            id="phase3.raw_ros_bags",
            phase="phase3",
            status="NOT_RUN" if not local_bags else "WARN",
            summary=(
                "No raw ROS 1 `.bag` files found under data_root (Phase 3 marked NOT_RUN)."
                if not local_bags
                else f"Found {len(local_bags)}/17 local bags; run full bag sensor-health pass separately."
            ),
            observed={"local_bags_found": len(local_bags)},
        )
    )

    r_dirs = [Path(d) for d in (radar_dirs or [])]
    if paths.radar_dir.is_dir():
        r_dirs.append(paths.radar_dir)
    checks.extend(_audit_local_radar_archives(r_dirs))

    checks.extend(_audit_calibrations_and_website(site_p))

    checks.append(
        AuditCheck(
            id="phase6.remote_url_byte_verification",
            phase="phase6",
            status="NOT_RUN",
            summary="Remote HF/Drive full-byte verification not executed in offline local audit.",
        )
    )

    counts_by_status = Counter(c.status for c in checks)
    overall = (
        "FAIL"
        if counts_by_status["FAIL"] > 0
        else ("INCOMPLETE" if counts_by_status["NOT_RUN"] > 0 else ("WARN" if counts_by_status["WARN"] > 0 else "PASS"))
    )

    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "dataset": "The Great Outdoors Dataset",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(paths.root),
        "overall_status": overall,
        "status_counts": dict(counts_by_status),
        "checks": [c.to_dict() for c in checks],
    }


def render_audit_markdown(report: dict[str, Any]) -> str:
    """Render a schema-versioned audit report JSON into a concise Markdown report."""
    lines = [
        "# The Great Outdoors Dataset — Automated Audit Report",
        "",
        f"- **Schema version**: `{report['schema_version']}`",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Data root**: `{report['data_root']}`",
        f"- **Overall status**: **`{report['overall_status']}`**",
        f"- **Summary counts**: `{report['status_counts']}`",
        "",
        "| Check ID | Phase | Status | Summary |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for chk in report["checks"]:
        lines.append(f"| `{chk['id']}` | `{chk['phase']}` | **{chk['status']}** | {chk['summary']} |")

    lines.append("")
    lines.append("## Detailed Findings (`FAIL` & `WARN`)")
    for chk in report["checks"]:
        if chk["status"] not in ("FAIL", "WARN"):
            continue
        lines.append(f"\n### `{chk['id']}` ({chk['status']})")
        lines.append(chk["summary"])
        if chk.get("evidence"):
            lines.append("")
            for ev in chk["evidence"][:15]:
                lines.append(f"- `{ev}`")
    return "\n".join(lines) + "\n"
