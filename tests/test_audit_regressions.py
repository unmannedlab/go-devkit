"""Regression tests covering Codex adversarial audit findings."""

from __future__ import annotations

import warnings
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from typer.testing import CliRunner

from go_devkit.audit import (
    _audit_calibrations_and_website,
    _audit_cross_modal_split_consistency,
    _audit_raw_segmentation_package,
    _audit_split_leakage,
    _audit_zip_hygiene,
)
from go_devkit.cli import app
from go_devkit.config import DataPaths
from go_devkit.ontology import Ontology
from go_devkit.registry import load_sequence_disjoint_split


def test_split_leakage_enforces_300s_contract_symmetrically() -> None:
    # Codex High #3 synthetic probe: train/val 6s apart, val/test 31s apart -> MUST FAIL under 300s rule
    base_ns = 1_750_000_000_000_000_000
    recs = {
        "train": [("1", base_ns, "h1")],
        "val": [("2", base_ns + 6 * 10**9, "h2")],
        "test": [("3", base_ns + 37 * 10**9, "h3")],
    }
    checks = _audit_split_leakage("synthetic", recs, min_gap_s=300.0)
    assert len(checks) == 1
    assert checks[0].status == "FAIL"
    assert checks[0].observed["observed_min_cross_split_gap_s"] == 6.0

    # Clean 600s separation across all pairs -> PASS
    clean_recs = {
        "train": [("1", base_ns, "h1")],
        "val": [("2", base_ns + 600 * 10**9, "h2")],
        "test": [("3", base_ns + 1200 * 10**9, "h3")],
    }
    clean_checks = _audit_split_leakage("synthetic", clean_recs, min_gap_s=300.0)
    assert clean_checks[0].status == "PASS"
    assert clean_checks[0].observed["observed_min_cross_split_gap_s"] == 600.0


def test_cross_modal_split_consistency_and_registry_loader() -> None:
    reg = load_sequence_disjoint_split()
    assert reg["min_cross_split_gap_seconds"] == 300.0
    assert reg["allow_val_test_bag_overlap"] is False
    assert len(reg["session_intervals_ns"]) == 12

    # RGB vs Caption mismatch on same stem -> FAIL
    rgb_recs = {"train": [("100", 100, "ha")], "val": [], "test": []}
    cap_recs = {"train": [], "val": [("100", 100, "ha")], "test": []}
    chk = _audit_cross_modal_split_consistency(rgb_recs, {}, cap_recs)[0]
    assert chk.status == "FAIL"


def test_zip_hygiene_rejects_duplicate_members(tmp_path: Path) -> None:
    ann_dir = tmp_path / "annotations"
    ann_dir.mkdir(parents=True)
    zp = ann_dir / "go_rgb_segmentation.zip"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(zp, "w") as zf:
            zf.writestr("a.txt", b"hello")
            zf.writestr("a.txt", b"hello2")
    paths = DataPaths.resolve(tmp_path)
    chk = _audit_zip_hygiene(paths, verify_registry_hashes=False)
    assert chk.status == "FAIL"
    assert chk.observed["go_rgb_segmentation.zip"]["duplicate_members"] == 1


def test_full_array_masks_color_and_exact_manifest_validation(tmp_path: Path) -> None:
    ont = Ontology.load()
    base = tmp_path / "rgb_segmentation"
    for sub in ("images", "masks", "masks_color"):
        for sp in ("train", "val", "test"):
            (base / sub / sp).mkdir(parents=True)

    # Create 1 valid frame in train, corrupt ONE pixel of masks_color (same class as pixel 0!)
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    mask = np.full((4, 4), 3, dtype=np.uint8)  # grass = [0, 102, 0]
    mc = np.zeros((4, 4, 3), dtype=np.uint8)
    mc[:, :] = [0, 102, 0]
    mc[3, 3] = [255, 0, 0]  # single-pixel corruption that 1-pixel sampling would miss!
    Image.fromarray(img).save(base / "images/train/1000.jpg")
    Image.fromarray(mask).save(base / "masks/train/1000.png")
    Image.fromarray(mc).save(base / "masks_color/train/1000.png")
    # Also write duplicate line in train.txt
    (base / "train.txt").write_text("images/train/1000.jpg\nimages/train/1000.jpg\n", encoding="utf-8")
    (base / "val.txt").write_text("", encoding="utf-8")
    (base / "test.txt").write_text("", encoding="utf-8")

    checks, _ = _audit_raw_segmentation_package(tmp_path, pkg_label="rgb_segmentation", ont=ont)
    by_id = {c.id: c for c in checks}
    assert by_id["phase1.rgb_segmentation_raw_integrity"].status == "FAIL"
    assert by_id["phase1.rgb_segmentation_masks_color_palette_parity"].observed["mismatched_frames"] == 1


def test_missing_website_calibration_fails_and_cli_exits_nonzero(tmp_path: Path) -> None:
    site = tmp_path / "site"
    site.mkdir()
    checks = _audit_calibrations_and_website(site)
    by_id = {c.id: c for c in checks}
    assert by_id["phase5.calibration_structure_and_parity"].status == "FAIL"

    runner = CliRunner()
    res = runner.invoke(app, ["audit", "--root", str(tmp_path / "nonexistent"), "--strict"])
    assert res.exit_code == 1
