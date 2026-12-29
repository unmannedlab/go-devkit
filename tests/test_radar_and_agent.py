"""Tests for radar decoding/valid-mask, Oxford export, installer safety, MCP confinement, and CLI."""

from __future__ import annotations

import io
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image
from typer.testing import CliRunner

from go_devkit import GOSequence
from go_devkit.agent import (
    default_mcp_config,
    inspect_local_dataset,
    install_agent_skills,
    resolve_confined_path,
)
from go_devkit.cli import app
from go_devkit.export import export_oxford_radar_sequence
from go_devkit.io.annotations import discover_segmentation_samples
from go_devkit.io.radar import RadarArchive, decode_oxford_polar_png

_WS_ROOT = Path(__file__).resolve().parents[2]
REAL_SYNCED_RADAR = Path(
    os.environ.get(
        "GO_TEST_SYNCED_RADAR",
        str(_WS_ROOT / "scripts/polar_oxford_form_archives_synced/2025-01-23-12-37-23.bag.tar.gz"),
    )
)
REAL_RAW_RADAR = Path(
    os.environ.get(
        "GO_TEST_RAW_RADAR",
        str(_WS_ROOT / "scripts/polar_oxford_form_archives/2025-01-23-12-37-23.bag.tar.gz"),
    )
)


def test_decode_synthetic_oxford_png_with_valid_flags() -> None:
    img = np.zeros((400, 6011), dtype=np.uint8)
    ticks = np.linspace(0, 5600, 400, endpoint=False).astype("<u2")
    img[:, 8:10] = np.frombuffer(ticks.tobytes(), dtype=np.uint8).reshape(400, 2)
    img[:300, 10] = 255
    img[300:, 10] = 0  # Dropped packets
    img[:, 11 + 100] = 180

    buf = io.BytesIO()
    Image.fromarray(img, mode="L").save(buf, format="PNG")
    polar, az, valid = decode_oxford_polar_png(buf.getvalue())
    assert polar.shape == (400, 6000)
    assert az.shape == (400,)
    assert int(valid.sum()) == 300
    assert float(polar[0, 100]) == 180.0


def test_radar_archive_refuses_unknown_campaign(tmp_path: Path) -> None:
    ambig = tmp_path / "unknown_folder"
    ambig.mkdir()
    try:
        RadarArchive(ambig)
        raise AssertionError("Expected ValueError when sequence/campaign cannot be inferred")
    except ValueError:
        pass


def test_real_radar_archive_sync_valid_flags_and_oxford_export(tmp_path: Path) -> None:
    if not REAL_SYNCED_RADAR.is_file() or not REAL_RAW_RADAR.is_file():
        return
    with RadarArchive(REAL_SYNCED_RADAR) as arc_synced, RadarArchive(REAL_RAW_RADAR) as arc_raw:
        assert arc_synced.sync_mode == "already_synced"
        assert arc_raw.sync_mode == "needs_sync"
        # 389 images. 9 cannot be timed: 5 fragments of a few rows, and 4 sweeps of 129 to 174
        # rows whose end stamp matches no rotation of the radar
        assert len(arc_synced) == len(arc_raw) == 380
        assert np.allclose(arc_synced.timestamps, arc_raw.timestamps, atol=1e-6)
        for i in (0, 100, 379):
            a, b = arc_synced[i], arc_raw[i]
            assert a.row_times_s is not None
            assert np.array_equal(a.row_times_s, b.row_times_s)
            assert np.array_equal(a.valid_azimuths, b.valid_azimuths)
            assert np.array_equal(a.polar, b.polar)
        scan = arc_synced[0]
        assert scan.polar.shape == (400, 6000)
        # 2025-01-23-12-37-23 is a known partial-loss run -> valid_azimuths must preserve col 10
        assert scan.valid_azimuths is not None
        assert 0 < int(scan.valid_azimuths.sum()) < 400

        # Oxford export preserves exact valid flags and guards non-empty dir
        seq = GOSequence("2025-01-23-12-37-23", radar_path=REAL_RAW_RADAR)
        out_dir = tmp_path / "oxford_out"
        meta = export_oxford_radar_sequence(seq, out_dir, max_scans=2, include_gt=False, clock="radar")
        assert meta["exported_scans"] == 2
        with RadarArchive(out_dir / "radar", sequence="2025-01-23-12-37-23") as re_arc:
            assert re_arc.sync_mode == "already_synced"
            re_s0 = re_arc[0]
            assert np.array_equal(re_s0.valid_azimuths, scan.valid_azimuths)

        # Non-empty dir rejected unless overwrite=True
        try:
            export_oxford_radar_sequence(seq, out_dir, max_scans=1, include_gt=False, overwrite=False)
            raise AssertionError("Expected FileExistsError on non-empty dir")
        except FileExistsError:
            pass


def test_annotation_compound_dirs_and_lst_manifests(tmp_path: Path) -> None:
    # Simulate RELLIS/GO compound folders + .lst manifest
    im_dir = tmp_path / "00000" / "pylon_camera_node"
    lb_dir = tmp_path / "00000" / "pylon_camera_node_label_id"
    im_dir.mkdir(parents=True)
    lb_dir.mkdir(parents=True)
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(im_dir / "frame001.jpg")
    Image.fromarray(np.ones((8, 8), dtype=np.uint8), mode="L").save(lb_dir / "frame001.png")
    (tmp_path / "pt_val.lst").write_text(
        "00000/pylon_camera_node/frame001.jpg 00000/pylon_camera_node_label_id/frame001.png\n",
        encoding="utf-8",
    )
    samples = discover_segmentation_samples(tmp_path, split="val")
    assert len(samples) == 1
    assert samples[0].split == "val"


def test_installer_self_copy_safety_mcp_confinement_and_cli(tmp_path: Path) -> None:
    # Installing into go-devkit repo root itself must NOT delete bundled skills!
    repo_root = Path(__file__).resolve().parent.parent
    install_agent_skills(target="workspace", dest_root=repo_root, include_plugin=True, include_agents_md=True)
    assert (repo_root / ".agents" / "skills" / "go-dataset-usage" / "SKILL.md").is_file()
    assert (repo_root / ".agents" / "plugins" / "go-devkit" / "plugin.json").is_file()

    # Installing into an external workspace copies cleanly
    installed = install_agent_skills(
        target="workspace", dest_root=tmp_path, include_plugin=True, include_agents_md=True
    )
    assert len(installed) >= 4
    assert (tmp_path / ".agents" / "plugins" / "go-devkit" / "skills" / "go-dataset-usage" / "references" / "sensors_and_quirks.md").is_file()

    # MCP path confinement rejects outside-root access
    old_env = os.environ.get("GO_MCP_ALLOWED_ROOTS")
    os.environ["GO_MCP_ALLOWED_ROOTS"] = str(tmp_path)
    try:
        assert resolve_confined_path(str(tmp_path / "sub")) == (tmp_path / "sub").resolve()
        try:
            resolve_confined_path("/etc/passwd")
            raise AssertionError("Expected PermissionError for /etc/passwd")
        except PermissionError:
            pass
    finally:
        if old_env is None:
            os.environ.pop("GO_MCP_ALLOWED_ROOTS", None)
        else:
            os.environ["GO_MCP_ALLOWED_ROOTS"] = old_env

    cfg_str = default_mcp_config()
    assert '"go-devkit"' in cfg_str
    inv = inspect_local_dataset(str(tmp_path))
    assert inv["sequences_found"] == 0

    runner = CliRunner()
    res = runner.invoke(app, ["info", "--json"])
    assert res.exit_code == 0
    assert "2025-01-24-09-44-24_newcal" in res.stdout

    # CLI rejects conflicting download flags and invalid caption type
    bad_dl = runner.invoke(app, ["download", "--task", "rgb-seg", "-s", "2025-01-24-10-02-23_newcal"])
    assert bad_dl.exit_code != 0

    bad_cap = runner.invoke(
        app,
        ["eval", "caption", "--pred-json", str(tmp_path / "p.json"), "--gt-source", str(tmp_path), "--caption-type", "shrot"],
    )
    assert bad_cap.exit_code != 0

    # Documented --format flag on export gt-traj is accepted (help check)
    gt_help = runner.invoke(app, ["export", "gt-traj", "--help"], env={"NO_COLOR": "1", "TERM": "dumb"})
    plain_help = re.sub(r"\x1b\[[0-9;]*m", "", gt_help.stdout)
    assert gt_help.exit_code == 0 and "--format" in plain_help
