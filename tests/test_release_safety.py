"""Regression tests for profile upgrades, camera rendering and safe export replacement."""

import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from go_devkit import Calibration, GOSequence, download
from go_devkit.config import DataPaths
from go_devkit.export._staging import staged_export
from go_devkit.export.kitti import export_kitti_sequence
from go_devkit.export.oxford import export_oxford_radar_sequence
from go_devkit.io.radar import RadarArchive
from go_devkit.viz.rerun_viewer import visualize_sequence_rerun

NAME = "2025-01-24-10-24-27"


def radar(path):
    path.mkdir()
    img = np.zeros((400, 6011), dtype=np.uint8)
    img[:, 10] = 255
    Image.fromarray(img).save(path / "1737732260000000.png")
    return path


def test_wrong_campaign_rejected(tmp_path):
    spring = Calibration.from_campaign("2024")
    with pytest.raises(ValueError, match="campaign"):
        GOSequence(NAME, root=tmp_path, calib=spring)
    with pytest.raises(ValueError, match="campaign"):
        RadarArchive(tmp_path, sequence=NAME, calib=spring)


def test_stale_upgrade_preserves_custom_edits(tmp_path, monkeypatch):
    paths = DataPaths.resolve(tmp_path)
    paths.calibration_dir.mkdir()
    stale = paths.calibration_dir / "calib_2025.yaml"
    stale.write_bytes(b"previous release")
    monkeypatch.setattr(download, "_LEGACY_WINTER_SHA256", download._sha256_file(stale))
    assert stale in download.sync_bundled_calibrations(paths)
    assert stale.read_bytes() == (download.REGISTRY_DIR / stale.name).read_bytes()
    assert download.sync_bundled_calibrations(paths) == []
    stale.write_bytes(b"my edits")
    with pytest.warns(UserWarning, match="Preserved local calibration"):
        assert stale not in download.sync_bundled_calibrations(paths)
    assert stale.read_bytes() == b"my edits"


def test_kitti_protects_bag_in_managed_folder(tmp_path, monkeypatch):
    bag = tmp_path / "velodyne" / (NAME + ".bag")
    bag.parent.mkdir()
    bag.write_bytes(b"input")
    seq = GOSequence(NAME, bag_path=bag)
    monkeypatch.setattr(seq, "read_camera_intrinsics", dict)
    with pytest.raises(ValueError, match="overlaps"):
        export_kitti_sequence(seq, tmp_path, overwrite=True)
    assert bag.read_bytes() == b"input"


def test_rollback_on_rename_failure(tmp_path, monkeypatch):
    out = tmp_path / "output"
    out.mkdir()
    (out / "times.txt").write_bytes(b"old")
    (out / "poses.txt").write_bytes(b"old")
    (out / "other").write_bytes(b"keep")
    rename = Path.rename

    def fail_last(self, dest):
        if self.parent.name == "new" and self.name == "poses.txt":
            raise OSError("write failed")
        return rename(self, dest)

    monkeypatch.setattr(Path, "rename", fail_last)
    with (
        pytest.raises(OSError, match="write failed"),
        staged_export(out, layout="kitti", inputs=[], overwrite=True) as stage,
    ):
        for name in ("times.txt", "poses.txt"):
            (stage / name).write_bytes(b"replacement")
    assert (out / "times.txt").read_bytes() == (out / "poses.txt").read_bytes() == b"old"
    assert (out / "other").read_bytes() == b"keep"


@pytest.mark.parametrize("failure", ["gt", "png"])
def test_failed_oxford_keeps_previous_files(tmp_path, monkeypatch, failure):
    out = tmp_path / "export"
    src = radar(tmp_path / "input")
    bag = tmp_path / (NAME + ".bag")
    bag.touch()
    s = GOSequence(NAME, bag_path=bag, radar_path=src)
    export_oxford_radar_sequence(s, out, include_gt=False)
    old = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    monkeypatch.setattr(s, "load_rtk_gt_trajectory", fail)
    if failure == "png":
        monkeypatch.setattr(Image.Image, "save", fail)
    with pytest.raises(RuntimeError, match="injected failure"):
        export_oxford_radar_sequence(
            s, out, include_gt=failure == "gt", clock="lidar", overwrite=True
        )
    assert {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()} == old


def test_oxford_protects_parent_sidecar(tmp_path):
    s = GOSequence(NAME, root=tmp_path, radar_path=radar(tmp_path / "scans"))
    meta = tmp_path / "metadata.json"
    meta.write_text('{"clock":"lidar"}')
    with pytest.raises(ValueError, match="overlaps"):
        export_oxford_radar_sequence(s, tmp_path, overwrite=True)
    assert json.loads(meta.read_text())["clock"] == "lidar"


@pytest.mark.parametrize("name", [NAME, "2025-01-23-12-37-23"])
def test_tar_clock_before_csv(tmp_path, name):
    src = radar(tmp_path / "radar")
    (tmp_path / "metadata.json").write_text('{"clock":"lidar","lidar_offset_already_applied":true}')
    packed = tmp_path / "scans.tar.gz"
    with tarfile.open(packed, "w:gz") as tar:
        tar.add(src, arcname="export/radar")
        tar.add(tmp_path / "metadata.json", arcname="export/metadata.json")
    with RadarArchive(src, sequence=name) as folder, RadarArchive(packed, sequence=name) as arc:
        assert arc.clock == folder.clock == "lidar"
        assert arc.sync_mode == "none"
        np.testing.assert_array_equal(
            arc[0].row_timestamps_lidar(arc.calib), folder[0].row_timestamps_lidar(folder.calib)
        )


def test_viewer_uses_rectified_matrix(tmp_path, monkeypatch):
    seq = GOSequence(NAME, root=tmp_path)
    pinhole = np.array([[1010.0, 0, 730, 0], [0, 1096, 558, 0], [0, 0, 1, 0]])
    info = SimpleNamespace(P=pinhole, K=np.eye(3), width=1440, height=1080)
    monkeypatch.setattr(seq, "read_camera_intrinsics", lambda: {"rgb_left": info})
    monkeypatch.setattr(seq, "iter_synced", lambda **kw: iter(()))
    rr = MagicMock()
    monkeypatch.setitem(sys.modules, "rerun", rr)
    visualize_sequence_rerun(seq, spawn=False)
    np.testing.assert_array_equal(rr.Pinhole.call_args.kwargs["image_from_camera"], pinhole[:, :3])


@pytest.fixture
def export_sequence(tmp_path, monkeypatch):
    from go_devkit.io.trajectory import Trajectory

    bag = tmp_path / (NAME + ".bag")
    bag.touch()
    seq = GOSequence(NAME, bag_path=bag, radar_path=radar(tmp_path / "input"))
    trajectory = Trajectory(np.array([1.0, 2.0]), np.stack([np.eye(4), np.eye(4)]))
    frame = SimpleNamespace(
        timestamp_s=1.5, lidar=SimpleNamespace(xyz=np.zeros((1, 3)), intensity=None)
    )
    monkeypatch.setattr(seq, "read_camera_intrinsics", dict)
    monkeypatch.setattr(seq, "load_rtk_gt_trajectory", lambda: (trajectory, (0.0, 0.0, 0.0)))
    monkeypatch.setattr(seq, "iter_synced", lambda **kw: iter([frame]))
    return seq


def _oxford(seq, out, **kwargs):
    return export_oxford_radar_sequence(seq, out, clock="lidar", include_gt=False, **kwargs)


def _snapshot(out):
    return {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "first, second", [(export_kitti_sequence, _oxford), (_oxford, export_kitti_sequence)]
)
def test_cross_format_overwrite_preserves_export(tmp_path, export_sequence, first, second):
    out = tmp_path / "export"
    first(export_sequence, out)
    (out / "notes.txt").write_text("keep")
    first(export_sequence, out, overwrite=True)
    assert (out / "notes.txt").read_text() == "keep"
    before = _snapshot(out)
    if first is _oxford:
        with RadarArchive(out / "radar", sequence=NAME) as arc:
            rows = arc[0].row_timestamps_lidar(arc.calib)
    with pytest.raises(FileExistsError, match="separate"):
        second(export_sequence, out, overwrite=True)
    second(export_sequence, tmp_path / "other")
    assert _snapshot(out) == before
    if first is _oxford:
        with RadarArchive(out / "radar", sequence=NAME) as arc:
            assert arc.clock == "lidar"
            np.testing.assert_array_equal(arc[0].row_timestamps_lidar(arc.calib), rows)


@pytest.mark.parametrize(
    "export, marker, data",
    [
        (export_kitti_sequence, "radar.timestamps", ""),
        (export_kitti_sequence, "metadata.json", '{"clock":"lidar"}'),
        (export_kitti_sequence, "metadata.json", '{"lidar_offset_already_applied":true}'),
        (_oxford, "poses.txt", ""),
        (_oxford, "metadata.json", '{"pose_frame":"lidar_enu"}'),
        (_oxford, "metadata.json", '{"pose_frame":"lidar_enu","clock":"lidar"}'),
        (_oxford, "metadata.json", "malformed"),
    ],
)
def test_partial_export_protected(tmp_path, export_sequence, export, marker, data):
    out = tmp_path / "output"
    out.mkdir()
    (out / marker).write_text(data)
    with pytest.raises(FileExistsError, match="separate"):
        export(export_sequence, out, overwrite=True)
    assert list(out.iterdir()) == [out / marker]
    assert (out / marker).read_text() == data


def test_output_rechecked_before_install(tmp_path, export_sequence, monkeypatch):
    out = tmp_path / "export"
    out.mkdir()

    def intrinsics():
        (out / "radar").mkdir()
        return {}

    monkeypatch.setattr(export_sequence, "read_camera_intrinsics", intrinsics)
    with pytest.raises(FileExistsError, match="separate"):
        export_kitti_sequence(export_sequence, out, overwrite=True)
    assert list(out.iterdir()) == [out / "radar"]


@pytest.mark.parametrize("overwrite", [False, True])
def test_stage_inside_existing_mount(tmp_path, overwrite):
    out = tmp_path / "mount"
    out.mkdir()
    if overwrite:
        (out / "poses.txt").write_text("old")
    with staged_export(out, layout="kitti", inputs=[], overwrite=overwrite) as stage:
        assert stage.parent.parent == out
        (stage / "poses.txt").write_text("new")
    assert list(out.iterdir()) == [out / "poses.txt"]
    assert (out / "poses.txt").read_text() == "new"


def test_overlapping_exports_do_not_mix_during_staging(tmp_path):
    with staged_export(tmp_path, layout="kitti", inputs=[], overwrite=True) as stage:
        (stage / "poses.txt").write_text("poses")
        with (
            pytest.raises(FileExistsError, match="Another export"),
            staged_export(tmp_path, layout="oxford", inputs=[], overwrite=True),
        ):
            pytest.fail("A second exporter started in an active output directory")
    assert list(tmp_path.iterdir()) == [tmp_path / "poses.txt"]


@pytest.mark.parametrize("second", [export_kitti_sequence, _oxford])
def test_nested_export_cannot_shadow_radar_clock(tmp_path, export_sequence, second):
    out = tmp_path / "oxford"
    _oxford(export_sequence, out)
    before = _snapshot(out)
    with pytest.raises(FileExistsError, match="separate"):
        second(export_sequence, out / "radar", overwrite=True)
    assert _snapshot(out) == before
    with RadarArchive(out / "radar", sequence=NAME) as archive:
        assert archive.clock == "lidar"


@pytest.mark.parametrize("phase", ["backup", "install"])
def test_interrupt_after_rename_restores_prior_files(tmp_path, monkeypatch, phase):
    out = tmp_path / "output"
    out.mkdir()
    (out / "poses.txt").write_text("original")
    rename = Path.rename

    def interrupt_after_rename(self, dest):
        result = rename(self, dest)
        if (phase == "backup" and dest.parent.name == "old") or (
            phase == "install" and self.parent.name == "new"
        ):
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(Path, "rename", interrupt_after_rename)
    with (
        pytest.raises(KeyboardInterrupt),
        staged_export(out, layout="kitti", inputs=[], overwrite=True) as stage,
    ):
        (stage / "poses.txt").write_text("replacement")
        (stage / "times.txt").write_text("new file")
    assert _snapshot(out) == {Path("poses.txt"): b"original"}
