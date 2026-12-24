"""Calibration selection, output preflight, and radar-clock regression tests."""

from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

from go_devkit import Calibration, GOSequence
from go_devkit.export.kitti import export_kitti_sequence
from go_devkit.export.mcap import _build_foxglove_frame_transforms, export_patched_mcap
from go_devkit.export.oxford import export_oxford_radar_sequence
from go_devkit.io import bag
from go_devkit.io.radar import RadarArchive
from go_devkit.registry import REGISTRY_DIR

PUBLIC = "2025-01-24-09-44-24_newcal"


@pytest.mark.parametrize("file", ["clip.bag", "2025-01-23-16-57-14.bag"])
def test_unrecognized_recording_needs_override(tmp_path, file):
    path = tmp_path / file
    with pytest.raises(ValueError, match="calib="):
        GOSequence(PUBLIC, bag_path=path)
    custom = Calibration.for_sequence(PUBLIC.removesuffix("_newcal"))
    assert GOSequence(PUBLIC, bag_path=path, calib=custom).calib is custom


def test_bad_calibration_preserves_outputs(tmp_path):
    seq = GOSequence(PUBLIC, root=tmp_path, calib=Calibration.from_campaign("2025"))
    for export, filename in [
        (export_kitti_sequence, "calib.txt"),
        (export_patched_mcap, "out.mcap"),
    ]:
        old = tmp_path / filename
        old.write_bytes(b"keep")
        with pytest.raises(ValueError, match="for_sequence"):
            export(seq, tmp_path if filename == "calib.txt" else old, overwrite=True)
        assert old.read_bytes() == b"keep"
    with pytest.raises(KeyError, match="for_sequence"):
        seq.calib.get_transform("lester/imu_link", seq.calib.reference_frame)
    with pytest.raises(KeyError, match="Unknown"):
        seq.calib.get_transform("typo", seq.calib.reference_frame)


def test_stale_or_wrong_campaign(tmp_path):
    spring = REGISTRY_DIR / "calib_2024.yaml"
    data = yaml.safe_load(spring.read_text())
    assert Calibration.from_yaml(spring, bag_name=data["applies_to_bags"][0]).campaign == "2024"
    with pytest.raises(ValueError, match="bag"):
        Calibration.from_yaml(spring, bag_name=PUBLIC + ".bag")
    data["campaign"] = "2025"
    data["applies_to_bags"] = [PUBLIC + ".bag"]
    legacy = tmp_path / "legacy.yaml"
    legacy.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="tf_profiles"):
        Calibration.from_yaml(legacy, bag_name=PUBLIC + ".bag")


def test_connected_camera_frames_and_warning(tmp_path):
    seq = GOSequence("2025-01-23-17-19-16", root=tmp_path)
    tfs = _build_foxglove_frame_transforms(seq, 1)["transforms"]
    parents = {v["child_frame_id"]: v["parent_frame_id"] for v in tfs}
    assert len(parents) == len(tfs)
    for child in [
        seq.calib.reference_frame,
        *(
            f"lester/{cam}_optical_frame"
            for cam in ("stereo_left", "stereo_right", "rear_center", "lwir_front")
        ),
    ]:
        seen = set()
        while child in parents:
            assert child not in seen
            seen.add(child)
            child = parents[child]
        assert child == "lester/base_link"
    assert "Ouster" in seq.calib.summary_dict()["geometry_note"]
    assert not seq.calib.tf_provisional


def test_radar_clock_association_and_reexport(tmp_path, monkeypatch):
    name = "2025-01-24-10-24-27"
    src = tmp_path / "radar_input"
    src.mkdir()
    end_us = 1737732260000000
    Image.fromarray(np.zeros((400, 6011), dtype=np.uint8)).save(src / f"{end_us}.png")
    path = tmp_path / (name + ".bag")
    path.touch()
    seq = GOSequence(name, bag_path=path, radar_path=src)
    t = float(np.mean(seq.calib.radar_row_timestamps(end_us / 1e6)))
    ts = round(t * 1e9)
    conn = SimpleNamespace(topic=bag.TOPIC_MAP["lidar"], msgtype="cloud")

    class Reader:
        def __init__(self, paths):
            self.connections = [conn]
            self.start_time = ts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def messages(self, **kwargs):
            yield conn, ts, b""

        def deserialize(self, *args):
            return SimpleNamespace()

    monkeypatch.setattr(bag, "_require_rosbags", lambda: Reader)
    monkeypatch.setattr(bag, "decode_pointcloud2", lambda msg: (np.zeros((1, 3)), None, None))
    for clock in ("lidar", "radar"):
        out = tmp_path / clock
        export_oxford_radar_sequence(seq, out, clock=clock, include_gt=False)
        seq = GOSequence(name, bag_path=path, radar_path=out / "radar")
        (frame,) = seq.iter_synced(modalities=("lidar", "radar"), max_sync_diff_s=0.01)
        assert frame.radar is not None
        assert abs(frame.radar_sync_delta_s) < 1e-6
        assert abs(np.mean(frame.radar.row_timestamps_lidar(seq.calib)) - t) < 1e-6
    with RadarArchive(out / "radar", sequence=name) as arc:
        assert round(arc.timestamps[0] * 1e6) == end_us


def test_oxford_rejects_source_overlap(tmp_path):
    radar = tmp_path / "radar"
    radar.mkdir()
    marker = radar / "source.png"
    marker.write_bytes(b"keep")
    seq = GOSequence(PUBLIC, root=tmp_path, radar_path=radar)
    with pytest.raises(ValueError, match="overlaps"):
        export_oxford_radar_sequence(seq, tmp_path, overwrite=True)
    assert marker.read_bytes() == b"keep"


def test_legacy_export_and_kitti_input_checks(tmp_path, monkeypatch):
    seq = GOSequence(PUBLIC, root=tmp_path)
    stale = dict(seq.calib.raw)
    stale.pop("tf_profile")
    with pytest.raises(ValueError, match="for_sequence"):
        Calibration(stale).require_resolved()
    old = tmp_path / "calib.txt"
    old.write_bytes(b"keep")
    monkeypatch.setattr(seq, "require_bag", lambda: tmp_path / seq.meta.bag)
    info = SimpleNamespace(R=np.zeros((3, 3)), P=np.zeros((3, 4)))
    monkeypatch.setattr(seq, "read_camera_intrinsics", lambda: {"rgb_right": info})
    with pytest.raises(ValueError, match="identity R"):
        export_kitti_sequence(seq, tmp_path, overwrite=True)
    info.R = np.eye(3)
    info.P[0, 3] = -10
    with pytest.raises(ValueError, match="zero P"):
        export_kitti_sequence(seq, tmp_path, overwrite=True)
    info.P[0, 3] = 0

    def missing_gt():
        raise RuntimeError("no fixes")

    monkeypatch.setattr(seq, "load_rtk_gt_trajectory", missing_gt)
    with pytest.raises(RuntimeError, match="no fixes"):
        export_kitti_sequence(seq, tmp_path, overwrite=True)
    assert old.read_bytes() == b"keep"
