"""Regression checks for the recorded January static transforms."""

import hashlib

import numpy as np
import pytest
import yaml

from go_devkit import Calibration, GOSequence
from go_devkit.geometry import T_OPTICAL_FROM_FLU
from go_devkit.registry import REGISTRY_DIR, list_calibration_assets, list_sequences

PUBLIC = "2025-01-24-09-44-24_newcal"
ORIGINAL = "2025-01-24-09-44-24"


def test_winter_download_matches_bundled_calibration():
    asset = list_calibration_assets()["calib_2025"]
    data = (REGISTRY_DIR / asset["filename"]).read_bytes()
    assert asset["url"].endswith("/calibration/v0.3.0/calib_2025.yaml")
    assert asset["schema_version"] == yaml.safe_load(data)["schema_version"] == 2
    assert asset["size_bytes"] == len(data)
    assert asset["sha256"] == hashlib.sha256(data).hexdigest()


def test_january_profiles_and_composition():
    campaign = Calibration.from_campaign("2025")
    assert campaign.T_sensor_plate_radar is None
    assert campaign.rtk_gps.lever_arm_in_sensor_plate_xyz_m is None
    with pytest.raises(KeyError, match="for_sequence"):
        campaign.get_transform("lester/stereo_left_link", campaign.reference_frame)
    expected = {
        "jan23_early": ["23-11-44-47", "23-12-37-23", "23-12-43-56"],
        "jan23_late": ["23-16-57-14", "23-17-19-16"],
        "jan24_original": ["24-10-24-27"],
        "jan24_newcal": [
            "24-09-44-24_newcal",
            "24-10-02-23_newcal",
            "24-10-42-36_newcal",
            "24-12-01-38_newcal",
            "24-13-07-50_newcal",
        ],
    }
    profiles = {f"2025-01-{run}": key for key, runs in expected.items() for run in runs}
    assert set(profiles) == {seq.name for seq in list_sequences(campaign="2025")}
    for name, profile in profiles.items():
        cal = Calibration.for_sequence(name)
        assert cal.tf_profile == profile
        assert cal.tf_provisional is False
        assert cal.raw["tf_bag"] == name + ".bag"
        assert len({tf["child"] for tf in cal.raw["tf_static_from_bags"]}) == 10
        T = cal.get_transform("lester/sensor_plate_link", cal.reference_frame)
        xyz = [-0.5842, -0.2921, 0.535] if profile == "jan23_late" else [-0.45, -0.21, 0.49]
        np.testing.assert_allclose(T[:3, 3], xyz)
        np.testing.assert_allclose(cal.T_lidar_radar, campaign.T_lidar_radar)
        np.testing.assert_allclose(cal.T_sensor_plate_radar, T @ cal.T_lidar_radar, atol=1e-6)
        np.testing.assert_allclose(
            cal.rtk_gps.lever_arm_in_sensor_plate_xyz_m,
            T[:3, :3] @ campaign.rtk_gps.lever_arm_in_lidar_xyz_m + T[:3, 3],
            atol=1e-5,
        )


def test_public_left_kitti_direction_and_camera_mounts():
    cal = Calibration.for_sequence(PUBLIC + ".bag")
    tr = T_OPTICAL_FROM_FLU @ cal.get_transform("lester/stereo_left_link", cal.reference_frame)
    np.testing.assert_allclose(
        tr[:3],
        [
            [-0.03969540, -0.99920164, 0.00451094, 0.29842029],
            [-0.03353223, -0.00317984, -0.99943258, -0.23262098],
            [0.99864902, -0.03982414, -0.03337923, -0.62341834],
        ],
        atol=1e-8,
    )
    for camera, pos in {
        "stereo_right": [0.180661, -0.469600, 0.238401],
        "rear_center": [-1.053691, -0.204419, 0.240005],
        "lwir_front": [0.229981, -0.112471, 0.238440],
    }.items():
        T = cal.get_transform("lester/sensor_plate_link", f"lester/{camera}_link")
        np.testing.assert_allclose(T[:3, 3], pos, atol=1e-6)


def test_original_alias_uses_original_mount(tmp_path):
    original = tmp_path / (ORIGINAL + ".bag")
    original.touch()
    seq = GOSequence(PUBLIC, root=tmp_path)
    assert seq.bag_path == original
    assert seq.calib.tf_profile == Calibration.for_sequence(ORIGINAL).tf_profile == "jan24_original"
    pos = seq.calib.get_transform("lester/sensor_plate_link", "lester/stereo_left_link")[:3, 3]
    np.testing.assert_allclose(pos, [0.184814, 0.038539, 0.244849], atol=1e-6)
    (tmp_path / (PUBLIC + ".bag")).touch()
    assert GOSequence(PUBLIC, root=tmp_path).calib.tf_profile == "jan24_newcal"
    assert GOSequence(PUBLIC, bag_path=original).calib.tf_profile == "jan24_original"
    assert GOSequence(PUBLIC, root=tmp_path, calib=seq.calib).calib is seq.calib


def test_single_profile_and_invalid_selection(tmp_path):
    spring = Calibration.from_campaign("2024")
    assert spring.tf_profile is None
    assert spring.T_sensor_plate_radar is not None
    src = REGISTRY_DIR / "calib_2025.yaml"
    with pytest.raises(ValueError, match="found 0"):
        Calibration.from_yaml(src, bag_name="not-a-bag")
    data = yaml.safe_load(src.read_text())
    data["tf_profiles"]["jan23_early"]["source_bags"].append(PUBLIC + ".bag")
    bad = tmp_path / "ambiguous.yaml"
    bad.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="found 2"):
        Calibration.from_yaml(bad, bag_name=PUBLIC + ".bag")
