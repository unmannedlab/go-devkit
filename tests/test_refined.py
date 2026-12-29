"""Opt-in per-recording calibration."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from go_devkit import refined
from go_devkit.calibration import Calibration

NAME = "2025-01-24-13-07-50_newcal"
LIDAR = "lester/ouster_center_link"
ENTRY = {
    "rtk_gps": {"lever_arm_in_lidar_xyz_m": [0.0, 0.4, -0.2], "time_offset_s": -0.1},
    "radar": {
        "xy_m": [-0.6, 0.19],
        "yaw_deg": 0.4,
        "time_offset_s": 0.001,
        "range_offset_m": -0.44,
        "doppler_range_s": 0.023,
    },
    "cameras": {
        "lwir": {
            "T_lidar_link": {
                "translation_xyz_m": [0.65, 0.11, -0.24],
                "quaternion_xyzw": Rotation.from_euler("y", 2, degrees=True).as_quat().tolist(),
            },
            "fx": 679.0,
            "fy": 684.0,
            "time_offset_s": -0.046,
            "line_delay_s": 3e-5,
            "image_height": 512,
            "source": "recording",
        }
    },
    "imu": {"quaternion_xyzw": Rotation.from_euler("z", 3, degrees=True).as_quat().tolist()},
}


@pytest.fixture
def entry(monkeypatch):
    monkeypatch.setattr(refined, "_load", lambda: {"2025-01-24-13-07-50": ENTRY})


def test_published_values_stay_the_default(entry):
    a, b = Calibration.for_sequence(NAME), Calibration.for_sequence(NAME, refined=True)
    assert not a.cameras and not a.summary_dict()["refined"] and b.summary_dict()["refined"]
    assert a.radar_specs.doppler_range_s == 0.0
    # the published object must not change when the refined one is built
    np.testing.assert_array_equal(a.T_lidar_radar, Calibration.for_sequence(NAME).T_lidar_radar)
    assert a.rtk_gps.time_offset_s != b.rtk_gps.time_offset_s


def test_refined_values_reach_every_consumer(entry):
    a, b = Calibration.for_sequence(NAME), Calibration.for_sequence(NAME, refined=True)
    np.testing.assert_allclose(b.T_lidar_radar[:2, 3], [-0.6, 0.19])
    assert b.T_lidar_radar[2, 3] == a.T_lidar_radar[2, 3]
    np.testing.assert_allclose(b.get_transform(LIDAR, "navtech"), b.T_lidar_radar)
    plate = b.get_transform("lester/sensor_plate_link", "navtech")
    np.testing.assert_allclose(plate, b.T_sensor_plate_radar, atol=1e-9)
    np.testing.assert_allclose(
        b.get_transform("lester/sensor_plate_link", "lester/rtk_gps_link")[:3, 3],
        b.rtk_gps.lever_arm_in_sensor_plate_xyz_m,
        atol=1e-9,
    )
    T = b.get_transform(LIDAR, "lester/lwir_front_link")
    np.testing.assert_allclose(T[:3, 3], [0.65, 0.11, -0.24], atol=1e-9)
    np.testing.assert_allclose(
        b.get_transform(LIDAR, "lester/imu_link")[:3, :3],
        Rotation.from_euler("z", 3, degrees=True).as_matrix(),
        atol=1e-9,
    )
    # cameras that were not refined keep the published pose
    np.testing.assert_allclose(
        b.get_transform(LIDAR, "lester/stereo_left_link"),
        a.get_transform(LIDAR, "lester/stereo_left_link"),
        atol=1e-9,
    )
    specs = b.radar_specs
    assert specs.range_offset_m == -0.44 and specs.doppler_range_s == 0.023
    assert specs.oxford_png_sweep_start_offset_s == pytest.approx(0.001 - 0.25)
    assert b.cameras["lwir"].shutter.row_times(10.0, [255.5])[0] == pytest.approx(9.954)


def test_unknown_recording(entry):
    with pytest.raises(KeyError, match="No refined"):
        Calibration.for_sequence("2025-01-24-10-24-27", refined=True)


def test_shipped_refinement_loads_for_every_recording():
    """The real registry file, not a stand-in: every recording, every sensor it lists."""
    from go_devkit import registry

    names = [m.name for m in registry.list_sequences()]
    assert len(names) == 17
    for name in names:
        a, b = Calibration.for_sequence(name), Calibration.for_sequence(name, refined=True)
        entry = b.raw["refinement"]
        assert entry["campaign"] == b.campaign == a.campaign
        assert set(b.cameras) == set(entry["cameras"]) and "lwir" in b.cameras
        for cam, c in b.cameras.items():
            T = b.get_transform(LIDAR, refined.CAMERA_LINKS[cam])
            np.testing.assert_allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-9)
            # a refinement moves a camera by centimetres to decimetres, never by metres
            shift = T[:3, 3] - a.get_transform(LIDAR, refined.CAMERA_LINKS[cam])[:3, 3]
            assert np.linalg.norm(shift) < 0.5, (name, cam)
            assert 300 < c.fx < 3000 and 300 < c.fy < 3000 and abs(c.shutter.time_offset_s) < 0.2
        R = b.get_transform(LIDAR, "lester/imu_link")[:3, :3]
        turn = Rotation.from_matrix(R.T @ a.get_transform(LIDAR, "lester/imu_link")[:3, :3])
        assert 2.5 < np.degrees(turn.magnitude()) < 4.0, name  # the recorded heading is 3.2 deg off
        assert -0.01 < b.imu_time_offset_s < 0 and a.imu_time_offset_s == 0.0
        # the published radar position is 22 cm from the fitted one in the 2024 campaign (6 cm in 2025)
        assert np.linalg.norm(b.T_lidar_radar[:2, 3] - a.T_lidar_radar[:2, 3]) < 0.3, name
        assert -0.6 < b.radar_specs.range_offset_m < -0.3
        lever = np.asarray(b.rtk_gps.lever_arm_in_lidar_xyz_m)
        assert np.isfinite(lever).all() and 0.3 < lever[1] < 0.5 and lever[2] < -0.15, name
