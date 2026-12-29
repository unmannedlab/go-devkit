"""Motion compensation checked against simulated sensors with known motion."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from go_devkit.geometry import project_points_to_camera, transform_points
from go_devkit.io.bag import CameraIntrinsics, decode_point_offsets_s, decode_pointcloud2
from go_devkit.io.trajectory import Trajectory
from go_devkit.motion import (
    ShutterModel,
    densify_with_gyro,
    deskew_lidar,
    project_world_to_rectified,
    raw_image_rows,
)


def motion(t):
    """Turning at up to 0.8 rad/s with a 4 Hz pitch shake, driving at 3 m/s."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    yaw, pitch = 1.6 * np.sin(0.5 * t), np.radians(1.0) * np.sin(2 * np.pi * 4 * t)
    R = Rotation.from_euler("ZY", np.column_stack((yaw, pitch)))
    return R, np.column_stack((3 * t, 0.5 * np.sin(t), 0.02 * np.sin(5 * t)))


def trajectory(times):
    R, p = motion(times)
    T = np.repeat(np.eye(4)[None], len(times), 0)
    T[:, :3, :3], T[:, :3, 3] = R.as_matrix(), p
    return Trajectory(np.asarray(times, float), T)


def gyro(times, h=1e-4):
    return (motion(times - h)[0].inv() * motion(times + h)[0]).as_rotvec() / (2 * h)


@pytest.fixture
def slow():
    return trajectory(100 + np.arange(0, 6, 0.1))


@pytest.fixture
def camera():
    # The published thermal intrinsics: strong distortion and an anisotropic rectified matrix.
    K = np.array([[704.0, 0, 298.7], [0, 704.7, 263.6], [0, 0, 1]])
    P = np.array([[655.7, 0, 294.6, 0], [0, 675.1, 263.6, 0], [0, 0, 1.0, 0]])
    return CameraIntrinsics(640, 512, K, np.array([-0.2781, 0.0026, -6e-4, -3e-4, 0]), P, "lwir")


def angle_error(traj, t):
    return np.degrees(
        (Rotation.from_matrix(traj.interpolate(t)[0]).inv() * motion(t)[0]).magnitude()
    )


def test_gyro_restores_motion_between_poses(slow):
    imu_t = np.arange(99.9, 106.1, 0.01)
    bias, delay = np.array([0.006, -0.009, -0.003]), 0.011
    dense = densify_with_gyro(slow, imu_t + delay, gyro(imu_t) + bias, gyro_delay_s=delay)
    q = np.arange(100.5, 105, 0.0037)
    before, after = (np.percentile(angle_error(traj, q), 95) for traj in (slow, dense))
    assert before > 0.5
    assert after < 0.03
    # the slow poses are kept exactly
    np.testing.assert_allclose(
        dense.interpolate(slow.timestamps)[0], slow.poses[:, :3, :3], atol=1e-9
    )
    np.testing.assert_allclose(dense.interpolate(slow.timestamps)[1], slow.positions, atol=1e-9)


def test_gyro_mounting_rotation_and_gaps(slow):
    imu_t = np.arange(99.9, 106.1, 0.01)
    M = Rotation.from_euler("xyz", [180, 0, 177], degrees=True).as_matrix()
    dense = densify_with_gyro(slow, imu_t, gyro(imu_t) @ M, R_lidar_imu=M)
    assert np.percentile(angle_error(dense, np.arange(100.5, 105, 0.0037)), 95) < 0.03
    # no gyro between 102 and 103 s: those intervals fall back to the poses alone
    keep = (imu_t < 102) | (imu_t > 103)
    holed = densify_with_gyro(slow, imu_t[keep], gyro(imu_t)[keep])
    q = np.arange(102.25, 102.75, 0.004)
    np.testing.assert_allclose(holed.interpolate(q)[0], slow.interpolate(q)[0], atol=1e-6)
    with pytest.raises(ValueError, match="gyro shape"):
        densify_with_gyro(slow, imu_t, gyro(imu_t)[:-1])


def test_deskew_lidar_recovers_static_points():
    fine = trajectory(100 + np.arange(0, 2, 0.002))
    rng = np.random.default_rng(1)
    t = 101 + np.sort(rng.uniform(0, 0.1, 4000))
    R, p = motion(t)
    world = rng.uniform(-30, 30, (4000, 3)) + p
    scan = R.inv().apply(world - p)
    R0, p0 = motion([101.05])
    expected = R0.inv().apply(world - p0)
    out = deskew_lidar(scan, t, fine, ref_time_s=101.05)
    assert np.abs(out - expected).max() < 1e-3
    assert np.linalg.norm(scan - expected, axis=1).max() > 0.5
    with pytest.raises(ValueError, match="exceed trajectory"):
        deskew_lidar(scan, t + 10, fine)
    assert deskew_lidar(np.empty((0, 3)), np.empty(0), fine).shape == (0, 3)


def test_point_offsets_stay_in_seconds_and_match_decoded_points():
    """A scan that lost its first packets must not be shifted back to the header time."""
    rec = np.zeros(5, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("t", "<u4")])
    rec["x"], rec["t"] = [5, 0, 6, 7, np.nan], [30_000_000, 31_000_000, 40_000_000, 80_000_000, 9]
    fields = [
        SimpleNamespace(name=n, offset=4 * i, datatype=7 if n != "t" else 6)
        for i, n in enumerate("xyzt")
    ]
    msg = SimpleNamespace(
        width=5, height=1, fields=fields, is_bigendian=False, point_step=16, data=rec.tobytes()
    )
    xyz, _, rel = decode_pointcloud2(msg)
    np.testing.assert_allclose(decode_point_offsets_s(msg), [0.03, 0.04, 0.08])
    assert len(xyz) == 3
    np.testing.assert_allclose(rel, [0, 0.2, 1])


def test_raw_rows_invert_rectification(camera):
    rng = np.random.default_rng(2)
    ray = np.column_stack(
        (rng.uniform(-0.4, 0.4, 500), rng.uniform(-0.33, 0.33, 500), np.ones(500))
    )
    raw, _, m1 = project_points_to_camera(ray, np.eye(4), camera.K, (512, 640), D=camera.D)
    rect, _, m2 = project_points_to_camera(ray, np.eye(4), camera.P[:, :3], (512, 640))
    both = m1 & m2
    np.testing.assert_allclose(
        raw_image_rows(rect[both[m2]], camera), raw[both[m1]][:, 1], atol=1e-6
    )


@pytest.mark.parametrize("delay", [2.6e-5, -2.6e-5])
def test_rolling_shutter_matches_row_by_row_exposure(camera, delay):
    """Truth: find for each point the instant at which its own sensor row is being read."""
    fine = trajectory(100 + np.arange(0, 3, 0.001))
    shutter = ShutterModel(time_offset_s=-0.03, line_delay_s=delay, height=512)
    T_cam_lidar = np.eye(4)
    T_cam_lidar[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
    T_cam_lidar[:3, 3] = [0.05, -0.2, -0.7]
    stamp, rng = 101.3, np.random.default_rng(3)
    R, p = motion([stamp - 0.03])
    depth = rng.uniform(4, 40, 300)
    body = np.column_stack(
        (depth, rng.uniform(-0.3, 0.3, 300) * depth, rng.uniform(-0.25, 0.25, 300) * depth)
    )
    world = R.apply(body) + p

    def see(point, t):
        Rt, pt = motion([t])
        cam = transform_points(Rt.inv().apply(point - pt), T_cam_lidar)
        uv = (camera.P[:, :3] @ (cam[0] / cam[0, 2]))[:2]
        return uv, raw_image_rows(uv[None], camera)[0]

    uv, _, valid = project_world_to_rectified(world, fine, T_cam_lidar, camera, stamp, shutter)
    assert valid.sum() > 200
    truth = []
    for point in world[valid]:

        def late(t, point=point):
            return t - shutter.row_times(stamp, see(point, t)[1])

        t = brentq(late, stamp - 0.06, stamp)
        truth.append(see(point, t)[0])
    assert np.abs(uv - truth).max() < 0.02
    fast, _, same = project_world_to_rectified(
        world, fine, T_cam_lidar, camera, stamp, ShutterModel(time_offset_s=-0.03)
    )
    shared = valid & same
    assert np.abs(uv[shared[valid]] - fast[shared[same]]).max() > 2.0
    with pytest.raises(ValueError, match="Shutter height"):
        project_world_to_rectified(
            world, fine, T_cam_lidar, camera, stamp, ShutterModel(0, 1e-5, 480)
        )
