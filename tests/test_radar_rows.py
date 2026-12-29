"""Radar row times when packets are lost, repeated or delayed."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from go_devkit import registry
from go_devkit.calibration import Calibration
from go_devkit.export.oxford import export_oxford_radar_sequence
from go_devkit.geometry import deskew_radar_to_lidar
from go_devkit.io.bag import GOSequence
from go_devkit.io.radar import RadarArchive, RadarScan, radar_row_clock
from go_devkit.io.trajectory import Trajectory

TICK = 0.25 / 400
LOSSY = "2025-01-23-12-43-56"


def stream(seconds=60, seed=0):
    """True row times, wrapped counter and jittery receive times of a complete stream."""
    rng = np.random.default_rng(seed)
    count = np.arange(int(seconds / TICK))
    # The motor speed wanders slightly and the network stalls now and then.
    true = 1.7376e9 + count * TICK * (1 + 5e-5) + 0.004 * np.sin(count * TICK / 9)
    recv = true + 0.008 + np.repeat(rng.exponential(0.03, count.size // 40 + 1), 40)[: count.size]
    return count, true, (count + 61000) % 65536, np.maximum.accumulate(recv)


def test_row_clock_survives_loss_and_repeats():
    count, true, raw, recv = stream()
    # 88 percent of the packets are lost, as on the January 23 morning runs
    keep = np.random.default_rng(1).random(count.size // 40 + 1) < 0.12
    keep = np.repeat(keep, 40)[: count.size]
    clock = radar_row_clock(raw[keep], recv[keep])
    assert clock.received_fraction < 0.2 and clock.duplicate_rows == 0
    error = clock.times_s - true[keep]
    assert np.abs(error - np.median(error)).max() < 0.02
    # the header would have counted received rows only
    header = recv[keep][0] + np.arange(keep.sum()) * TICK
    assert np.abs(header - true[keep]).max() > 30
    # bursts arrive twice, as on the April high-speed run
    idx = np.concatenate(
        [np.r_[b, b] if i % 10 == 0 else b for i, b in enumerate(np.array_split(count, 300))]
    )
    twice = np.maximum.accumulate(recv[idx])
    clock = radar_row_clock(raw[idx], twice)
    assert clock.duplicate_rows == idx.size - count.size
    error = clock.times_s - true[idx]
    assert np.abs(error - np.median(error)).max() < 0.02


def test_row_clock_ignores_a_long_stall():
    count, true, raw, recv = stream(240)
    # 40 s during which every row arrives 50 to 300 ms late, as on the April morning_run_2
    t = count * TICK
    late = np.where((t > 100) & (t < 140), 0.05 + 0.25 * np.sin((t - 100) / 40 * np.pi), 0.0)
    stalled = np.maximum.accumulate(recv + late)
    error = radar_row_clock(raw, stalled).times_s - true
    assert np.abs(error - np.median(error)).max() < 0.03
    unlimited = radar_row_clock(raw, stalled, max_drift=None).times_s - true
    assert np.abs(unlimited - np.median(unlimited)).max() > 0.15
    # without a stall the limit changes nothing that matters
    quiet = radar_row_clock(raw, recv).times_s - radar_row_clock(raw, recv, max_drift=None).times_s
    assert np.abs(quiet).max() < 0.003


def test_row_clock_input_checks():
    _, _, raw, recv = stream(2)
    with pytest.raises(ValueError, match="sorted"):
        radar_row_clock(raw, recv[::-1])
    with pytest.raises(ValueError, match="Need matching"):
        radar_row_clock(raw[:-1], recv)


def png(path, ticks, stale=0):
    """One archive image: received rows on top, then rows left over from earlier sweeps."""
    img = np.zeros((400, 6011), np.uint8)
    img[: len(ticks), 8:10] = np.asarray(ticks, "<u2").view(np.uint8).reshape(-1, 2)
    img[: len(ticks), 10] = 255
    img[: len(ticks), 11 + 500] = 200
    img[len(ticks) : len(ticks) + stale, 10:] = 255
    Image.fromarray(img).save(path)


@pytest.fixture
def lossy(tmp_path, monkeypatch):
    """A sweep whose 120 rows come from two rotations 0.5 s apart."""
    src = tmp_path / "in"
    src.mkdir()
    gaps = np.r_[0, np.ones(59, int), 800 + 21, np.ones(59, int)]
    counts = np.cumsum(gaps)
    png(src / "1737654240023134.png", (counts * 14) % 5600, stale=70)
    reg = tmp_path / "reg"
    (reg / "radar_rows").mkdir(parents=True)
    for f in registry.REGISTRY_DIR.iterdir():
        if not (reg / f.name).exists():
            (reg / f.name).symlink_to(f)
    np.savez(
        reg / "radar_rows" / f"{LOSSY}.npz",
        original_us=[1737650744959409],
        synced_us=[1737654240023134],
        first_row_s=[1737654239.4],
        rows=[120],
        ticks=gaps.astype(np.uint16),
        tick_s=TICK,
    )
    monkeypatch.setattr(registry, "REGISTRY_DIR", reg)
    return src, 1737654239.4 + counts * TICK


def test_archive_uses_measured_rows(lossy):
    src, truth = lossy
    with RadarArchive(src, sequence=LOSSY) as arc:
        scan = arc[0]
        rows = scan.row_timestamps_lidar(arc.calib)[:120]
        offset = arc.calib.radar_specs.raw_fftdata_header_offset_s
        np.testing.assert_allclose(rows, truth + offset, atol=1e-6)
        # leftovers of earlier sweeps must not pass as data
        assert scan.valid_azimuths[:120].all() and not scan.valid_azimuths[120:].any()
        assert (scan.polar[:120] > 0).any(axis=1).all() and not scan.polar[120:].any()
        assert arc.timestamps[0] == pytest.approx(truth[-1], abs=1e-6)
        assert arc.midpoints_lidar()[0] == pytest.approx(0.5 * (rows[0] + rows[-1]), abs=1e-6)
        assert scan.midpoint_lidar_s(arc.calib) == pytest.approx(arc.midpoints_lidar()[0], abs=1e-6)


def test_untimed_fragments_are_skipped(lossy):
    src, truth = lossy
    png(src / "1737654241000000.png", np.arange(7) * 14, stale=113)
    with pytest.warns(UserWarning, match="Skipped 1 of 2"):
        arc = RadarArchive(src, sequence=LOSSY)
    with arc:
        assert len(arc) == 1 and arc.timestamps[0] == pytest.approx(truth[-1], abs=1e-6)
    with RadarArchive(src, sequence=LOSSY, apply_sync=False) as arc:
        assert len(arc) == 2


def test_measured_rows_survive_oxford_export(lossy, tmp_path):
    src, truth = lossy
    for clock in ("radar", "lidar"):
        seq = GOSequence(LOSSY, root=tmp_path, radar_path=src)
        out = tmp_path / clock
        export_oxford_radar_sequence(seq, out, clock=clock, include_gt=False)
        assert json.loads((out / "metadata.json").read_text())["row_times"] == "measured"
        with RadarArchive(out / "radar", sequence=LOSSY) as arc:
            offset = arc.calib.radar_specs.raw_fftdata_header_offset_s
            rows = arc[0].row_timestamps_lidar(arc.calib)[:120]
            np.testing.assert_allclose(rows, truth + offset, atol=2e-6)
            # the sweep spans 0.64 s, not the nominal 0.25 s: its middle must follow the rows
            middle = 0.5 * (truth[0] + truth[-1]) + offset
            assert arc.midpoints_lidar()[0] == pytest.approx(middle, abs=2e-6)
            assert arc[0].midpoint_lidar_s(arc.calib) == pytest.approx(middle, abs=2e-6)


def test_deskew_range_offset_and_doppler():
    """A static target must land in one place from every row while the robot drives past."""
    calib = Calibration.from_campaign("2025")
    beta, bias = 0.05, -0.45
    calib.radar_specs = type(calib.radar_specs)(
        **{
            **vars(calib.radar_specs),
            "range_offset_m": bias,
            "doppler_range_s": beta,
            "raw_fftdata_header_offset_s": 0.0,
        }
    )
    t = np.arange(0, 4, 0.02)
    poses = np.repeat(np.eye(4)[None], t.size, 0)
    poses[:, 0, 3] = 3 * t
    traj = Trajectory(t, poses)
    T = calib.T_lidar_radar
    target = np.array([15.0, 8.0, T[2, 3]])
    times = 1.0 + np.arange(8) * 0.2
    polar, az = np.zeros((8, 6000), np.float32), np.zeros(8)
    for i, ti in enumerate(times):
        rel = T[:3, :3].T @ (target - [3 * ti, 0, 0] - T[:3, 3])
        r = np.linalg.norm(rel)
        az[i] = np.arctan2(rel[1], rel[0]) % (2 * np.pi)
        closing = 3 * (T[:3, :3] @ (rel / r))[0]
        polar[i, int((r - bias - beta * closing) / 0.0438)] = 200
    scan = RadarScan(0, 0.25, polar, az, 0.0438, row_times_s=times)
    pts, _ = deskew_radar_to_lidar(scan, traj, calib, ref_time_s=0.0)
    assert len(pts) == 8
    assert np.abs(pts - target).max() < 0.03


def test_nominal_archives_are_unchanged():
    calib = Calibration.from_campaign("2025")
    scan = RadarScan(100.0, 0.25, np.zeros((400, 10)), np.zeros(400), 0.0438)
    np.testing.assert_allclose(scan.row_timestamps_lidar(calib), calib.radar_row_timestamps(100.0))
    assert SimpleNamespace(**vars(scan)).row_times_s is None


def test_every_row_table_belongs_to_a_registered_sequence():
    """A table under another name is never loaded: the registry looks it up by its own name."""
    names = {m.name for m in registry.list_sequences()}
    tables = {p.stem for p in (registry.REGISTRY_DIR / "radar_rows").glob("*.npz")}
    assert tables and tables <= names
    drifting = {m.name for m in registry.list_sequences() if "radar_timestamp_drift" in m.known_issues}
    assert drifting == {n for n in drifting if registry.get_sequence(n).radar_rows_path is not None}
    for name in tables:
        assert registry.get_sequence(name).radar_rows_path is not None


def test_row_clock_removes_the_delivery_delay():
    _, true, raw, recv = stream(30)
    late = radar_row_clock(raw, recv, delivery_delay_s=0.0).times_s
    clock = radar_row_clock(raw, recv).times_s
    np.testing.assert_allclose(late - clock, 0.008, atol=1e-6)  # epoch seconds resolve 0.2 us
    assert abs(np.median(clock - true)) < 0.004  # the stream delivers 8 ms after the measurement


def test_bev_range_offset_moves_returns_inwards():
    polar = np.zeros((400, 1000), np.float32)
    polar[:, 500] = 255
    scan = RadarScan(0, 0.25, polar, np.linspace(0, 2 * np.pi, 400, endpoint=False), 0.0438)

    def radius(img):
        return np.hypot(*(np.argwhere(img > 100) - 500).T).mean() * 0.05

    plain = scan.to_cartesian(resolution_m=0.05, size_px=1001)
    moved = scan.to_cartesian(resolution_m=0.05, size_px=1001, range_offset_m=-0.4)
    assert radius(plain) == pytest.approx(500 * 0.0438, abs=0.03)
    assert radius(moved) == pytest.approx(500 * 0.0438 - 0.4, abs=0.03)
