"""Exercise the public path with a tiny archive and no network."""

import hashlib
import zipfile
from pathlib import Path

import pytest

from go_devkit import download as dl
from go_devkit import trajectories as tr
from go_devkit._assets import selection
from go_devkit.config import DataPaths

NAME = "2025-01-24-13-07-50"


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture()
def bundle(monkeypatch, tmp_path):
    files = {
        "recordings.csv": f"year,recording,lab,preview,estimates\n2025,{NAME},B3,2,3\n",
        f"2025/{NAME}/poses.csv": (
            "index,epoch_us,x,y,z,qx,qy,qz,qw,interval,status,scoring,datum,prior_segment,reason,alerts,v3_flag,v3_warning\n"
            "0,1000000,1,2,3,0,0,0,1,1,preview,0,local,1,,,0,\n"
            "1,1010000,1,2,3,0,0,0,1,1,diagnostic,0,local,,gap,,1,weak\n"
            "2,1020000,,,,,,,,,excluded,0,local,,damage,,1,\n"
            "3,1030000,1,2,3,0,0,0,1,2,preview,0,local,2,,,0,\n"
        ),
        f"2025/{NAME}/intervals.csv": "interval,dense_file\n1,grid.tum\n2,\n",
        f"2025/{NAME}/grid.tum": "1.000000 1 2 3 0 0 0 1\n1.010000 1 2 3 0 0 0 1\n",
    }
    files["SHA256SUMS"] = "".join(f"{sha(v.encode())}  {k}\n" for k, v in files.items())
    monkeypatch.setattr(tr, "_MANIFEST_SHA256", sha(files["SHA256SUMS"].encode()))
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for k, v in files.items():
            z.writestr(f"{dl.TRAJECTORY_FOLDER}/{k}", v)
    monkeypatch.setattr(dl, "TRAJECTORY_SIZE", archive.stat().st_size)
    monkeypatch.setattr(dl, "TRAJECTORY_SHA256", sha(archive.read_bytes()))
    monkeypatch.setattr(dl, "TRAJECTORY_URL", archive.as_uri())
    return tmp_path / "root"


def test_trajectory_task_and_sync_cache(bundle):
    paths = DataPaths.resolve(bundle)
    (a,) = selection(paths, "trajectories", None, None, True, False, None)
    assert a.check() == "missing"
    assert a.path == bundle / "trajectories" / "v4.0.0" / dl.TRAJECTORY_FILENAME
    assert dl.download_trajectories(bundle, extract=False) == a.path
    assert a.check() == "verified"
    folder = Path(dl.download_task("trajectories", root=bundle)["trajectories"])
    assert folder == dl.download_trajectories(bundle)
    assert not paths.bags_dir.exists() and not paths.calibration_dir.exists()
    assert a in selection(paths, None, None, None, True, False, None)
    with pytest.raises(ValueError, match="--split"):
        list(selection(paths, "trajectories", None, None, True, False, "test"))
    a.path.write_bytes(a.path.read_bytes() + b"!")
    with pytest.raises(ValueError):
        dl.download_trajectories(bundle)


def test_masks_dense_and_breaks(bundle):
    dl.download_trajectories(bundle)
    t = tr.FusedTrajectory(NAME + "_newcal.bag", root=bundle)
    assert [len(seg) for seg in t.segments] == [1, 1]
    with pytest.raises(KeyError):
        t.at_us(1010000)
    full = tr.FusedTrajectory("B3", root=bundle, include_diagnostic=True)
    assert [len(seg) for seg in full.segments] == [2, 1]
    assert full.at_us(1010000).status == "diagnostic"
    assert [p.status for p in full.dense(0)] == ["preview", "diagnostic"]
    assert not any(p.scoring for p in full.dense(0))
    with pytest.raises(KeyError):
        full.at_us(1020000)
    with pytest.raises(ValueError):
        full.slice_us(1000000, 1030000)
    assert (
        tr._recording("route1_morning_2024-04-23-08-24-52.bag")
        == "tamu_route1_morning_2024-04-23-08-24-52"
    )


def test_reader_checks_files_and_pinned_manifest(bundle):
    path = dl.download_trajectories(bundle)
    (path / "recordings.csv").write_text("wrong")
    with pytest.raises(ValueError, match="recordings.csv"):
        tr.FusedTrajectory(NAME, root=bundle)
    (path / "SHA256SUMS").write_text(f"{sha(b'wrong')}  recordings.csv\n")
    with pytest.raises(ValueError, match="manifest"):
        tr.FusedTrajectory(NAME, root=bundle)


def test_unmanaged_extraction_preserved(bundle):
    existing = bundle / "trajectories/v4.0.0/unpacked"
    existing.mkdir(parents=True)
    (existing / "user").write_text("keep")
    with pytest.raises(FileExistsError):
        dl.download_trajectories(bundle, overwrite=True)
    assert (existing / "user").read_text() == "keep"


def test_continuous_route_is_opt_in(bundle, monkeypatch):
    archive = bundle.parent / "continuous.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(f"{dl.ROUTE1_FOLDER}/poses.csv", "epoch_us,source,scoring\n")
    monkeypatch.setattr(dl, "ROUTE1_URL", archive.as_uri())
    monkeypatch.setattr(dl, "ROUTE1_SIZE", archive.stat().st_size)
    monkeypatch.setattr(dl, "ROUTE1_SHA256", sha(archive.read_bytes()))
    paths = DataPaths.resolve(bundle)
    (item,) = selection(paths, "route1-continuous", None, None, True, False, None)
    original = dl.download_trajectories(bundle)
    assert item.check() == "missing"
    assert item.path == bundle / "trajectories" / "v4.1.0" / dl.ROUTE1_FILENAME
    assert item in selection(paths, None, None, None, True, False, None)
    assert dl.download_route1_continuous(bundle, extract=False) == item.path
    assert item.check() == "verified"
    folder = Path(dl.download_task("route1-continuous", root=bundle)["trajectories"])
    assert (folder / "poses.csv").is_file()
    assert folder == item.resume(paths)
    assert folder != original and (original / "recordings.csv").is_file()
    assert not paths.bags_dir.exists() and not paths.calibration_dir.exists()
    assert [len(seg) for seg in tr.FusedTrajectory(NAME, root=bundle).segments] == [1, 1]
    item.path.write_bytes(archive.read_bytes().replace(b"poses.csv", b"wrong.csv"))
    with pytest.raises(ValueError, match="SHA-256"):
        item.check()
    with pytest.raises(ValueError):
        dl.download_route1_continuous(bundle)


def continuous_fixture(bundle, monkeypatch, *, step=100000, score=0):
    files = {
        "recordings.csv": f"lab,recording,folder,poses\nB3,{NAME},2025/{NAME},2\n",
        f"2025/{NAME}/poses.csv": (
            "epoch_us,x,y,z,qx,qy,qz,qw,scoring,source,quality,notes,v4_index,v4_interval,v4_reason,v4_alerts,v3_flag,v3_warning,v3_zone,gap_id,radar_distance_s\n"
            "1000000,1,2,3,0,0,0,1,0,v4_scan,preview,kept,0,0,scope,alert,2,warning,A1,,\n"
            f"{1000000 + step},2,2,3,0,0,0,1,{score},gyro_interpolation,diagnostic,model_time|no_v4_scan,,,,,,,,1,\n"
        ),
    }
    sums = "".join(f"{sha(v.encode())}  {k}\n" for k, v in files.items())
    archive = bundle.parent / "tracks.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for k, v in {**files, "SHA256SUMS": sums}.items():
            z.writestr(f"{dl.CONTINUOUS_FOLDER}/{k}", v)
    monkeypatch.setattr(dl, "CONTINUOUS_SIZE", archive.stat().st_size)
    monkeypatch.setattr(dl, "CONTINUOUS_SHA256", sha(archive.read_bytes()))
    monkeypatch.setattr(dl, "CONTINUOUS_URL", archive.as_uri())
    monkeypatch.setattr(tr, "_CONTINUOUS_MANIFEST", sha(sums.encode()))


def test_continuous_task_reader_and_isolation(bundle, monkeypatch):
    continuous_fixture(bundle, monkeypatch)
    paths = DataPaths.resolve(bundle)
    (asset,) = selection(paths, "continuous", None, None, True, False, None)
    assert asset in selection(paths, None, None, None, True, False, None)
    assert asset.check() == "missing"
    with pytest.raises(FileNotFoundError):
        tr.continuous_poses(NAME, root=bundle)
    assert dl.download_continuous(bundle, extract=False) == asset.path
    assert asset.check() == "verified"
    folder = Path(dl.download_task("continuous", root=bundle)["trajectories"])
    assert folder == asset.resume(paths)
    assert not (bundle / "trajectories/v4.0.0").exists()
    assert not (bundle / "trajectories/v4.1.0").exists()
    assert not paths.calibration_dir.exists() and not paths.bags_dir.exists()
    rows = tr.continuous_poses(NAME + "_newcal.bag", root=bundle)
    assert rows == tr.continuous_poses("B3", root=folder.parent)
    assert rows[0].v4_reason == "scope" and rows[0].v4_alerts == "alert"
    assert rows[1].gap_id == 1 and rows[1].radar_distance_s is None
    assert rows[0].v4_index == 0 and rows[0].v4_interval == 0
    assert rows[1].source == "gyro_interpolation" and rows[1].v4_index is None
    assert rows[1].notes == ("model_time", "no_v4_scan") and not rows[1].scoring
    with pytest.raises(KeyError):
        tr.continuous_poses("A", root=bundle)
    dl.download_trajectories(bundle)
    assert len(tr.FusedTrajectory("B3", root=bundle).segments) == 2
    (folder / "2025" / NAME / "poses.csv").write_text("tampered")
    with pytest.raises(ValueError, match="Check failed"):
        tr.continuous_poses(NAME, root=bundle)
    (folder / "SHA256SUMS").write_text("tampered")
    with pytest.raises(ValueError, match="manifest mismatch"):
        tr.continuous_poses(NAME, root=bundle)
    asset.path.write_bytes(asset.path.read_bytes().replace(b"poses.csv", b"wrong.csv"))
    with pytest.raises(ValueError, match="SHA-256"):
        asset.check()


@pytest.mark.parametrize("step,score", [(150001, 0), (0, 0), (100000, 1)])
def test_continuous_clock_and_scoring(bundle, monkeypatch, step, score):
    continuous_fixture(bundle, monkeypatch, step=step, score=score)
    dl.download_continuous(bundle)
    with pytest.raises(ValueError, match="continuous"):
        tr.continuous_poses(NAME, root=bundle)
