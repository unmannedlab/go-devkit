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
