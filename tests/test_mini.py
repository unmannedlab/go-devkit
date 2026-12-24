import hashlib
import json
import re
import socket
from pathlib import Path
from urllib.error import URLError

import numpy as np
import pytest
from typer.testing import CliRunner

from go_devkit import __version__, download
from go_devkit.cli import app
from go_devkit.config import DataPaths
from go_devkit.datasets import GOMini, GOSegmentationDataset
from go_devkit.download import MINI_FILENAME, TASK_PRESETS, download_mini
from go_devkit.viz.annotations import compare_masks


def test_v2_sync_precedence(tmp_path):
    paths = DataPaths.resolve(tmp_path)
    legacy = tmp_path / "annotations" / "go_rgb_segmentation"
    legacy.mkdir(parents=True)
    assert paths.find_annotation_dir("rgb_segmentation") == legacy
    v2 = tmp_path / "annotations_v2" / "go_rgb_segmentation.zip"
    v2.parent.mkdir()
    assert paths.find_annotation_dir("rgb_segmentation") == legacy
    (v2.parent / "go_rgb_caption.zip").touch()
    assert paths.find_annotation_dir("rgb_segmentation") is None
    with pytest.raises(FileNotFoundError, match="annotations_v2.*incomplete.*annotations/"):
        GOSegmentationDataset(tmp_path)
    v2.touch()
    assert paths.find_annotation_dir("rgb_segmentation") == v2
    assert TASK_PRESETS["lwir-seg-refined"]["annotations"] == [
        "lwir_segmentation",
        "lwir_segmentation_refined",
    ]


def test_agreement_ignores_refined_void():
    ref = np.array([[0, 1], [1, 2]])
    assert compare_masks(ref, ref)["changed_pixels"] == 0
    result = compare_masks(np.array([[2, 2], [1, 2]]), ref)
    assert result["changed_pixels"] == 1
    assert result["total_evaluated_pixels"] == 3
    assert result["mIoU"] == 0.5
    with pytest.raises(ValueError, match="non-void"):
        compare_masks(ref, np.zeros_like(ref))


@pytest.fixture
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("GO_DATA_ROOT", str(tmp_path / "cache"))

    def fail(*args, **kwargs):
        pytest.fail("Sample tests must work offline")

    monkeypatch.setattr(socket, "create_connection", fail)
    assert download.MINI_CHECKOUT.is_file(), "Missing GO-Mini in checkout or sdist"


def test_mini_end_to_end(tmp_path, offline):
    runner = CliRunner()
    root = tmp_path / "data"
    result = runner.invoke(app, ["download", "--task", "mini", "--out", str(root)])
    assert result.exit_code == 0, result.exception
    mini = GOMini(root)
    assert len(mini) == 12
    manifest = json.loads((mini.path / "manifest.json").read_text())
    assert manifest["split"] == "train"
    for name, meta in manifest["files"].items():
        data = (mini.path / name).read_bytes()
        assert len(data) == meta["bytes"]
        assert hashlib.sha256(data).hexdigest() == meta["sha256"]
    assert sum(s["campaign"] == "2024" for s in mini.samples) == 6
    for sample in mini:
        dt = int(sample["lwir_id"]) - int(sample["rgb_id"])
        assert dt == sample["lwir_minus_rgb_ns"]
        assert abs(dt) <= 10_000_000
        assert sample["rgb"].size == sample["rgb_mask"].shape[::-1] == (1440, 1080)
        assert sample["lwir"].mode == "L"
        assert (
            sample["lwir"].size == sample["projected"].shape[::-1] == sample["refined"].shape[::-1]
        )
        assert sample["short_caption"] and sample["long_caption"]
    assert not (root / "annotations").exists()
    out = tmp_path / "gallery"
    result = runner.invoke(app, ["demo", "--root", str(root), "-o", str(out)])
    assert result.exit_code == 0, result.exception
    scores = json.loads((out / "scores.json").read_text())
    assert len(scores) == 12
    assert scores[0]["changed_pixels"] == 23988
    assert scores[0]["mIoU"] == 0.586917
    page = (out / "index.html").read_text(encoding="utf-8")
    assert page.count("<article") == 12
    assert re.search(r"background:rgb\(\d+, \d+, \d+\)", page)


def test_mini_preserves_existing_data(tmp_path, offline):
    target = tmp_path / Path(MINI_FILENAME).stem
    target.mkdir()
    with pytest.raises(FileExistsError, match="unmanaged"):
        download_mini(tmp_path)
    assert not (tmp_path / MINI_FILENAME).exists()
    target.rmdir()
    (tmp_path / MINI_FILENAME).write_bytes(b"PKbad")
    with pytest.raises(ValueError, match="size.*SHA-256.*--task mini --overwrite") as error:
        download_mini(tmp_path)
    assert download.MINI_SHA256 in str(error.value)
    assert download_mini(tmp_path, overwrite=True).is_dir()
    (tmp_path / "index.html").write_text("existing")
    result = CliRunner().invoke(app, ["demo", "--out", str(tmp_path)])
    assert result.exit_code != 0
    assert (tmp_path / "index.html").read_text() == "existing"


def test_pinned_release_and_failed_transfer(tmp_path, monkeypatch, offline):
    checkout = download.MINI_CHECKOUT
    monkeypatch.setattr(download, "MINI_CHECKOUT", tmp_path / "no-checkout")
    assert f"/v{__version__}/samples/" in download.MINI_URL
    notebook = checkout.parents[1] / "notebooks" / "01_thermal_labels.ipynb"
    source = "".join(json.loads(notebook.read_text(encoding="utf-8"))["cells"][1]["source"])
    assert f'release = "{__version__}"' in source
    assert ".git@v{release}" in source

    def unavailable(request, **kwargs):
        assert request.full_url == download.MINI_URL
        raise URLError("offline")

    monkeypatch.setattr(download.urllib.request, "urlopen", unavailable)
    with pytest.raises(RuntimeError, match="offline.*Copy a verified") as error:
        download_mini(tmp_path)
    archive = tmp_path / MINI_FILENAME
    assert str(archive) in str(error.value)
    assert not archive.exists()
    archive.write_bytes(b"previous file")

    def interrupted(request, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(download.urllib.request, "urlopen", interrupted)
    with pytest.raises(KeyboardInterrupt):
        download_mini(tmp_path, overwrite=True)
    assert archive.read_bytes() == b"previous file"
    assert not list(tmp_path.glob("*.part"))


def test_demo_recovers_interrupted_write(tmp_path, monkeypatch, offline):
    runner = CliRunner()
    out = tmp_path / "gallery"
    args = ["demo", "--out", str(out)]
    replace = Path.replace

    def fail_page(self, target):
        if target == out / "index.html":
            raise OSError("simulated interruption")
        return replace(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_page)
        failed = runner.invoke(app, args)
        assert "simulated interruption" in str(failed.exception)
    assert (out / "scores.json").is_file()
    assert not (out / "index.html").exists()
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.exception
    assert (out / "index.html").is_file()


def test_auto_caption_source(tmp_path, offline):
    captions = tmp_path / "cache/annotations_v2/rgb_caption/short_captions/train"
    captions.mkdir(parents=True)
    (captions / "123.txt").write_text("Snow on the trail.")
    pred = tmp_path / "captions.json"
    pred.write_text('{"123":"Snow on the trail."}')
    result = CliRunner().invoke(app, ["eval", "caption", "--pred-json", str(pred)])
    assert result.exit_code == 0, result.exception
    assert json.loads(result.stdout)["results"]["matched_samples"] == 1


def test_release_files_reference_same_version():
    root = download.MINI_CHECKOUT.parents[1]
    wheel = f"great_outdoors_devkit-{__version__}-py3-none-any.whl"
    starter = f"v{__version__}/go-mini-starter-{__version__}.zip"
    for name in ("README.md", "RELEASE.md"):
        text = (root / name).read_text(encoding="utf-8")
        assert wheel in text and starter in text
    calibration = json.loads((root / "notebooks/02_calibration.ipynb").read_text(encoding="utf-8"))
    assert f"go-devkit {__version__}" in "".join(calibration["cells"][0]["source"])


def test_repository_transfer_links():
    import zipfile

    root = download.MINI_CHECKOUT.parents[1]
    repo = "unmannedlab/go-devkit"
    assert (
        download.MINI_URL
        == f"https://raw.githubusercontent.com/{repo}/v{__version__}/samples/{MINI_FILENAME}"
    )
    for name in (
        "README.md",
        "RELEASE.md",
        "CITATION.cff",
        "pyproject.toml",
        ".agents/plugins/go-devkit/plugin.json",
        "notebooks/01_thermal_labels.ipynb",
    ):
        assert f"https://github.com/{repo}" in (root / name).read_text(encoding="utf-8")
    with zipfile.ZipFile(download.MINI_CHECKOUT) as z:
        assert f"https://github.com/{repo}" in z.read("NOTICE.txt").decode()


def test_mini_reuses_verified_older_zip(tmp_path, monkeypatch):
    import zipfile

    archive = tmp_path / MINI_FILENAME
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("NOTICE.txt", b"prior notice")
        z.writestr("data", b"unchanged")
    data = archive.read_bytes()
    monkeypatch.setattr(download, "_PRE_TRANSFER_MINI_SIZE", len(data))
    monkeypatch.setattr(download, "_PRE_TRANSFER_MINI_SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(download, "download_url", lambda *a, **k: pytest.fail("unexpected fetch"))
    folder = download_mini(tmp_path)
    assert (folder / "data").read_bytes() == b"unchanged"
    assert archive.read_bytes() == data


def test_pre_transfer_extraction_without_zip(tmp_path, monkeypatch, offline):
    target = download_mini(tmp_path)
    (tmp_path / MINI_FILENAME).unlink()
    old_notice = b"earlier repository notice"
    (target / "NOTICE.txt").write_bytes(old_notice)
    monkeypatch.setattr(
        download, "_PRE_TRANSFER_NOTICE_SHA256", hashlib.sha256(old_notice).hexdigest()
    )
    (target / download.EXTRACT_COMPLETE_MARKER).write_bytes(f"source={MINI_FILENAME}\n".encode())
    assert download_mini(tmp_path) == target
    assert (target / "NOTICE.txt").read_bytes() == old_notice
    (target / "manifest.json").write_text("local edits")
    with pytest.raises(ValueError, match="Cannot verify"):
        download_mini(tmp_path)
