"""Exercise the real ZIP and integrity checks without contacting a remote service."""

import hashlib
import io
import zipfile
from dataclasses import replace

import pytest
from PIL import Image

from go_devkit import download
from go_devkit.datasets import GOCaptionDataset, GOSegmentationDataset
from go_devkit.registry import list_annotations

RGB = "rgb_segmentation"
BASE = "lwir_segmentation"
REF = "lwir_segmentation_refined"
CAP = "rgb_caption"


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    png = io.BytesIO()
    Image.new("L", (7, 5), 1).save(png, format="PNG")
    packages = {}
    urls = {}
    for pkg in list_annotations():
        path = tmp_path / pkg.filename
        with zipfile.ZipFile(path, "w") as zf:
            if pkg.key != REF:
                zf.writestr("images/train/frame.png", png.getvalue())
            if pkg.key == CAP:
                zf.writestr("short_captions/train/frame.txt", "road")
                zf.writestr("long_captions/train/frame.txt", "a long road")
            else:
                zf.writestr("masks/train/frame.png", png.getvalue())
        packages[pkg.key] = replace(
            pkg,
            url=path.as_uri(),
            size_bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        urls[path.as_uri()] = pkg.key

    opened = []
    urlopen = download.urllib.request.urlopen

    def local_only(request, **kwargs):
        opened.append(urls[request.full_url])
        return urlopen(request, **kwargs)

    monkeypatch.setattr(download, "get_annotation", packages.__getitem__)
    monkeypatch.setattr(download.urllib.request, "urlopen", local_only)
    return tmp_path / "root", opened


@pytest.mark.parametrize(
    "loader, options, keys",
    [
        (GOSegmentationDataset, {}, [RGB]),
        (GOSegmentationDataset, {"modality": "lwir"}, [BASE]),
        (GOSegmentationDataset, {"modality": "lwir", "refined_only": True}, [BASE, REF]),
        (GOSegmentationDataset, {"modality": "lwir", "use_refined_lwir": True}, [BASE, REF]),
        (GOCaptionDataset, {}, [CAP]),
    ],
)
def test_task_only_and_offline_reuse(mirror, loader, options, keys):
    root, opened = mirror
    with pytest.raises(FileNotFoundError):
        loader(root, **options)
    assert opened == [] and not root.exists()
    data = loader(root, download=True, split="train", **options)
    assert opened == keys
    assert list(root.iterdir()) == [root / "annotations"]
    assert data[0]["image"].size == (7, 5)
    if CAP in keys:
        assert data[0]["short_caption"] == "road"
    else:
        assert data[0]["is_refined_mask"] == (REF in keys)
    for key in keys:
        (root / "annotations" / download.get_annotation(key).filename).unlink()
    assert loader(root, **options).samples == data.samples
    assert loader(root, download=True, **options).samples == data.samples
    assert opened == keys


@pytest.mark.parametrize(
    "loader, options",
    [
        (GOCaptionDataset, {"package_dir": "."}),
        (GOSegmentationDataset, {"package_dir": "."}),
        (GOSegmentationDataset, {"modality": "lwir", "refined_mask_dir": "."}),
        (GOSegmentationDataset, {"refined_only": True}),
        (GOSegmentationDataset, {"label_space": "bad"}),
        (GOCaptionDataset, {"caption_type": "bad"}),
        (GOCaptionDataset, {"split": "typo"}),
        (GOSegmentationDataset, {"split": "typo"}),
    ],
)
def test_reject_invalid_settings_before_fetch(mirror, loader, options):
    root, opened = mirror
    with pytest.raises(ValueError):
        loader(root, download=True, **options)
    assert opened == [] and not root.exists()


def test_partial_v2_sync_uses_only_v2(mirror, monkeypatch):
    root, opened = mirror
    monkeypatch.setenv("GO_DATA_ROOT", str(root))
    legacy = root / "annotations" / download.get_annotation(REF).filename
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"untouched")
    v2 = root / "annotations_v2"
    v2.mkdir()
    download.download_annotations([BASE])
    opened.clear()
    data = GOSegmentationDataset(modality="lwir", refined_only=True, download=True)
    assert data.source_path.parent == data.refined_source_path.parent == v2
    assert opened == [REF] and legacy.read_bytes() == b"untouched"


def test_zip_only_cache(mirror):
    root, opened = mirror
    download.download_annotations([CAP], root=root, extract=False)
    assert GOCaptionDataset(root, download=True)[0]["short_caption"] == "road"
    assert opened == [CAP]


@pytest.mark.parametrize("digest", [None, "", "sha256=old-release\n"])
def test_unverified_tree_is_preserved_before_any_fetch(mirror, digest):
    root, opened = mirror
    archive = root / "annotations" / download.get_annotation(REF).filename
    folder = archive.with_suffix("")
    folder.mkdir(parents=True)
    if digest is not None:
        (folder / download.EXTRACT_COMPLETE_MARKER).write_text(f"source={archive.name}\n{digest}")
    (folder / "custom").write_text("keep")
    with pytest.raises(ValueError, match="download=False"):
        GOSegmentationDataset(root, modality="lwir", refined_only=True, download=True)
    assert (folder / "custom").read_text() == "keep"
    assert opened == []


def test_corrupt_local_zip_prevents_network(mirror):
    root, opened = mirror
    (archive,) = download.download_annotations([REF], root=root, extract=False).values()
    corrupt = archive.read_bytes()[:-1] + b"!"
    archive.write_bytes(corrupt)
    opened.clear()
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        GOSegmentationDataset(root, modality="lwir", refined_only=True, download=True)
    assert archive.read_bytes() == corrupt and opened == []


@pytest.mark.parametrize("truncate", [False, True])
def test_failed_integrity_check_leaves_only_good_packages(mirror, truncate):
    root, opened = mirror
    source = root.parent / download.get_annotation(REF).filename
    valid = source.read_bytes()
    source.write_bytes(valid[:-1] if truncate else valid[:-1] + b"!")
    with pytest.raises(RuntimeError, match="Size mismatch" if truncate else "SHA-256 mismatch"):
        GOSegmentationDataset(root, modality="lwir", refined_only=True, download=True)
    assert opened == [BASE, REF]
    assert not list(root.rglob("*.part"))
    assert not list((root / "annotations").glob("*refined*"))
    source.write_bytes(valid)
    data = GOSegmentationDataset(root, modality="lwir", refined_only=True, download=True)
    assert data[0]["is_refined_mask"] and opened == [BASE, REF, REF]


@pytest.mark.parametrize("loader", [GOSegmentationDataset, GOCaptionDataset])
def test_string_false_cannot_trigger_download(mirror, loader):
    root, opened = mirror
    with pytest.raises(TypeError, match="download"):
        loader(root, download="False")
    assert not root.exists() and not opened


def test_do_not_shadow_custom_package(mirror):
    root, opened = mirror
    (root / "annotations" / BASE).mkdir(parents=True)
    with pytest.raises(ValueError, match="custom package"):
        GOSegmentationDataset(root, modality="lwir", download=True)
    assert not opened


def test_directory_created_during_transfer_is_preserved(mirror, monkeypatch):
    root, opened = mirror
    fetch = download.download_url

    def concurrent_sync(url, dest, **kwargs):
        result = fetch(url, dest, **kwargs)
        folder = dest.with_suffix("")
        folder.mkdir()
        (folder / "custom").write_text("keep")
        return result

    monkeypatch.setattr(download, "download_url", concurrent_sync)
    with pytest.raises(ValueError, match="Cannot verify"):
        GOCaptionDataset(root, download=True)
    folder = (root / "annotations" / download.get_annotation(CAP).filename).with_suffix("")
    assert (folder / "custom").read_text() == "keep"
    assert opened == [CAP]


def test_cli_legacy_cache_needs_explicit_replacement(mirror):
    root, opened = mirror
    folder = (root / "annotations" / download.get_annotation(CAP).filename).with_suffix("")
    folder.mkdir(parents=True)
    marker = folder / download.EXTRACT_COMPLETE_MARKER
    marker.write_text("source=go_rgb_caption.zip\n")
    with pytest.raises(ValueError, match="Cannot verify"):
        download.download_annotations([CAP], root=root)
    assert not opened
    download.download_annotations([CAP], root=root, overwrite=True)
    assert GOCaptionDataset(root, download=True)[0]["short_caption"] == "road"
    assert opened == [CAP]


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_offline_extraction_reusable_by_verified_loader(mirror, newline):
    root, opened = mirror
    pkg = download.get_annotation(CAP)
    (archive,) = download.download_annotations([CAP], root=root, extract=False).values()
    folder = GOCaptionDataset(root).source_path.with_suffix("")
    marker = folder / download.EXTRACT_COMPLETE_MARKER
    expected = f"source={pkg.filename}\nsha256={pkg.sha256}\n".encode()
    assert marker.read_bytes() == expected
    marker.write_bytes(expected.replace(b"\n", newline))
    archive.unlink()
    assert GOCaptionDataset(root, download=True).source_path == folder
    assert opened == [CAP]


def test_legacy_cli_upgrade_reuses_only_matching_base(mirror):
    from typer.testing import CliRunner

    from go_devkit.cli import app

    root, opened = mirror
    (base,) = download.download_annotations([BASE], root=root).values()
    marker = base / download.EXTRACT_COMPLETE_MARKER
    legacy = b"source=go_lwir_segmentation.zip\r\n"
    marker.write_bytes(legacy)
    opened.clear()
    with pytest.raises(FileNotFoundError, match="--task lwir-seg-refined"):
        GOSegmentationDataset(root, modality="lwir", refined_only=True)
    cmd = ["download", "--task", "lwir-seg-refined", "--out", str(root)]
    result = CliRunner().invoke(app, cmd)
    assert result.exit_code == 0, result.exception
    assert opened == [REF] and marker.read_bytes() == legacy
    ds = GOSegmentationDataset(root, modality="lwir", refined_only=True)
    assert ds[0]["is_refined_mask"]


@pytest.mark.parametrize("change", ["extra", "edited", "missing", "other_release"])
def test_legacy_conflicts_stop_entire_request(mirror, change):
    root, opened = mirror
    (base,) = download.download_annotations([BASE], root=root).values()
    marker = base / download.EXTRACT_COMPLETE_MARKER
    marker.write_bytes(b"source=go_lwir_segmentation.zip\n")
    mask = base / "masks/train/frame.png"
    if change == "missing":
        mask.unlink()
    elif change == "extra":
        (base / "custom").write_bytes(b"extra")
    elif change == "edited":
        mask.write_bytes(b"x" * mask.stat().st_size)
    else:
        archive = base.with_suffix(".zip")
        archive.write_bytes(b"PKold-version")
    before = {p: p.read_bytes() for p in base.rglob("*") if p.is_file()}
    opened.clear()
    with pytest.raises(ValueError, match="Cannot verify|SHA-256 mismatch"):
        download.download_annotations([REF, BASE], root=root)
    assert not opened
    assert before == {p: p.read_bytes() for p in base.rglob("*") if p.is_file()}


@pytest.mark.parametrize("name", [BASE, "go_lwir_segmentation", "go_lwir_segmentation.zip"])
def test_do_not_shadow_top_level_data(mirror, name):
    root, opened = mirror
    custom = root / name
    root.mkdir()
    if custom.suffix:
        custom.write_bytes(b"custom archive")
    else:
        custom.mkdir()
    with pytest.raises(ValueError, match="custom package"):
        GOSegmentationDataset(root, modality="lwir", download=True)
    assert not opened and not (root / "annotations").exists()


def test_no_overwrite_when_another_writer_wins(mirror, monkeypatch):
    root, opened = mirror
    dest = root / "annotations" / download.get_annotation(CAP).filename
    fetch = download.urllib.request.urlopen

    def race(*args, **kwargs):
        dest.write_bytes(b"another writer")
        return fetch(*args, **kwargs)

    monkeypatch.setattr(download.urllib.request, "urlopen", race)
    with pytest.raises(FileExistsError):
        GOCaptionDataset(root, download=True)
    assert dest.read_bytes() == b"another writer" and opened == [CAP]
    assert not list(root.rglob("*.part"))
    assert not dest.with_suffix("").exists()


def test_archive_changed_after_verification(mirror, monkeypatch):
    root, _ = mirror
    fetch = download.download_url

    def modified(*args, **kwargs):
        saved = fetch(*args, **kwargs)
        with zipfile.ZipFile(saved, "a") as zf:
            zf.writestr("later", "changed")
        return saved

    monkeypatch.setattr(download, "download_url", modified)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        GOCaptionDataset(root, download=True)
    assert not list(root.rglob(download.EXTRACT_COMPLETE_MARKER))
    assert not list(root.rglob("*stage*"))


def test_extraction_uses_snapshot_if_archive_changes_later(mirror, monkeypatch):
    root, _ = mirror
    snapshot = download._snapshot_zip

    def modified(archive, *args):
        digest = snapshot(archive, *args)
        archive.write_bytes(b"changed")
        return digest

    monkeypatch.setattr(download, "_snapshot_zip", modified)
    assert GOCaptionDataset(root, download=True)[0]["short_caption"] == "road"


def test_empty_v2_directory_is_separate_from_same_key_legacy(mirror):
    root, opened = mirror
    legacy = root / "annotations" / "go_lwir_segmentation"
    legacy.mkdir(parents=True)
    (legacy / "custom").write_text("original")
    (root / "annotations_v2").mkdir()
    result = GOSegmentationDataset(root, modality="lwir", download=True)
    assert result.source_path.parent == root / "annotations_v2"
    assert opened == [BASE] and (legacy / "custom").read_text() == "original"


def test_concurrent_identical_archive_is_reused(mirror, monkeypatch):
    root, opened = mirror
    name = download.get_annotation(CAP).filename
    dest = root / "annotations" / name
    fetch = download.urllib.request.urlopen

    def race(*args, **kwargs):
        dest.write_bytes((root.parent / name).read_bytes())
        return fetch(*args, **kwargs)

    monkeypatch.setattr(download.urllib.request, "urlopen", race)
    assert GOCaptionDataset(root, download=True)[0]["short_caption"] == "road"
    assert opened == [CAP] and not list(root.rglob("*.part"))


@pytest.mark.skipif(download.os.name == "nt", reason="Windows uses non-replacing rename")
def test_unsupported_links_fail_before_transfer(mirror, monkeypatch):
    root, opened = mirror

    def unavailable(*args):
        raise OSError("Unsupported")

    monkeypatch.setattr(download.os, "link", unavailable)
    with pytest.raises(OSError, match="hard link"):
        GOCaptionDataset(root, download=True)
    assert not opened and not list(root.rglob("*.part"))


def test_recovery_advice_for_missing_marker(mirror):
    root, opened = mirror
    (root / "annotations" / "go_rgb_caption").mkdir(parents=True)
    with pytest.raises(ValueError, match="clean root") as error:
        GOCaptionDataset(root, download=True)
    assert "restore" not in str(error.value) and not opened


def test_mini_cache_advice(tmp_path):
    folder = download.download_mini(tmp_path)
    (folder / download.EXTRACT_COMPLETE_MARKER).write_bytes(b"invalid")
    with pytest.raises(ValueError, match="GO-Mini") as error:
        download.download_mini(tmp_path)
    assert "download=False" not in str(error.value)


def test_other_process_installs_identical_extraction(mirror, monkeypatch):
    import shutil
    from pathlib import Path

    root, opened = mirror
    rename = Path.rename
    folder = root / "annotations" / "go_rgb_caption"

    def race(self, dest):
        if dest == folder:
            shutil.copytree(self, dest)
            raise FileExistsError("winner installed folder")
        return rename(self, dest)

    monkeypatch.setattr(Path, "rename", race)
    assert GOCaptionDataset(root, download=True)[0]["short_caption"] == "road"
    assert opened == [CAP] and not list(root.rglob("*stage*"))
