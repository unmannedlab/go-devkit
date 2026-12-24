"""Split-safe refinement and optional PyTorch batching for GO annotations."""

import numpy as np
import pytest
from PIL import Image

from go_devkit.datasets import GOCaptionDataset, GOSegmentationDataset
from go_devkit.io.annotations import discover_segmentation_samples


def _write(path, color=1, mode="L"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, (7, 5), color).save(path)
    return path


def _pair(root, split="train", name="frame"):
    _write(root / "images" / split / f"{name}.png", 255)
    return _write(root / "masks" / split / f"{name}.png")


@pytest.mark.parametrize("manifest", [False, True])
def test_missing_refinement_never_borrows_another_split(tmp_path, manifest):
    base, ref = tmp_path / "base", tmp_path / "ref"
    original = _pair(base)
    if manifest:
        (base / "train.txt").write_text("images/train/frame.png\n")
    wrong = _write(ref / "masks/test/frame.png")
    for source in [ref, wrong.parent]:
        opts = {"split": "train", "refined_mask_source": source}
        (mixed,) = discover_segmentation_samples(base, **opts)
        assert mixed.mask_path == original and not mixed.is_refined_mask
        assert discover_segmentation_samples(base, **opts, refined_only=True) == []


def test_distinct_refinements_per_split(tmp_path):
    base, ref = tmp_path / "base", tmp_path / "ref"
    for split in ("train", "val", "test"):
        _pair(base, split)
        _write(ref / split / "frame.png")
    samples = discover_segmentation_samples(base, refined_mask_source=ref, refined_only=True)
    assert len(samples) == 3
    assert all(s.mask_path == ref / s.split / "frame.png" for s in samples)


@pytest.mark.parametrize("folder", ["train", ""])
def test_duplicate_refinement_rejected(tmp_path, folder):
    base, ref = tmp_path / "base", tmp_path / "ref"
    _pair(base)
    for subdir in ("first", "second"):
        _write(ref / folder / subdir / "frame.png")
    with pytest.raises(ValueError, match="Duplicate refined mask"):
        discover_segmentation_samples(base, refined_mask_source=ref)


@pytest.mark.parametrize("manifest", [False, True])
def test_unsplit_refinements_require_unique_ids_across_entire_source(tmp_path, manifest):
    base, ref = tmp_path / "base", tmp_path / "ref"
    _pair(base)
    if manifest:
        (base / "train.txt").write_text("images/train/frame.png\n")
    path = _write(ref / "frame.png")
    opts = {"split": "train", "refined_mask_source": ref, "refined_only": True}
    (sample,) = discover_segmentation_samples(base, **opts)
    assert sample.mask_path == path and sample.is_refined_mask
    _pair(base, "test")
    if manifest:
        (base / "test.txt").write_text("images/test/frame.png\n")
    with pytest.raises(ValueError, match="Ambiguous"):
        discover_segmentation_samples(base, **opts)


def test_refined_only_requires_a_source(tmp_path):
    _pair(tmp_path)
    with pytest.raises(ValueError, match="refined_mask_source"):
        discover_segmentation_samples(tmp_path, refined_only=True)


@pytest.fixture
def data(tmp_path):
    for name in ("first", "second"):
        _pair(tmp_path, name=name)
        _write(tmp_path / "images/train" / f"{name}.png", (255, 0, 128), "RGB")
        for kind in ("short", "long"):
            path = tmp_path / f"{kind}_captions/train/{name}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{kind} {name}")
    return tmp_path


def test_pil_defaults_and_missing_caption_image(data):
    item = GOSegmentationDataset(package_dir=data)[0]
    assert isinstance(item["image"], Image.Image)
    assert isinstance(item["mask"], np.ndarray)
    captions = GOCaptionDataset(package_dir=data)
    assert isinstance(captions[0]["image"], Image.Image)
    captions.samples[0].image_path.unlink()
    assert captions[0]["image"] is None
    with pytest.raises(FileNotFoundError, match="first"):
        GOCaptionDataset(package_dir=data, as_torch=True)[0]


def _flip(image):
    return np.asarray(image)[:, ::-1]


def _flip_pair(image, mask):
    return _flip(image), mask[:, ::-1]


@pytest.mark.parametrize("transform", [False, True])
def test_tensor_batches(data, transform):
    torch = pytest.importorskip("torch")
    options = {"package_dir": data, "as_torch": True, "split": "train"}
    seg = GOSegmentationDataset(**options, transform=_flip_pair if transform else None)
    cap = GOCaptionDataset(**options, transform=_flip if transform else None)
    for ds in (seg, cap):
        batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=2)))
        assert batch["image"].shape == (2, 3, 5, 7)
        assert batch["image"].dtype == torch.float32
        torch.testing.assert_close(batch["image"][0, :, 0, 0], torch.tensor([1.0, 0.0, 128 / 255]))
        if ds is seg:
            assert batch["mask"].shape == (2, 5, 7)
            assert batch["mask"].dtype == torch.int64
            assert batch["mask"].eq(1).all()
        else:
            assert batch["short_caption"] == ["short first", "short second"]
            assert batch["long_caption"] == ["long first", "long second"]


def test_normalized_tensors_and_floats_are_not_rescaled(data):
    torch = pytest.importorskip("torch")
    image = torch.full((3, 5, 7), -1.25)
    target = torch.ones(1, 5, 7, dtype=torch.int32)
    sample = GOSegmentationDataset(
        package_dir=data, as_torch=True, transform=lambda im, mask: (image, target)
    )[0]
    torch.testing.assert_close(sample["image"], image)
    torch.testing.assert_close(sample["mask"], target[0].long())
    captions = GOCaptionDataset(
        package_dir=data, as_torch=True, transform=lambda im: np.full((5, 7, 3), -1.25)
    )
    torch.testing.assert_close(captions[0]["image"], image)


def test_thermal_identity_transform_and_bad_shapes(tmp_path):
    torch = pytest.importorskip("torch")
    _pair(tmp_path)
    ds = GOSegmentationDataset(
        package_dir=tmp_path, modality="lwir", as_torch=True, transform=lambda im, mask: (im, mask)
    )
    sample = ds[0]
    torch.testing.assert_close(sample["image"], torch.ones(1, 5, 7))
    ds.transform = lambda im, mask: (im, mask[1:])
    with pytest.raises(ValueError, match="mask"):
        ds[0]
    ds.transform = lambda im, mask: (np.zeros((5, 7, 6)), mask)
    with pytest.raises(ValueError, match="image"):
        ds[0]


def test_mixed_split_layout_never_falls_back_to_a_loose_mask(tmp_path):
    base, ref = tmp_path / "base", tmp_path / "ref"
    _pair(base)
    _write(ref / "test/other.png")
    _write(ref / "frame.png")
    assert (
        discover_segmentation_samples(
            base, split="train", refined_mask_source=ref, refined_only=True
        )
        == []
    )


def test_mask_channel_and_interpolation_guard(data):
    torch = pytest.importorskip("torch")
    ds = GOSegmentationDataset(
        package_dir=data, as_torch=True, transform=lambda im, mask: (im, mask[..., None])
    )
    torch.testing.assert_close(ds[0]["mask"], torch.ones((5, 7), dtype=torch.int64))
    ds.transform = lambda im, mask: (im, mask + 0.5)
    with pytest.raises(ValueError, match="integer mask IDs"):
        ds[0]


@pytest.mark.parametrize(
    "source",
    [
        "test/masks",
        "test/labels",
        "test",
        "test/lwir_masks_refined",
        "test/masks/scene",
        "test/scene/masks",
    ],
)
def test_refinement_source_inside_other_split(tmp_path, monkeypatch, source):
    base, ref = tmp_path / "base", tmp_path / "ref"
    original = _pair(base)
    _write(ref / source / "frame.png")
    monkeypatch.chdir(ref / source)
    for path in (ref / source, "."):
        opts = {"split": "train", "refined_mask_source": path}
        (sample,) = discover_segmentation_samples(base, **opts)
        assert sample.mask_path == original and not sample.is_refined_mask
        assert discover_segmentation_samples(base, **opts, refined_only=True) == []


@pytest.mark.parametrize(
    "layout", ["folders", "one_column", "two_columns", "unlisted", "missing_file"]
)
def test_unsplit_mask_cannot_disambiguate_incomplete_pairs(tmp_path, layout):
    base, ref = tmp_path / "base", tmp_path / "ref"
    _pair(base)
    _write(ref / "frame.png")
    if layout != "missing_file":
        _write(base / "images/test/frame.png")
    if layout != "folders":
        (base / "train.txt").write_text("images/train/frame.png\n")
        if layout != "unlisted":
            line = "images/test/frame.png"
            if layout == "two_columns":
                line += " masks/test/frame.png"
            (base / "test.txt").write_text(line + "\n")
    with pytest.raises(ValueError, match="Ambiguous"):
        discover_segmentation_samples(base, split="train", refined_mask_source=ref)


def test_incomplete_other_split_does_not_affect_explicit_match(tmp_path):
    base, ref = tmp_path / "base", tmp_path / "ref"
    _pair(base)
    _write(base / "images/test/frame.png")
    expected = _write(ref / "train/frame.png")
    (sample,) = discover_segmentation_samples(base, split="train", refined_mask_source=ref)
    assert sample.mask_path == expected and sample.is_refined_mask


@pytest.mark.parametrize("folder", ["images", "image", "imgs", "pylon_camera_node"])
def test_refinement_packages_ignore_source_images(tmp_path, folder):
    base, ref = tmp_path / "base", tmp_path / "ref"
    original = _pair(base)
    _write(ref / folder / "train/frame.jpg")
    _write(ref / folder / "train/scene/frame.jpg")
    for source in (ref, ref / folder, ref / folder / "train", ref / folder / "train/scene"):
        opts = {"split": "train", "refined_mask_source": source}
        (sample,) = discover_segmentation_samples(base, **opts)
        assert sample.mask_path == original and not sample.is_refined_mask
        assert discover_segmentation_samples(base, **opts, refined_only=True) == []
    expected = _write(ref / "masks/train/frame.png")
    (sample,) = discover_segmentation_samples(base, split="train", refined_mask_source=ref)
    assert sample.mask_path == expected and sample.is_refined_mask


def test_package_named_test_uses_explicit_child_splits(tmp_path):
    base, ref = tmp_path / "base", tmp_path / "test"
    for split in ("train", "val", "test"):
        _pair(base, split)
        _write(ref / split / "frame.png")
    pairs = discover_segmentation_samples(base, refined_mask_source=ref, refined_only=True)
    assert len(pairs) == 3
    assert all(s.mask_path == ref / s.split / "frame.png" for s in pairs)


def test_conflicting_nested_labels_rejected(tmp_path):
    base, ref = tmp_path / "base", tmp_path / "ref"
    _pair(base)
    _write(ref / "train/test/frame.png")
    with pytest.raises(ValueError, match="Ambiguous split"):
        discover_segmentation_samples(base, refined_mask_source=ref)


@pytest.mark.parametrize(
    "kwargs", [{"refined_only": True}, {"use_refined_lwir": True}, {"refined_mask_dir": "ref"}]
)
def test_rgb_rejects_thermal_flags_before_looking_up_files(tmp_path, kwargs):
    with pytest.raises(ValueError, match='modality="lwir"'):
        GOSegmentationDataset(root=tmp_path, modality="rgb", **kwargs)


@pytest.mark.parametrize(
    "parent, child",
    [
        ("lwir/refined", "train"),
        ("rgb/refined", "train"),
        ("refined", "lwir/train"),
        ("refined", "rgb/train"),
    ],
)
def test_modality_folders_preserve_refinements(tmp_path, parent, child):
    base, ref = tmp_path / "base", tmp_path / parent
    _pair(base)
    mask = _write(ref / child / "frame.png", 3)
    _write(ref / "images/lwir/train/frame.png", 128)
    for only in (False, True):
        ds = GOSegmentationDataset(
            package_dir=base,
            modality="lwir",
            refined_mask_dir=ref,
            split="train",
            refined_only=only,
        )
        assert ds.samples[0].mask_path == mask
        assert ds[0]["is_refined_mask"] and ds[0]["mask"][0, 0] == 2
