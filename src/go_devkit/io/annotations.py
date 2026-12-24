"""Flexible loaders for GO RGB/LWIR segmentation masks (including refined LWIR overrides) and captions."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from go_devkit.download import extract_zip
from go_devkit.ontology import Ontology

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

_MASK_TOKENS = ("label", "labels", "mask", "masks", "annotation", "annotations", "gt", "seg")
_IMAGE_TOKENS = ("image", "images", "rgb", "lwir", "imgs", "original", "pylon_camera_node")
_IGNORED_DIR_NAMES = {"__macosx", "masks_color", "color_masks", "overlays", "overlay"}


@dataclass(frozen=True)
class SegmentationSample:
    sample_id: str
    image_path: Path
    mask_path: Path
    split: str = "all"
    is_refined_mask: bool = False


@dataclass(frozen=True)
class CaptionSample:
    sample_id: str
    image_path: Path | None
    short_caption: str
    long_caption: str
    split: str = "all"
    metadata: dict[str, Any] | None = None


def _is_ignored_path(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    if path.name.startswith("."):
        return True
    for part in rel.parts[:-1]:
        if part.startswith(".") or part.lower() in _IGNORED_DIR_NAMES:
            return True
    return False


def _ensure_extracted(source: str | Path) -> Path:
    p = Path(source)
    if p.is_file() and p.suffix.lower() == ".zip":
        return extract_zip(p, p.with_suffix(""), overwrite=False)
    if not p.exists():
        raise FileNotFoundError(f"Annotation path not found: {p}")
    return p


def _path_is_mask(rel_parts: list[str], stem: str) -> bool:
    for part in rel_parts:
        low = part.lower()
        if any(tok == low or f"_{tok}" in low or f"{tok}_" in low for tok in _MASK_TOKENS):
            return True
        if low == "id" or low.endswith("_id"):
            return True
    return stem.endswith(("_label", "_mask", "_id", "_gt"))


def _path_is_image(rel_parts: list[str]) -> bool:
    for part in rel_parts:
        low = part.lower()
        if any(tok == low or tok in low for tok in _IMAGE_TOKENS):
            return True
    return False


def _resolve_single_column_mask(base_dir: Path, img_rel: Path) -> Path | None:
    """Resolve `images/<split>/<stem>.<ext>` -> `masks/<split>/<stem>.png` (official GO release layout)."""
    parts = list(img_rel.parts)
    if not parts:
        return None
    for idx, part in enumerate(parts[:-1]):
        if part.lower() in ("images", "image"):
            for mask_dir in ("masks", "labels", "mask", "label"):
                cand_parts = parts[:idx] + [mask_dir] + parts[idx + 1 :]
                cand = (base_dir / Path(*cand_parts)).with_suffix(".png")
                if cand.is_file():
                    return cand
    return None


def _in_image_directory(parts: tuple[str, ...], *, refinement: bool = False) -> bool:
    """Use the closest explicit image or mask directory, including compound GO names."""
    for part in reversed(parts):
        if _path_is_mask([part], ""):
            return False
        # Within an explicit refinement tree a modality is not an image label.
        # Keep looking for a more specific enclosing images/ or masks/ folder.
        if refinement and part in ("lwir", "rgb"):
            continue
        if part in _IMAGE_TOKENS or part.endswith(("_images", "_imgs")):
            return True
    return False


def _load_split_manifests(
    root: Path,
) -> tuple[dict[str, list[tuple[Path, Path]]], Counter[str]]:
    """Return usable pairs and count distinct image references before dropping incomplete rows."""
    manifests: dict[str, list[tuple[Path, Path]]] = {}
    declared: set[tuple[str, Path]] = set()
    discovered: set[Path] = set()
    for p in sorted(root.rglob("*")):
        if not p.is_file() or _is_ignored_path(p, root):
            continue
        if p.suffix.lower() in IMAGE_EXTS:
            parts = tuple(part.lower() for part in p.relative_to(root).parts[:-1])
            if _in_image_directory(parts):
                discovered.add(p)
            continue
        if p.suffix.lower() not in (".lst", ".txt"):
            continue
        sp = next((s for s in ("train", "val", "test") if s in p.stem.lower()), None)
        if sp is None:
            continue
        pairs: list[tuple[Path, Path]] = []
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            rel = Path(parts[0])
            base_dir = p.parent if (p.parent / rel).is_file() else root
            im_p = base_dir / rel
            declared.add((sp, im_p))
            if not im_p.is_file():
                continue
            if len(parts) >= 2:
                mk_p = p.parent / parts[1]
                if not mk_p.is_file():
                    mk_p = root / parts[1]
                if mk_p.is_file():
                    pairs.append((im_p, mk_p))
            else:
                mk_p = _resolve_single_column_mask(base_dir, rel)
                if mk_p is not None:
                    pairs.append((im_p, mk_p))
        if pairs:
            existing = manifests.setdefault(sp, [])
            seen = set(existing)
            for pair in pairs:
                if pair not in seen:
                    existing.append(pair)
                    seen.add(pair)
    # Include unlisted images in partially populated packages, without double counting
    # an image found both on disk and in its manifest.
    counts = Counter(path.stem for _, path in declared)
    discovered.difference_update(path for _, path in declared)
    counts.update(path.stem for path in discovered)
    return manifests, counts


def _apply_refinements(
    samples: list[SegmentationSample],
    root: Path,
    refined_only: bool,
    image_counts: Counter[str],
) -> list[SegmentationSample]:
    """Match by split and stem. A fully unsplit collection needs globally unique stems."""
    lookup: dict[tuple[str, str], Path] = {}
    splits = {"train", "val", "test"}
    # A source can be "." or a scene directory below test/masks. Explicit split
    # labels inside the package take priority over its enclosing directory.
    context = tuple(part.lower() for part in root.resolve().parts)
    default_split = next((part for part in reversed(context) if part in splits), "all")
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS or _is_ignored_path(path, root):
            continue
        parts = tuple(part.lower() for part in path.relative_to(root).parts[:-1])
        if _in_image_directory(context + parts, refinement=True):
            continue
        labels = splits.intersection(parts)
        if len(labels) > 1:
            raise ValueError(f"Ambiguous split for refined mask: {path}")
        key = (next(iter(labels), default_split), path.stem)
        if key in lookup:
            raise ValueError(f"Duplicate refined mask for {key}: {lookup[key]} and {path}")
        lookup[key] = path

    unsplit = all(label == "all" for label, _ in lookup)

    def match_key(sample: SegmentationSample) -> tuple[str, str]:
        return ("all" if unsplit else sample.split, Path(sample.sample_id).name)

    # Count before filtering the requested split, including IDs reused in other groups.
    counts = Counter(match_key(sample) for sample in samples)
    merged = []
    for sample in samples:
        key = match_key(sample)
        mask = lookup.get(key)
        if mask is not None:
            if counts[key] != 1 or (unsplit and image_counts[key[1]] > 1):
                raise ValueError(f"Ambiguous refined mask {mask} for ID {key[1]!r}")
            merged.append(replace(sample, mask_path=mask, is_refined_mask=True))
        elif not refined_only:
            merged.append(sample)
    return merged


def discover_segmentation_samples(
    source: str | Path,
    *,
    split: str | None = None,
    refined_mask_source: str | Path | None = None,
    refined_only: bool = False,
) -> list[SegmentationSample]:
    """Discover (image, mask) pairs inside an extracted or zipped GO segmentation package.

    Supports:
      1. Official GO release layout (`{train,val,test}.txt` + `images/{split}` + `masks/{split}`, ignoring `__MACOSX` and `masks_color`)
      2. Explicit two-column split manifests (`pt_train.lst`, `pt_val.lst`)
      3. Compound folder names (e.g., `pylon_camera_node` + `pylon_camera_node_label_id`)
      4. Optional `refined_mask_source` (e.g., `go_lwir_segmentation_refined`) substituting higher-quality masks
         by `(split, stem)` (or filtering to refined frames only when `refined_only=True`).
         A wholly unsplit refinement directory requires unique stems across the base dataset.
    """
    if refined_only and refined_mask_source is None:
        raise ValueError("refined_only=True requires a refined_mask_source.")
    root = _ensure_extracted(source)
    requested = split.lower() if split is not None else None

    manifests, image_counts = _load_split_manifests(root)
    samples: list[SegmentationSample] = []
    if manifests:
        if requested is not None and requested not in manifests:
            raise ValueError(
                f"Split '{split}' not found in manifests under {root}. "
                f"Available: {sorted(manifests)}"
            )
        for sp_key, pairs in sorted(manifests.items()):
            for im_p, mk_p in pairs:
                samples.append(
                    SegmentationSample(sample_id=im_p.stem, image_path=im_p, mask_path=mk_p, split=sp_key)
                )
    else:
        all_files = [
            p
            for p in sorted(root.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not _is_ignored_path(p, root)
        ]
        images: dict[tuple[str, str, str], Path] = {}
        masks: dict[tuple[str, str, str], Path] = {}

        def _group_prefix(rel_parts: list[str]) -> str:
            kept = [
                part
                for part in rel_parts
                if part not in ("train", "val", "test", "id", "rgb_segmentation", "lwir_segmentation")
                and not any(tok == part or f"_{tok}" in part or f"{tok}_" in part for tok in _MASK_TOKENS)
                and not any(tok == part or tok in part for tok in _IMAGE_TOKENS)
            ]
            return "/".join(kept)

        # Custom folder layouts can normalize suffixes and reuse IDs across groups.
        folder_counts: Counter[str] = Counter()
        for p in all_files:
            rel_parts = [part.lower() for part in p.relative_to(root).parts[:-1]]
            stem = p.stem
            if stem.endswith("_overlay"):
                continue
            detected_split = next((sp for sp in ("train", "val", "test") if sp in rel_parts), "all")

            is_mask = _path_is_mask(rel_parts, stem)
            is_img = (not is_mask) and _path_is_image(rel_parts)

            clean_stem = stem
            for suffix in ("_label", "_mask", "_id", "_gt"):
                clean_stem = clean_stem.removesuffix(suffix)

            grp = _group_prefix(rel_parts)
            key = (detected_split, grp, clean_stem)
            if is_mask:
                masks[key] = p
            else:
                folder_counts[clean_stem] += 1
                if is_img or key not in images:
                    images[key] = p

        image_counts |= folder_counts
        available_splits = {sp for sp, _, _ in masks}
        for (sp, grp, stem), m_path in sorted(masks.items()):
            im_path = images.get((sp, grp, stem)) or images.get(("all", grp, stem))
            if im_path is None:
                continue
            sid = f"{grp}/{stem}" if grp else stem
            samples.append(SegmentationSample(sample_id=sid, image_path=im_path, mask_path=m_path, split=sp))

        if requested not in (None, "all") and available_splits == {"all"}:
            raise ValueError(
                f"Requested split '{split}', but '{root}' has no split directories or manifests "
                "(only unsplit samples). Pass `split=None` to load all samples."
            )

    if refined_mask_source is not None:
        samples = _apply_refinements(
            samples, _ensure_extracted(refined_mask_source), refined_only, image_counts
        )
    if requested is not None:
        samples = [sample for sample in samples if sample.split == requested]
    return samples


def load_mask_array(
    mask_path: str | Path,
    *,
    ontology: Ontology | None = None,
    raw_ids: bool = False,
) -> np.ndarray:
    """Load a segmentation mask as (H, W) int64 class IDs (supporting indexed or RGB palette PNGs)."""
    ont = ontology or Ontology.load()
    im = Image.open(Path(mask_path))
    arr = np.asarray(im)
    if arr.ndim == 2:
        out = arr.astype(np.int64)
        return ont.raw_to_contiguous(out) if raw_ids else out

    rgb = arr[..., :3].astype(np.int32)
    h, w, _ = rgb.shape
    out = np.full((h, w), ont.ignore_index, dtype=np.int64)
    for cls in ont.classes:
        match = (
            (rgb[..., 0] == cls.color[0])
            & (rgb[..., 1] == cls.color[1])
            & (rgb[..., 2] == cls.color[2])
        )
        out[match] = cls.id
    return out


def _strip_caption_prefix(text: str, prefixes: tuple[str, ...]) -> str:
    s = text.strip()
    low = s.lower()
    for pref in prefixes:
        if low.startswith(pref):
            return s[len(pref) :].strip()
    return s


def load_caption_samples(
    source: str | Path,
    *,
    split: str | None = None,
    strip_prefixes: bool = True,
) -> list[CaptionSample]:
    """Load short and long human-refined captions from the official GO caption layout or JSON/JSONL/CSV.

    Official GO layout (`go_rgb_caption.zip`):
      - `rgb_caption/images/{train,val,test}/<id>.jpg`
      - `rgb_caption/short_captions/{train,val,test}/<id>.txt`
      - `rgb_caption/long_captions/{train,val,test}/<id>.txt`
      - `rgb_caption/{train,val,test}.txt`
    """
    root = _ensure_extracted(source)

    # 1. Check for official GO `short_captions/` / `long_captions/` directory layout
    cap_base: Path | None = None
    for cand in (root, root / "rgb_caption"):
        if (cand / "short_captions").is_dir() or (cand / "long_captions").is_dir():
            cap_base = cand
            break

    if cap_base is not None:
        splits_to_load = [split.lower()] if split is not None else ["train", "val", "test"]
        samples: list[CaptionSample] = []
        for sp in splits_to_load:
            short_dir = cap_base / "short_captions" / sp
            long_dir = cap_base / "long_captions" / sp
            img_dir = cap_base / "images" / sp
            manifest_p = cap_base / f"{sp}.txt"

            stems: list[str] = []
            img_by_stem: dict[str, Path] = {}
            if manifest_p.is_file():
                for line in manifest_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    tok = line.strip()
                    if not tok:
                        continue
                    im_p = cap_base / tok
                    stems.append(im_p.stem)
                    if im_p.is_file():
                        img_by_stem[im_p.stem] = im_p
            else:
                stem_set: set[str] = set()
                for d in (short_dir, long_dir):
                    if d.is_dir():
                        for f in sorted(d.glob("*.txt")):
                            if not f.name.startswith("."):
                                stem_set.add(f.stem)
                stems = sorted(stem_set)

            if img_dir.is_dir():
                for im_f in sorted(img_dir.iterdir()):
                    if im_f.is_file() and not im_f.name.startswith(".") and im_f.suffix.lower() in IMAGE_EXTS:
                        img_by_stem.setdefault(im_f.stem, im_f)

            for sid in stems:
                sf = short_dir / f"{sid}.txt"
                lf = long_dir / f"{sid}.txt"
                raw_short = sf.read_text(encoding="utf-8", errors="ignore").strip() if sf.is_file() else ""
                raw_long = lf.read_text(encoding="utf-8", errors="ignore").strip() if lf.is_file() else ""
                if strip_prefixes:
                    raw_short = _strip_caption_prefix(raw_short, ("short caption:",))
                    raw_long = _strip_caption_prefix(raw_long, ("long caption:",))
                samples.append(
                    CaptionSample(
                        sample_id=sid,
                        image_path=img_by_stem.get(sid),
                        short_caption=raw_short,
                        long_caption=raw_long,
                        split=sp,
                    )
                )
        return samples

    # 2. Generic JSON / JSONL / CSV fallback (skipping dataset report metadata files)
    samples = []

    def _add_record(rec: dict[str, Any], default_split: str, base_dir: Path) -> None:
        sp = str(rec.get("split", default_split)).lower()
        if split is not None:
            if sp == "all" and split.lower() != "all":
                return
            if sp != split.lower():
                return
        img_ref = rec.get("image") or rec.get("image_path") or rec.get("filename") or rec.get("file_name")
        img_path = (base_dir / str(img_ref)) if img_ref else None
        if img_path is not None and not img_path.exists():
            cand = root / str(img_ref)
            if cand.exists():
                img_path = cand
        sid = str(
            rec.get("id")
            or rec.get("sample_id")
            or (Path(str(img_ref)).stem if img_ref else len(samples))
        )
        short_c = str(rec.get("short_caption") or rec.get("short") or rec.get("caption_short") or "")
        long_c = str(
            rec.get("long_caption") or rec.get("long") or rec.get("caption_long") or rec.get("caption") or ""
        )
        if strip_prefixes:
            short_c = _strip_caption_prefix(short_c, ("short caption:",))
            long_c = _strip_caption_prefix(long_c, ("long caption:",))
        samples.append(
            CaptionSample(
                sample_id=sid,
                image_path=img_path,
                short_caption=short_c,
                long_caption=long_c,
                split=sp,
                metadata=rec,
            )
        )

    for p in sorted(root.rglob("*")):
        if not p.is_file() or _is_ignored_path(p, root):
            continue
        if p.name in ("bag_split_report.json", "classes.json", "class_id_mapping.json"):
            continue
        default_split = next((sp for sp in ("train", "val", "test") if sp in p.stem.lower()), "all")
        ext = p.suffix.lower()
        if ext == ".json":
            payload = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                for rec in payload:
                    if isinstance(rec, dict):
                        _add_record(rec, default_split, p.parent)
            elif isinstance(payload, dict):
                records = payload.get("annotations") or payload.get("samples") or payload.get("data")
                if isinstance(records, list):
                    for rec in records:
                        if isinstance(rec, dict):
                            _add_record(rec, default_split, p.parent)
                else:
                    for k, v in payload.items():
                        if isinstance(v, dict):
                            _add_record({"id": k, **v}, default_split, p.parent)
        elif ext == ".jsonl":
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    _add_record(json.loads(line), default_split, p.parent)
        elif ext == ".csv":
            with p.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    _add_record(dict(row), default_split, p.parent)

    return samples
