"""PyTorch-compatible Dataset adapter for GO RGB, LWIR, and Refined LWIR semantic segmentation."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from go_devkit.config import DataPaths
from go_devkit.datasets._tensors import image_tensor, mask_tensor
from go_devkit.download import ensure_annotations
from go_devkit.io.annotations import (
    SegmentationSample,
    discover_segmentation_samples,
    load_mask_array,
)
from go_devkit.ontology import Ontology


class GOSegmentationDataset:
    """Semantic segmentation dataset supporting `go23`, `traversability`, and `rellis3d` label spaces.

    Released GO `masks/*.png` files store discontinuous base IDs (`0, 1, 3, ..., 37`), so
    `raw_mask_ids=True` is the default and maps them into contiguous `[0..22]` IDs matching
    `class_id_mapping.json`.

    With `as_torch=True`, convert after the paired transform. Images are float32 CHW
    and masks are int64 HW. Only uint8 images are scaled to [0, 1].

    For `modality="lwir"`:
      - `use_refined_lwir=True, refined_only=False`: loads all 2,617 LWIR frames, substituting
        the 775 CVAT/CRF refined masks wherever available.
      - `use_refined_lwir=True, refined_only=True`: loads only the 775 refined LWIR frames.

    Set `download=True` to install only the required official packages under
    `root` during construction. Local loading is the default.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        package_dir: str | Path | None = None,
        download: bool = False,
        refined_mask_dir: str | Path | None = None,
        modality: str = "rgb",
        use_refined_lwir: bool = False,
        refined_only: bool = False,
        split: str | None = None,
        label_space: str = "go23",
        raw_mask_ids: bool = True,
        transform: Callable[[Image.Image, np.ndarray], tuple[Any, Any]] | None = None,
        as_torch: bool = False,
        ontology: Ontology | None = None,
    ) -> None:
        self.paths = DataPaths.resolve(root)
        self.ontology = ontology or Ontology.load()
        self.modality = modality.lower()
        self.label_space = label_space.lower()
        self.raw_mask_ids = raw_mask_ids
        self.transform = transform
        self.as_torch = as_torch

        wants_refinement = use_refined_lwir or refined_only or refined_mask_dir is not None
        if self.modality == "rgb":
            if wants_refinement:
                raise ValueError(
                    'use_refined_lwir, refined_only and refined_mask_dir require modality="lwir".'
                )
            pkg_key, task_name = "rgb_segmentation", "rgb-seg"
        elif self.modality == "lwir":
            pkg_key, task_name = "lwir_segmentation", "lwir-seg"
        else:
            raise ValueError(f"Unsupported modality '{modality}'. Expected 'rgb' or 'lwir'.")

        if self.label_space not in ("go23", "traversability", "rellis3d"):
            raise ValueError(
                f"Unknown label_space '{self.label_space}'. Expected 'go23', 'traversability', or 'rellis3d'."
            )
        if not isinstance(download, bool):
            raise TypeError("download must be True or False.")
        if download:
            if package_dir is not None or refined_mask_dir is not None:
                raise ValueError("download=True conflicts with package_dir or refined_mask_dir.")
            keys = [pkg_key]
            if wants_refinement:
                keys.append("lwir_segmentation_refined")
            packages = ensure_annotations(keys, paths=self.paths, split=split)
            package_dir = packages[pkg_key]
            refined_mask_dir = packages.get("lwir_segmentation_refined")

        if package_dir is not None:
            src = Path(package_dir)
            if not src.exists():
                raise FileNotFoundError(f"Explicit package_dir does not exist: {src}")
        else:
            src = self.paths.require_annotation_dir(pkg_key, task_name)

        ref_src: Path | None = None
        if wants_refinement:
            if refined_mask_dir is not None:
                ref_src = Path(refined_mask_dir)
                if not ref_src.exists():
                    raise FileNotFoundError(f"Explicit refined_mask_dir does not exist: {ref_src}")
            else:
                ref_src = self.paths.require_annotation_dir(
                    "lwir_segmentation_refined", "lwir-seg-refined"
                )

        self.source_path = src
        self.refined_source_path = ref_src
        self.samples: list[SegmentationSample] = discover_segmentation_samples(
            src,
            split=split,
            refined_mask_source=ref_src,
            refined_only=refined_only,
        )
        if not self.samples:
            raise FileNotFoundError(
                f"No segmentation (image, mask) pairs discovered in '{src}' (split={split})."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        image = Image.open(sample.image_path)
        if self.modality == "rgb":
            image = image.convert("RGB")
        mask = load_mask_array(
            sample.mask_path, ontology=self.ontology, raw_ids=self.raw_mask_ids
        )

        if self.label_space == "traversability":
            mask = self.ontology.to_traversability(mask)
        elif self.label_space == "rellis3d":
            mask = self.ontology.to_rellis3d(mask)

        if self.transform is not None:
            image, mask = self.transform(image, mask)
        if self.as_torch:
            image = image_tensor(image)
            mask = mask_tensor(mask, image)

        item = {
            "id": sample.sample_id,
            "image": image,
            "mask": mask,
            "split": sample.split,
            "is_refined_mask": sample.is_refined_mask,
        }
        # Preserve the metadata returned by the original transform and PIL paths.
        if self.transform is not None or not self.as_torch:
            item["image_path"] = str(sample.image_path)
            item["mask_path"] = str(sample.mask_path)
        return item
