"""PyTorch-compatible Dataset adapter for GO RGB, LWIR, and Refined LWIR semantic segmentation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from go_devkit.config import DataPaths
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

    For `modality="lwir"`:
      - `use_refined_lwir=True, refined_only=False`: loads all 2,617 LWIR frames, substituting
        the 775 CVAT/CRF refined masks wherever available.
      - `use_refined_lwir=True, refined_only=True`: loads only the 775 refined LWIR frames.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        package_dir: str | Path | None = None,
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

        if self.modality == "rgb":
            pkg_key, task_name = "rgb_segmentation", "rgb-seg"
        elif self.modality == "lwir":
            pkg_key, task_name = "lwir_segmentation", "lwir-seg"
        else:
            raise ValueError(f"Unsupported modality '{modality}'. Expected 'rgb' or 'lwir'.")

        if package_dir is not None:
            src = Path(package_dir)
            if not src.exists():
                raise FileNotFoundError(f"Explicit package_dir does not exist: {src}")
        else:
            src = self.paths.find_annotation_dir(pkg_key)
            if src is None:
                raise FileNotFoundError(
                    f"Annotation package '{pkg_key}' not found under {self.paths.root}. "
                    f"Run `go-devkit download --task {task_name}` or pass `package_dir=...`."
                )

        ref_src: Path | None = None
        if self.modality == "lwir" and (use_refined_lwir or refined_only or refined_mask_dir is not None):
            if refined_mask_dir is not None:
                ref_src = Path(refined_mask_dir)
                if not ref_src.exists():
                    raise FileNotFoundError(f"Explicit refined_mask_dir does not exist: {ref_src}")
            else:
                ref_src = self.paths.find_annotation_dir("lwir_segmentation_refined")
                if ref_src is None:
                    raise FileNotFoundError(
                        f"Refined LWIR masks not found under {self.paths.root}. "
                        "Run `go-devkit download --task lwir-seg-refined` or pass `refined_mask_dir=...`."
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
        elif self.label_space != "go23":
            raise ValueError(
                f"Unknown label_space '{self.label_space}'. Expected 'go23', 'traversability', or 'rellis3d'."
            )

        if self.transform is not None:
            image, mask = self.transform(image, mask)
        elif self.as_torch:
            import torch

            img_np = np.asarray(image)
            if img_np.ndim == 2:
                img_t = torch.from_numpy(img_np[None, :, :].copy()).float() / 255.0
            else:
                img_t = torch.from_numpy(img_np.transpose(2, 0, 1).copy()).float() / 255.0
            mask_t = torch.from_numpy(np.asarray(mask, dtype=np.int64).copy())
            return {
                "id": sample.sample_id,
                "image": img_t,
                "mask": mask_t,
                "split": sample.split,
                "is_refined_mask": sample.is_refined_mask,
            }

        return {
            "id": sample.sample_id,
            "image": image,
            "mask": mask,
            "split": sample.split,
            "is_refined_mask": sample.is_refined_mask,
            "image_path": str(sample.image_path),
            "mask_path": str(sample.mask_path),
        }
