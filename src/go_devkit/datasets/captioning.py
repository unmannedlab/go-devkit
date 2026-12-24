"""PyTorch-compatible Dataset adapter for GO human-refined RGB captions."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

from go_devkit.config import DataPaths
from go_devkit.datasets._tensors import image_tensor
from go_devkit.download import ensure_annotations
from go_devkit.io.annotations import CaptionSample, load_caption_samples


class GOCaptionDataset:
    """Return short and long captions with PIL images by default.

    Set `as_torch=True` to require images and convert them to float32 CHW after
    the optional transform. Only uint8 images are scaled to [0, 1].

    Set `download=True` to install only the required official packages under
    `root` during construction. Local loading is the default.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        package_dir: str | Path | None = None,
        download: bool = False,
        split: str | None = None,
        caption_type: str = "both",
        transform: Callable[[Image.Image], Any] | None = None,
        as_torch: bool = False,
    ) -> None:
        self.paths = DataPaths.resolve(root)
        self.caption_type = caption_type.lower()
        if self.caption_type not in ("short", "long", "both"):
            raise ValueError(f"Unsupported caption_type '{caption_type}'. Expected 'short', 'long', or 'both'.")
        self.transform = transform
        self.as_torch = as_torch

        if not isinstance(download, bool):
            raise TypeError("download must be True or False.")
        if download:
            if package_dir is not None:
                raise ValueError("download=True conflicts with package_dir.")
            packages = ensure_annotations(["rgb_caption"], paths=self.paths, split=split)
            package_dir = packages["rgb_caption"]

        if package_dir is not None:
            src = Path(package_dir)
            if not src.exists():
                raise FileNotFoundError(f"Explicit package_dir does not exist: {src}")
        else:
            src = self.paths.require_annotation_dir("rgb_caption", "caption")

        self.source_path = src
        self.samples: list[CaptionSample] = load_caption_samples(src, split=split)
        if not self.samples:
            raise FileNotFoundError(
                f"No caption records discovered in '{src}' (split={split})."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.samples[idx]
        image = None
        if s.image_path is not None and s.image_path.is_file():
            image = Image.open(s.image_path).convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
            if self.as_torch:
                image = image_tensor(image)
        elif self.as_torch:
            raise FileNotFoundError(
                f"Missing image for caption {s.sample_id!r} (split={s.split}, path={s.image_path})."
            )

        item: dict[str, Any] = {
            "id": s.sample_id,
            "image": image,
            "image_path": str(s.image_path) if s.image_path else None,
            "split": s.split,
        }
        if self.caption_type == "short":
            item["caption"] = s.short_caption
        elif self.caption_type == "long":
            item["caption"] = s.long_caption
        else:
            item["short_caption"] = s.short_caption
            item["long_caption"] = s.long_caption
        return item
