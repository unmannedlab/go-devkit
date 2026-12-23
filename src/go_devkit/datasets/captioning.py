"""PyTorch-compatible Dataset adapter for GO human-refined RGB captions."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from PIL import Image

from go_devkit.config import DataPaths
from go_devkit.io.annotations import CaptionSample, load_caption_samples


class GOCaptionDataset:
    """Dataset wrapper for short and long off-road scene captions."""

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        package_dir: str | Path | None = None,
        split: str | None = None,
        caption_type: str = "both",
        transform: Callable[[Image.Image], Any] | None = None,
    ) -> None:
        self.paths = DataPaths.resolve(root)
        self.caption_type = caption_type.lower()
        if self.caption_type not in ("short", "long", "both"):
            raise ValueError(f"Unsupported caption_type '{caption_type}'. Expected 'short', 'long', or 'both'.")
        self.transform = transform

        if package_dir is not None:
            src = Path(package_dir)
            if not src.exists():
                raise FileNotFoundError(f"Explicit package_dir does not exist: {src}")
        else:
            src = self.paths.find_annotation_dir("rgb_caption")
            if src is None:
                raise FileNotFoundError(
                    f"Caption package not found under {self.paths.root}. "
                    "Run `go-devkit download --task caption` or pass `package_dir=...`."
                )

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
