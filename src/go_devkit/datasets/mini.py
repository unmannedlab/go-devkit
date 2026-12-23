"""Paired RGB and thermal scenes for the GO-Mini tutorial."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from go_devkit.datasets.captioning import GOCaptionDataset
from go_devkit.datasets.segmentation import GOSegmentationDataset
from go_devkit.download import download_mini


class GOMini:
    """Load the training-only v2 sample, fetching it on first use under the data root."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.path = download_mini(root)
        manifest = json.loads((self.path / "manifest.json").read_text(encoding="utf-8"))
        self.samples = manifest["samples"]
        self.rgb = GOSegmentationDataset(self.path, split="train")
        self.projected = GOSegmentationDataset(self.path, split="train", modality="lwir")
        self.refined = GOSegmentationDataset(
            self.path, split="train", modality="lwir", refined_only=True
        )
        captions = GOCaptionDataset(self.path, split="train")
        self._captions = {s.sample_id: s for s in captions.samples}
        # Each adapter can order its records differently. Join by the original IDs.
        self._rgb = {s.sample_id: i for i, s in enumerate(self.rgb.samples)}
        self._projected = {s.sample_id: i for i, s in enumerate(self.projected.samples)}
        self._refined = {s.sample_id: i for i, s in enumerate(self.refined.samples)}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.samples[index]
        a, b = row["rgb_id"], row["lwir_id"]
        rgb = self.rgb[self._rgb[a]]
        thermal = self.projected[self._projected[b]]
        refined = self.refined[self._refined[b]]
        caption = self._captions[a]
        return {
            **row,
            "rgb": rgb["image"],
            "rgb_mask": rgb["mask"],
            "lwir": thermal["image"],
            "projected": thermal["mask"],
            "refined": refined["mask"],
            "short_caption": caption.short_caption,
            "long_caption": caption.long_caption,
        }
