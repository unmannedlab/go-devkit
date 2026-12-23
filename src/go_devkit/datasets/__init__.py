"""PyTorch-compatible dataset adapters for The Great Outdoors Dataset."""

from go_devkit.datasets.captioning import GOCaptionDataset
from go_devkit.datasets.mini import GOMini
from go_devkit.datasets.segmentation import GOSegmentationDataset

__all__ = ["GOMini", "GOCaptionDataset", "GOSegmentationDataset"]
