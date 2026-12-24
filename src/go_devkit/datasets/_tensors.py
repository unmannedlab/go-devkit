"""Optional tensor conversion after user transforms. Keep torch out of core imports."""

from __future__ import annotations

from typing import Any

import numpy as np


def image_tensor(image: Any):
    """Return float32 CHW. PIL/NumPy use HW or HWC, torch uses HW or CHW."""
    import torch

    if isinstance(image, torch.Tensor):
        tensor = image
    else:
        # Copy to handle read-only PIL views and flipped arrays with negative strides.
        array = np.array(image, copy=True, order="C")
        if array.ndim not in (2, 3):
            raise ValueError(f"Expected an HW or HWC image, got {array.shape}")
        tensor = torch.from_numpy(array)
        if tensor.ndim == 3:
            tensor = tensor.permute(2, 0, 1)
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 3 or tensor.shape[0] not in (1, 3):
        raise ValueError(f"Expected a grayscale or RGB image, got shape {tuple(tensor.shape)}")
    if tensor.dtype == torch.uint8:
        return tensor.float().div_(255)
    if not tensor.is_floating_point():
        raise TypeError(f"Expected a uint8 or floating point image, got {tensor.dtype}")
    return tensor.float()


def mask_tensor(mask: Any, image: Any):
    """Return an int64 HW target without changing class IDs."""
    import torch

    if isinstance(mask, torch.Tensor):
        tensor = mask
    else:
        tensor = torch.from_numpy(np.array(mask, copy=True, order="C"))
    if tensor.shape == (1, *image.shape[-2:]):
        tensor = tensor.squeeze(0)
    elif tensor.shape == (*image.shape[-2:], 1):
        tensor = tensor.squeeze(-1)
    if tensor.shape != image.shape[-2:]:
        raise ValueError(
            f"Expected mask shape {tuple(image.shape[-2:])}, got {tuple(tensor.shape)}"
        )
    if tensor.is_floating_point() and not torch.equal(tensor, tensor.long().to(tensor.dtype)):
        raise ValueError("Expected integer mask IDs. Use nearest-neighbor resizing for masks.")
    return tensor.long()
