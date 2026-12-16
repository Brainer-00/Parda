"""Raster masking independent of detection."""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Region:
    category: str
    x: float
    y: float
    width: float
    height: float
    confidence: float
    label_status: str | None = None


def opaque_mask(image: np.ndarray, regions: list[Region], *, margin: float = 0.20) -> np.ndarray:
    """Return a new image with expanded, clipped, opaque regions."""
    if not 0 <= margin <= 1:
        raise ValueError("Invalid masking margin")
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("Expected a nonempty three-channel image")
    result = image.copy()
    height, width = image.shape[:2]
    for region in regions:
        x, y, w, h = region.x, region.y, region.width, region.height
        if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
            raise ValueError("Invalid detection geometry")
        left_pad = 0 if region.label_status == "preserved" else margin * w
        left = max(0, math.floor(x - left_pad))
        top = max(0, math.floor(y - margin * h))
        right = min(width, math.ceil(x + (1 + margin) * w))
        bottom = min(height, math.ceil(y + (1 + margin) * h))
        if left >= right or top >= bottom:
            raise ValueError("Detection lies outside the image")
        result[top:bottom, left:right] = 0
    return result
