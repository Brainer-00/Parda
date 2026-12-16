"""Conservative label/value separation using native OCR character geometry."""
import math

import numpy as np

from .pii import FIELD_LABELS


class UnresolvedFieldError(ValueError):
    """A recognized sensitive label has no localized value."""


def label_boundary(text: str) -> int | None:
    """Index immediately after an anchored supported label and colon."""
    for i, char in enumerate(text):
        if char in ":：":
            prefix = text[:i + 1]
            if any(pattern.search(prefix + " X") for pattern in FIELD_LABELS.values()):
                return i + 1
            break
    return None


def value_start(image, points, text, words, score) -> int | None:
    """Find a conservative horizontal split; otherwise request a full-line mask.

    RapidOCR character boxes are estimates, not exact glyph outlines. Require
    matching characters, confidence, left-to-right geometry and a clear pixel
    gap near the colon. Restrict this first implementation to plain documents.
    """
    boundary = label_boundary(text)
    if boundary is None or image is None or words is None or score < .95:
        return None
    if not text.isascii() or not text[boundary:].strip():
        return None
    left, top = points.min(axis=0)
    right, bottom = points.max(axis=0)
    h = bottom - top
    if h < 8 or right - left < h:
        return None
    # Reject rotated, strongly tilted or perspective-distorted lines.
    if (abs(points[0, 1] - points[1, 1]) > .12*h
            or abs(points[2, 1] - points[3, 1]) > .12*h
            or abs(points[0, 0] - points[3, 0]) > .12*h
            or abs(points[1, 0] - points[2, 0]) > .12*h):
        return None
    chars, bounds = [], []
    try:
        for char, confidence, box in words:
            if char.isspace():
                continue
            if len(char) != 1 or not .85 <= float(confidence) <= 1:
                return None
            box = np.asarray(box, dtype=float)
            if box.shape != (4, 2) or not np.isfinite(box).all():
                return None
            x0, y0 = box.min(axis=0)
            x1, y1 = box.max(axis=0)
            if not (left-2 <= x0 < x1 <= right+2 and top-2 <= y0 < y1 <= bottom+2):
                return None
            chars.append(char)
            bounds.append((x0, x1))
    except (TypeError, ValueError, AttributeError, OverflowError):
        return None
    if "".join(chars) != "".join(text.split()):
        return None
    centers = [(a+b)/2 for a,b in bounds]
    if any(a >= b for a,b in zip(centers, centers[1:])):
        return None
    index = len("".join(text[:boundary].split()))
    if not 0 < index < len(bounds):
        return None
    # Look for a real background gap near the estimated boundary. Start the
    # mask at the earliest plausible gap, not the first value's center.
    first_left, first_right = bounds[index]
    start = max(math.ceil(centers[index-1]), math.floor(left))
    stop = min(math.floor(first_left)+2,
               math.floor(centers[index] - .2*(first_right-first_left)))
    ih, iw = image.shape[:2]
    x0, x1 = max(0, math.floor(left)), min(iw, math.ceil(right))
    pad = max(2, math.ceil(.08*h))
    y0, y1 = max(0, math.floor(top)-pad), min(ih, math.ceil(bottom)+pad)
    if not x0 <= start < stop < x1 or y0 >= y1:
        return None
    crop = image[y0:y1, x0:x1].astype(float)
    background = np.median(crop, axis=(0, 1))
    # Allow dark-on-light and light-on-dark only with a dominant plain tone.
    delta = np.max(np.abs(crop-background), axis=2)
    if np.mean(delta <= 20) < .65 or np.max(delta) < 80:
        return None
    blank = np.all(delta <= 20, axis=0)
    for cut in range(start, stop):
        i = cut-x0
        if blank[i:i+2].all() and np.any(delta[:, :i] > 80) and np.any(delta[:, i+2:] > 80):
            return cut
    return None
