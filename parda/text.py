"""Local neural OCR adapter; recognized values remain transient."""
from collections.abc import Callable
import math

import numpy as np

from .pii import classify_line
from .redaction import Region

RETRY_THRESHOLD = 0.95


def regions_from_ocr(result, retry: Callable | None = None) -> list[Region]:
    boxes, texts, scores = result.boxes, result.txts, result.scores
    if boxes is None and texts is None and scores is None:
        return []
    if boxes is None or texts is None or scores is None:
        raise ValueError("Incomplete OCR result")
    if not (len(boxes) == len(texts) == len(scores)):
        raise ValueError("Inconsistent OCR result")
    regions = []
    for box, text, score in zip(boxes, texts, scores):
        points = np.asarray(box, dtype=float)
        if points.shape != (4, 2) or not np.isfinite(points).all():
            raise ValueError("Invalid OCR coordinates")
        left, top = points.min(axis=0)
        right, bottom = points.max(axis=0)
        score = float(score)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid OCR confidence")
        categories = classify_line(text)
        # Retry uncertain unclassified lines at the original image resolution.
        # Keep the original line coordinates; do not expose the recognized text.
        if not categories and score < RETRY_THRESHOLD and retry is not None:
            for candidate, confidence in retry(points):
                matches = classify_line(candidate)
                if matches:
                    categories.update(matches)
                    score = max(score, float(confidence))
        for category in sorted(categories):
            regions.append(Region(category, left, top, right-left, bottom-top, score))
    return regions


def crop_line(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Crop the original text region with a modest margin, clipped to the image."""
    left, top = points.min(axis=0)
    right, bottom = points.max(axis=0)
    h, w = image.shape[:2]
    pad = max(2, math.ceil((bottom - top) * 0.12))
    x0, y0 = max(0, math.floor(left) - pad), max(0, math.floor(top) - pad)
    x1, y1 = min(w, math.ceil(right) + pad), min(h, math.ceil(bottom) + pad)
    if x0 >= x1 or y0 >= y1:
        raise ValueError("Empty OCR retry crop")
    return image[y0:y1, x0:x1].copy()


class TextDetector:
    def __init__(self):
        from rapidocr import RapidOCR
        self.engine = RapidOCR(params={"Global.log_level": "error"})

    def detect(self, image: np.ndarray) -> list[Region]:
        # Set flags on each call: RapidOCR may retain per-call configuration.
        result = self.engine(image, use_det=True, use_cls=True, use_rec=True)

        def retry(points):
            crop = crop_line(image, points)
            # The original box has already been detected. Bypass the direction
            # classifier on this retry in case it incorrectly rotated the line.
            retry_result = self.engine(crop, use_det=False, use_cls=False, use_rec=True)
            texts, scores = retry_result.txts, retry_result.scores
            if texts is None and scores is None:
                return []
            if texts is None or scores is None or len(texts) != len(scores):
                raise ValueError("Incomplete OCR retry result")
            return list(zip(texts, scores))

        return regions_from_ocr(result, retry)
