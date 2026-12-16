"""Local neural OCR adapter; recognized values remain transient."""
from collections.abc import Callable
from dataclasses import dataclass
import math

import numpy as np

from .pii import classify_line
from .redaction import Region
from .value_geometry import UnresolvedFieldError, label_boundary, value_start

RETRY_THRESHOLD = 0.95


@dataclass
class OCRDiagnostics:
    line_count: int = 0
    min_confidence: float = 0.0
    min_relative_height: float = 0.0
    retries: int = 0
    unresolved: int = 0


def regions_from_ocr(result, retry: Callable | None = None, image: np.ndarray | None = None,
                     diagnostics: OCRDiagnostics | None = None, *,
                     allow_unresolved: bool = False) -> list[Region]:
    boxes, texts, scores = result.boxes, result.txts, result.scores
    if boxes is None and texts is None and scores is None:
        return []
    if boxes is None or texts is None or scores is None:
        raise ValueError("Incomplete OCR result")
    if not (len(boxes) == len(texts) == len(scores)):
        raise ValueError("Inconsistent OCR result")
    regions = []
    words = getattr(result, "word_results", None)
    if words is None or len(words) != len(texts):
        words = [None] * len(texts)
    for box, text, score, chars in zip(boxes, texts, scores, words):
        points = np.asarray(box, dtype=float)
        if points.shape != (4, 2) or not np.isfinite(points).all():
            raise ValueError("Invalid OCR coordinates")
        left, top = points.min(axis=0)
        right, bottom = points.max(axis=0)
        score = float(score)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid OCR confidence")
        if diagnostics is not None:
            relative_height = (bottom-top)/image.shape[0] if image is not None else 0.0
            if diagnostics.line_count == 0:
                diagnostics.min_confidence = score
                diagnostics.min_relative_height = relative_height
            else:
                diagnostics.min_confidence = min(diagnostics.min_confidence, score)
                diagnostics.min_relative_height = min(diagnostics.min_relative_height, relative_height)
            diagnostics.line_count += 1
        categories = classify_line(text)
        boundary = label_boundary(text)
        recovered = False
        # Retry uncertain unclassified lines at the original image resolution.
        # Keep the original line coordinates; do not expose the recognized text.
        if not categories and score < RETRY_THRESHOLD and retry is not None:
            if diagnostics is not None:
                diagnostics.retries += 1
            for candidate, confidence in retry(points):
                matches = classify_line(candidate)
                if matches:
                    categories.update(matches)
                    recovered = True
                    if label_boundary(candidate) is not None:
                        boundary = label_boundary(candidate)
                    score = max(score, float(confidence))
        if not categories and boundary is not None:
            if not allow_unresolved:
                raise UnresolvedFieldError("Sensitive label without a localized value")
            if diagnostics is not None:
                diagnostics.unresolved += 1
            continue
        # Retry coordinates describe the original line, not its characters.
        # Mixed categories also retain conservative full-line precedence.
        cut = None
        if boundary is not None and not recovered and len(categories) == 1:
            cut = value_start(image, points, text, chars, score)
        status = ("preserved" if cut is not None else "fallback") if boundary is not None else None
        for category in sorted(categories):
            x = left if cut is None else cut
            regions.append(Region(category, x, top, right-x, bottom-top, score, status))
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
    def __init__(self, *, allow_unresolved=False):
        self.allow_unresolved = allow_unresolved
        from rapidocr import RapidOCR
        self.engine = RapidOCR(params={"Global.log_level": "error"})
        self.last_diagnostics = None

    def detect(self, image: np.ndarray) -> list[Region]:
        self.last_diagnostics = None
        # Set flags on each call: RapidOCR may retain per-call configuration.
        result = self.engine(image, use_det=True, use_cls=True, use_rec=True,
                             return_word_box=True, return_single_char_box=True)

        def retry(points):
            crop = crop_line(image, points)
            # The original box has already been detected. Bypass the direction
            # classifier on this retry in case it incorrectly rotated the line.
            retry_result = self.engine(crop, use_det=False, use_cls=False, use_rec=True,
                                       return_word_box=False, return_single_char_box=False)
            texts, scores = retry_result.txts, retry_result.scores
            if texts is None and scores is None:
                return []
            if texts is None or scores is None or len(texts) != len(scores):
                raise ValueError("Incomplete OCR retry result")
            return list(zip(texts, scores))

        diagnostics = OCRDiagnostics()
        regions = regions_from_ocr(result, retry, image, diagnostics,
                                   allow_unresolved=self.allow_unresolved)
        self.last_diagnostics = diagnostics
        return regions
