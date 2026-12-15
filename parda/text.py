"""Local neural OCR adapter; sensitive text is transient."""
import numpy as np

from .pii import classify_line
from .redaction import Region


def regions_from_ocr(result) -> list[Region]:
    boxes, texts, scores = result.boxes, result.txts, result.scores
    if boxes is None and texts is None and scores is None:
        return []
    if boxes is None or texts is None or scores is None:
        raise ValueError("Incomplete OCR result")
    if not (len(boxes) == len(texts) == len(scores)):
        raise ValueError("Inconsistent OCR result")
    regions = []
    for box, text, score in zip(boxes, texts, scores):
        categories = classify_line(text)
        if not categories:
            continue
        points = np.asarray(box, dtype=float)
        if points.shape != (4, 2) or not np.isfinite(points).all():
            raise ValueError("Invalid OCR coordinates")
        left, top = points.min(axis=0)
        right, bottom = points.max(axis=0)
        for category in sorted(categories):
            regions.append(Region(category, left, top, right-left, bottom-top, float(score)))
    return regions


class TextDetector:
    def __init__(self):
        from rapidocr import RapidOCR
        self.engine = RapidOCR(params={"Global.log_level": "error"})

    def detect(self, image: np.ndarray) -> list[Region]:
        return regions_from_ocr(self.engine(image))
