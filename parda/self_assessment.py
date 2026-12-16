"""Shared document-risk feature schema; no learned model until training."""
import cv2
import numpy as np

from .pipeline import ProcessedImage
from .redaction import opaque_mask

FEATURE_SCHEMA = "document-text-v1"
FEATURE_NAMES = (
    "log_sharpness", "brightness", "ocr_min_confidence",
    "ocr_min_relative_height", "ocr_line_count", "selected_text_count",
    "ocr_retry_count", "mask_fraction",
)


def mask_map(image: np.ndarray, result: ProcessedImage) -> np.ndarray:
    """Exact selected raster footprint, independent of naturally black pixels."""
    canvas = np.full_like(image, 255)
    regions = result.selected_regions
    canvas = opaque_mask(canvas, [r for r in regions if r.category == "face"])
    canvas = opaque_mask(canvas, [r for r in regions if r.category != "face"], margin=.08)
    return np.all(canvas == 0, axis=2)


def features(image: np.ndarray, result: ProcessedImage) -> np.ndarray:
    """Eight numeric runtime features; no annotation or recognized text."""
    diagnostics = result.ocr_diagnostics
    if diagnostics is None:
        raise ValueError("OCR diagnostics unavailable")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    values = np.array([
        np.log1p(cv2.Laplacian(gray, cv2.CV_64F).var()),
        gray.mean()/255,
        diagnostics.min_confidence,
        diagnostics.min_relative_height,
        diagnostics.line_count,
        sum(r.category != "face" for r in result.selected_regions),
        diagnostics.retries,
        mask_map(image, result).mean(),
    ], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Invalid document features")
    return values


def rule_risk(values: np.ndarray) -> bool:
    """Existing confidence-retry rule extended to abstain on empty findings."""
    _, _, confidence, _, lines, selected, retries, _ = values
    return bool(confidence < .95 or lines == 0 or selected == 0 or retries > 0)
