"""Shared document-risk features, NumPy inference and conservative governance."""
from dataclasses import dataclass
import json
from pathlib import Path
import cv2
import numpy as np

from .pipeline import ProcessedImage
from .policy import Policy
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


DOMAIN = "synthetic_text_only_public"
PARITY_TOLERANCE = 1e-5


def _array(value, shape):
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError("Invalid risk model array")
    return array


@dataclass(frozen=True)
class RiskModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: tuple[np.ndarray, ...]
    threshold: float

    @classmethod
    def load(cls, path: Path):
        artifact = json.loads(path.read_text(encoding="utf-8"))
        if (artifact["schema"] != FEATURE_SCHEMA
                or tuple(artifact["feature_names"]) != FEATURE_NAMES
                or artifact["domain"] != DOMAIN):
            raise ValueError("Unsupported risk model schema or domain")
        mean = _array(artifact["mean"], (8,))
        scale = _array(artifact["scale"], (8,))
        threshold = float(artifact["threshold"])
        if np.any(scale <= 0) or not 0 <= threshold <= 1:
            raise ValueError("Invalid risk model normalization or threshold")
        shapes = [(8, 16), (16,), (16, 8), (8,), (8, 1), (1,)]
        if len(artifact["weights"]) != len(shapes):
            raise ValueError("Invalid risk model weights")
        weights = tuple(_array(w, shape) for w, shape in zip(artifact["weights"], shapes))
        model = cls(mean, scale, weights, threshold)
        probes = artifact["parity"]["features"]
        expected = _array(artifact["parity"]["scores"], (len(probes),))
        if not 1 <= len(probes) <= 20 or np.any((expected < 0) | (expected > 1)):
            raise ValueError("Invalid parity probes")
        actual = np.array([model.score(v) for v in probes])
        if not np.allclose(actual, expected, rtol=0, atol=PARITY_TOLERANCE):
            raise ValueError("TensorFlow/NumPy parity check failed")
        return model

    def score(self, values) -> float:
        x = (_array(values, (8,)) - self.mean) / self.scale
        w1, b1, w2, b2, w3, b3 = self.weights
        x = np.maximum(x @ w1 + b1, 0)
        x = np.maximum(x @ w2 + b2, 0)
        z = float((x @ w3 + b3)[0])
        if not np.isfinite(z):
            raise ValueError("Invalid risk prediction")
        return float(1.0 / (1.0 + np.exp(-np.clip(z, -80, 80))))


@dataclass(frozen=True)
class RiskDecision:
    action: str
    reason: str
    score: float | None
    threshold: float | None
    rule_flag: bool | None


def assess_document(image: np.ndarray, result: ProcessedImage, policy: Policy,
                    model: RiskModel) -> RiskDecision:
    """Experimental domain: operator-selected fictional text-only public documents.

    No detected face is necessary, not proof that a document has no portrait.
    Never apply this model to a detected portrait or a custom disclosure policy.
    """
    if policy.profile != "public" or policy.retain or result.detected.get("face", 0):
        return RiskDecision("withhold", "outside_evaluated_domain", None, None, None)
    if result.ocr_diagnostics is not None and result.ocr_diagnostics.unresolved:
        return RiskDecision("withhold", "unresolved_selected_field", None, None, None)
    if result.ocr_diagnostics is not None and result.ocr_diagnostics.layout_fields:
        return RiskDecision("withhold", "outside_evaluated_layout", None, None, None)
    values = features(image, result)
    score = model.score(values)
    rule = rule_risk(values)
    # Treat near-threshold floating-point differences conservatively.
    ann = score >= model.threshold - PARITY_TOLERANCE
    reason = ("ann_and_rule" if ann and rule else "ann_risk" if ann
              else "rule_risk" if rule else "review_provisional_output")
    return RiskDecision("withhold" if ann or rule else "proceed_with_review",
                        reason, score, model.threshold, rule)
