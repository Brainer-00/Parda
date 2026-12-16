"""Sampled local document preview, outside the trained ANN domain."""
from dataclasses import dataclass
import numpy as np
from .pipeline import process_image
from .policy import Policy
from .value_geometry import UnresolvedFieldError


@dataclass(frozen=True)
class DocumentPreview:
    image: np.ndarray
    status: str


class LiveDocument:
    def __init__(self, faces, text):
        self.faces = faces
        self.text = text
        self.policy = Policy("public", frozenset())

    def process(self, image):
        try:
            result = process_image(image, self.faces, self.text, self.policy)
        except UnresolvedFieldError:
            return DocumentPreview(np.zeros_like(image), "withhold: unresolved field")
        if not any(n for k, n in result.masked.items() if k != "face"):
            diagnostics = result.ocr_diagnostics
            lines = diagnostics.line_count if diagnostics is not None else 0
            return DocumentPreview(np.zeros_like(image),
                                   f"withhold: no sensitive text localized | OCR lines={lines}")
        counts = ", ".join(f"{k}={v}" for k, v in sorted(result.masked.items()))
        return DocumentPreview(result.image,
                               f"local_review_only | masked: {counts} | "
                               f"value-only={result.labels_preserved}, fallback={result.label_fallbacks} | "
                               "ANN not evaluated for live input")
