"""Continuous local-review samples; never claim that missing detections are safe."""
from dataclasses import dataclass

import numpy as np

from .pipeline import process_image
from .policy import Policy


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
        result = process_image(image, self.faces, self.text, self.policy)
        diagnostics = result.ocr_diagnostics
        lines = diagnostics.line_count if diagnostics is not None else 0
        unresolved = diagnostics.unresolved if diagnostics is not None else 0
        counts = ", ".join(f"{k}={v}" for k, v in sorted(result.masked.items())) or "none"
        text_count = sum(n for k, n in result.masked.items() if k != "face")
        note = " | no sensitive text found" if not text_count else ""
        if unresolved:
            note += f" | unresolved labels={unresolved}"
        return DocumentPreview(result.image,
                               f"local_review_only | masked: {counts} | OCR lines={lines}"
                               f"{note} | value-only={result.labels_preserved}, fallback={result.label_fallbacks}")
