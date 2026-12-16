"""Combine independent detection and disclosure with no raw fallback."""
from collections import Counter
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol, Callable

import numpy as np

from .policy import Policy
from .redaction import Region, opaque_mask
from .text import OCRDiagnostics


class Detector(Protocol):
    def detect(self, image: np.ndarray) -> list[Region]: ...


@dataclass
class ProcessedImage:
    image: np.ndarray
    detected: dict[str, int]
    masked: dict[str, int]
    face_ms: float
    ocr_ms: float
    labels_preserved: int = 0
    label_fallbacks: int = 0
    selected_regions: tuple[Region, ...] = ()
    ocr_diagnostics: OCRDiagnostics | None = None


def process_image(image: np.ndarray, face_detector: Detector,
                  text_detector: Detector, policy: Policy, *,
                  stage: Callable[[str], None] | None = None) -> ProcessedImage:
    if stage is not None:
        stage("Detecting faces")
    start = perf_counter()
    faces = face_detector.detect(image)
    face_ms = (perf_counter() - start) * 1000
    if stage is not None:
        stage("Reading document text")
    start = perf_counter()
    text = text_detector.detect(image)
    ocr_ms = (perf_counter() - start) * 1000
    if stage is not None:
        stage("Applying redaction masks")
    findings = faces + text
    selected = policy.selected(findings)
    # Mask only selected regions. An overlapping selected mask always wins.
    output = opaque_mask(image, [r for r in selected if r.category == "face"])
    output = opaque_mask(output, [r for r in selected if r.category != "face"], margin=0.08)
    return ProcessedImage(output, dict(Counter(r.category for r in findings)),
                          dict(Counter(r.category for r in selected)), face_ms, ocr_ms,
                          sum(r.label_status == "preserved" for r in selected),
                          sum(r.label_status == "fallback" for r in selected),
                          tuple(selected), getattr(text_detector, "last_diagnostics", None))
