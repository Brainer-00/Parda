"""Public surveillance redaction, independent of document OCR and ANN."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .pipeline import Detector
from .redaction import opaque_mask


@dataclass
class SurveillanceResult:
    image: np.ndarray | None
    face_count: int
    plate_candidates: int
    face_ms: float
    plate_ms: float
    action: str


def process_surveillance(image: np.ndarray, faces: Detector, plates: Detector, *, temporal=None):
    start = perf_counter()
    face_regions = faces.detect(image)
    face_ms = (perf_counter()-start)*1000
    start = perf_counter()
    plate_regions = plates.detect(image)
    plate_ms = (perf_counter()-start)*1000
    if any(r.category != "face" for r in face_regions) or any(
            r.category != "license_plate" for r in plate_regions):
        raise ValueError("Unexpected surveillance detection category")
    regions = face_regions + plate_regions
    if temporal is not None:
        regions = temporal.update(image, regions)
    # A zero-detection frame is not evidence that the frame is safe.
    output = opaque_mask(image, regions) if regions else None
    return SurveillanceResult(output, len(face_regions), len(plate_regions),
                              face_ms, plate_ms,
                              "proceed_with_review" if regions else "withhold_no_detections")
