"""Single consenting presenter, session-only comparison; never identify strangers."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .redaction import Region, opaque_mask

MODEL = Path("models/face_recognition_sface_2021dec.onnx")
MATCH_THRESHOLD = .55  # Conservative provisional cosine cutoff, not calibrated.
MIN_CONFIDENCE = .9
MIN_SIZE = 80


class FaceComparison:
    def __init__(self, path: Path = MODEL):
        if not path.is_file() or path.stat().st_size < 10000:
            raise ValueError("Missing or incomplete SFace model")
        self.model = cv2.FaceRecognizerSF.create(str(path), "")

    def feature(self, image, row):
        aligned = self.model.alignCrop(image, row)
        return self.model.feature(aligned)


def unit_feature(feature):
    v = np.asarray(feature, dtype=np.float32).reshape(-1)
    if v.shape != (128,) or not np.isfinite(v).all():
        raise ValueError("Invalid face embedding")
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm) or norm <= 1e-8:
        raise ValueError("Invalid face embedding norm")
    return v / norm


def eligible(image, row):
    x, y, w, h = row[:4]
    ih, iw = image.shape[:2]
    landmarks = row[4:14].reshape(5, 2)
    return (row[-1] >= MIN_CONFIDENCE and min(w, h) >= MIN_SIZE
            and x >= 0 and y >= 0 and x+w <= iw and y+h <= ih
            and np.all(landmarks[:, 0] >= x) and np.all(landmarks[:, 0] <= x+w)
            and np.all(landmarks[:, 1] >= y) and np.all(landmarks[:, 1] <= y+h))


@dataclass(frozen=True)
class PresenterResult:
    image: np.ndarray
    detected: int
    retained: int
    masked: int
    action: str


class PresenterSession:
    def __init__(self, faces, comparison):
        self.faces = faces
        self.comparison = comparison
        self._reference = None

    @property
    def enrolled(self):
        return self._reference is not None

    def clear(self):
        if self._reference is not None:
            self._reference.fill(0)
        self._reference = None

    def enroll(self, image, *, consent: bool):
        # Failed re-enrollment cannot leave an old authorization active.
        self.clear()
        if consent is not True:
            raise ValueError("Explicit presenter consent required")
        rows = self.faces.landmarks(image)
        if len(rows) != 1 or not eligible(image, rows[0]):
            raise ValueError("Enroll exactly one clear, fully visible face")
        self._reference = unit_feature(self.comparison.feature(image, rows[0]))

    def process(self, image):
        rows = self.faces.landmarks(image)
        if not len(rows):
            return PresenterResult(np.zeros_like(image), 0, 0, 0,
                                   "withhold_no_detections")
        regions = [Region("face", *map(float, row[:4]), float(row[-1])) for row in rows]
        matches = []
        if self.enrolled:
            for i, row in enumerate(rows):
                if not eligible(image, row):
                    continue
                try:
                    vector = unit_feature(self.comparison.feature(image, row))
                    score = float(vector @ self._reference)
                except Exception:
                    # Comparison failure is uncertainty, not permission.
                    continue
                if score >= MATCH_THRESHOLD:
                    matches.append(i)
        retained = matches[0] if len(matches) == 1 else None
        # Validate/mask all unapproved regions; overlapping masks win.
        selected = [r for i, r in enumerate(regions) if i != retained]
        output = opaque_mask(image, selected)
        return PresenterResult(output, len(rows), int(retained is not None),
                               len(selected), "presenter_candidate_retained"
                               if retained is not None else "conceal_all_detected")
