"""YuNet face detection. No face recognition or identity storage."""
from pathlib import Path

import cv2
import numpy as np

from .redaction import Region


class FaceDetector:
    def __init__(self, model_path: Path, threshold: float = 0.6) -> None:
        if not model_path.is_file() or model_path.stat().st_size < 10000:
            raise ValueError("Missing or incomplete YuNet model")
        if not 0 < threshold < 1:
            raise ValueError("Invalid confidence threshold")
        self.model = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320), threshold, 0.3, 5000
        )

    def landmarks(self, image: np.ndarray) -> np.ndarray:
        """Transient YuNet rows: box, five landmarks, confidence."""
        height, width = image.shape[:2]
        self.model.setInputSize((width, height))
        _, detections = self.model.detect(image)
        if detections is None:
            return np.empty((0, 15), dtype=np.float32)
        rows = np.asarray(detections, dtype=np.float32)
        if rows.ndim != 2 or rows.shape[1] != 15 or not np.isfinite(rows).all():
            raise ValueError("Invalid YuNet output")
        return rows

    def detect(self, image: np.ndarray) -> list[Region]:
        return [
            Region("face", *map(float, row[:4]), float(row[-1]))
            for row in self.landmarks(image)
        ]
