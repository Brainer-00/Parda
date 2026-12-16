"""Experimental RT-DETRv2 plate detector, no plate text recognition."""
from pathlib import Path
import math

import cv2
import numpy as np

from .redaction import Region

MODEL = Path("models/plate_rtdetr.onnx")
THRESHOLD = .08


def prepare(image):
    if image.ndim != 3 or image.shape[2] != 3 or not image.size or image.dtype != np.uint8:
        raise ValueError("Expected a nonempty BGR uint8 image")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (640, 640)).astype(np.float32) / 255
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def decode(logits, boxes, image_shape, threshold=THRESHOLD):
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Invalid RT-DETR threshold")
    if (logits.shape != (1, 300, 1) or boxes.shape != (1, 300, 4)
            or not np.isfinite(logits).all() or not np.isfinite(boxes).all()):
        raise ValueError("Unexpected RT-DETR output")
    scores = 1 / (1 + np.exp(-np.clip(logits[0, :, 0], -80, 80)))
    h, w = image_shape[:2]
    regions = []
    for (cx, cy, bw, bh), score in zip(boxes[0], scores):
        if score < threshold:
            continue
        if bw <= 0 or bh <= 0:
            raise ValueError("Invalid RT-DETR box")
        x0 = float(np.clip((cx-bw/2)*w, 0, w))
        x1 = float(np.clip((cx+bw/2)*w, 0, w))
        y0 = float(np.clip((cy-bh/2)*h, 0, h))
        y1 = float(np.clip((cy+bh/2)*h, 0, h))
        if x1 > x0 and y1 > y0:
            regions.append(Region("license_plate", x0, y0, x1-x0, y1-y0, float(score)))
    return regions


class RTDETRPlateDetector:
    def __init__(self, path=MODEL, threshold=THRESHOLD):
        import onnxruntime as ort
        if not path.is_file() or path.stat().st_size < 10000:
            raise ValueError("Missing or incomplete RT-DETR model")
        if not math.isfinite(threshold) or not 0 < threshold < 1:
            raise ValueError("Invalid RT-DETR threshold")
        self.threshold = threshold
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        if (len(inputs) != 1 or inputs[0].name != "pixel_values"
                or inputs[0].type != "tensor(float)"
                or list(inputs[0].shape) != [1, 3, 640, 640]):
            raise ValueError("Unexpected RT-DETR input")
        if {o.name for o in self.session.get_outputs()} != {"logits", "pred_boxes"}:
            raise ValueError("Unexpected RT-DETR outputs")

    def detect(self, image):
        logits, boxes = self.session.run(["logits", "pred_boxes"],
                                        {"pixel_values": prepare(image)})
        return decode(logits, boxes, image.shape, self.threshold)
