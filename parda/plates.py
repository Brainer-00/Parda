"""Local YOLOX-tiny plate boxes; never recognize plate text."""
from pathlib import Path

import cv2
import numpy as np

from .redaction import Region

SIZE = 640
MODEL = Path("models/plate_yolox_tiny_640.onnx")


def prepare(image: np.ndarray):
    if image.ndim != 3 or image.shape[2] != 3 or not image.size or image.dtype != np.uint8:
        raise ValueError("Expected a nonempty BGR uint8 image")
    h, w = image.shape[:2]
    scale = min(SIZE/w, SIZE/h)
    nw, nh = max(1, round(w*scale)), max(1, round(h*scale))
    x, y = round((SIZE-nw)/2), round((SIZE-nh)/2)
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    canvas[y:y+nh, x:x+nw] = cv2.resize(image, (nw, nh))[:, :, ::-1]
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)
    return tensor, (nw/w, nh/h), (x, y)


def decode(output, image_shape, scale, pad, threshold=.25):
    """Export already decodes centers and widths, so no grid/exp transform."""
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Invalid plate threshold")
    rows = np.asarray(output)
    if rows.shape != (1, 8400, 6) or not np.isfinite(rows).all():
        raise ValueError("Unexpected plate model output")
    rows = rows[0]
    if np.any((rows[:, 4:] < 0) | (rows[:, 4:] > 1)):
        raise ValueError("Invalid plate confidence")
    h, w = image_shape[:2]
    sx, sy = scale
    px, py = pad
    scores = (rows[:, 4] * rows[:, 5]).astype(np.float64)
    regions = []
    # Filter first: most of the 8,400 candidates are below threshold.
    for index in np.flatnonzero(scores >= threshold):
        cx, cy, bw, bh = rows[index, :4]
        if bw <= 0 or bh <= 0:
            raise ValueError("Invalid plate geometry")
        x0 = float(np.clip((cx-bw/2-px)/sx, 0, w))
        x1 = float(np.clip((cx+bw/2-px)/sx, 0, w))
        y0 = float(np.clip((cy-bh/2-py)/sy, 0, h))
        y1 = float(np.clip((cy+bh/2-py)/sy, 0, h))
        if x1 > x0 and y1 > y0:
            regions.append(Region("license_plate", x0, y0, x1-x0, y1-y0, float(scores[index])))
    # Preserve overlapping candidates rather than discard partial coverage.
    return regions


def validate_input(item):
    """Accept fixed or dynamic NCHW axes compatible with our 640px tensor."""
    shape = item.shape
    expected = (1, 3, SIZE, SIZE)
    if item.type != "tensor(float)" or len(shape) != 4:
        raise ValueError("Unexpected plate model input rank or type")
    for actual, required in zip(shape, expected):
        if actual is None or (isinstance(actual, str) and actual):
            continue
        if actual != required:
            raise ValueError("Plate model input incompatible with 1x3x640x640")


class PlateDetector:
    def __init__(self, path: Path = MODEL, threshold: float = .25):
        import onnxruntime as ort
        if not path.is_file() or path.stat().st_size < 10000:
            raise ValueError("Missing or incomplete plate model")
        if not 0 < threshold < 1:
            raise ValueError("Invalid plate threshold")
        self.threshold = threshold
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise ValueError("Unexpected plate model input count")
        validate_input(inputs[0])
        if len(self.session.get_outputs()) != 1:
            raise ValueError("Unexpected plate model outputs")
        self.input_name = inputs[0].name

    def detect(self, image: np.ndarray) -> list[Region]:
        tensor, scale, pad = prepare(image)
        output, = self.session.run(None, {self.input_name: tensor})
        return decode(output, image.shape, scale, pad, self.threshold)


class DetailedPlateDetector:
    """Keep full-image predictions and scan four overlapping crops for small plates."""
    def __init__(self, detector):
        self.detector = detector

    def detect(self, image: np.ndarray) -> list[Region]:
        regions = list(self.detector.detect(image))
        h, w = image.shape[:2]
        if max(h, w) <= SIZE:
            return regions
        # Four 60%-size crops overlap by 20% of each source dimension.
        # Always keep the full-frame pass, including detections across crop edges.
        th, tw = (3*h+4)//5, (3*w+4)//5
        for y in (0, h-th):
            for x in (0, w-tw):
                crop = image[y:y+th, x:x+tw]
                for r in self.detector.detect(crop):
                    if r.category != "license_plate":
                        raise ValueError("Unexpected detailed plate category")
                    regions.append(Region(r.category, r.x+x, r.y+y,
                                          r.width, r.height, r.confidence))
        return regions
