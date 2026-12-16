"""Read authorized still images and exclusively create processed PNG files."""
from pathlib import Path

import cv2
import numpy as np


def read_image(path: Path) -> np.ndarray:
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("Use JPG or PNG")
    image = cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid input image")
    return image


def save_png(image: np.ndarray, path: Path):
    if path.suffix.lower() != ".png":
        raise ValueError("Use a new PNG output path")
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG encoding failed")
    path.parent.mkdir(parents=True,exist_ok=True)
    stream = path.open("xb")
    try:
        with stream:
            stream.write(encoded.tobytes())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
