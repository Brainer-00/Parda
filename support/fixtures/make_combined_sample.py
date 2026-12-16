"""Combine the existing local face and fictional text fixtures."""
from pathlib import Path
import cv2
import numpy as np

face = cv2.imread("local/test.jpg")
text = cv2.imread("local/text-test.png")
if face is None or text is None:
    raise SystemExit("Create local/test.jpg and local/text-test.png first.")
height = text.shape[0]
scale = height / face.shape[0]
face = cv2.resize(face, (max(1, round(face.shape[1] * scale)), height))
gap = np.full((height, 20, 3), 255, dtype=np.uint8)
combined = np.concatenate((face, gap, text), axis=1)
if not cv2.imwrite(str(Path("local/combined-test.png")), combined):
    raise SystemExit("Could not write combined sample.")
print("Created local/combined-test.png from local fixtures.")
