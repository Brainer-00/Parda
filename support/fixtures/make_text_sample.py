"""Generate a fictional text-only fixture, with no real identity data."""
from pathlib import Path
import cv2
import numpy as np

output = Path("local/text-test.png")
output.parent.mkdir(parents=True, exist_ok=True)
image = np.full((540, 1100, 3), 255, dtype=np.uint8)
lines = [
    "DEMO UNIVERSITY - FICTIONAL SAMPLE",
    "Department: Computer Science",
    "CNIC: 00000-0000000-0",
    "Phone: 0300-0000000",
    "Email: demo@example.com",
    "Purpose: Registration tutorial",
]
for index, line in enumerate(lines):
    cv2.putText(image, line, (45, 65 + 82*index),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (30, 30, 30), 2, cv2.LINE_AA)
if not cv2.imwrite(str(output), image):
    raise SystemExit("Could not write synthetic fixture")
print("Created local/text-test.png (fictional identifiers)")
