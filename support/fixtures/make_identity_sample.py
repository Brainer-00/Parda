"""Generate an additional synthetic fixture without changing the regression images."""
from pathlib import Path
import cv2
import numpy as np

lines = [
    "DEMO UNIVERSITY - FICTIONAL SAMPLE",
    "Name: Demo Student",
    "Student ID: DEMO-0001",
    "Address: House X, Sample Street",
    "CNIC: 00000-0000000-0",
    "Phone: 0300-0000000",
    "Email: demo@example.com",
    "Department: Computer Science",
]
image = np.full((700, 1100, 3), 255, dtype=np.uint8)
for index, line in enumerate(lines):
    cv2.putText(image, line, (45, 65 + 80*index),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (30, 30, 30), 2, cv2.LINE_AA)
output = Path("local/identity-test.png")
output.parent.mkdir(parents=True, exist_ok=True)
if not cv2.imwrite(str(output), image):
    raise SystemExit("Could not write synthetic fixture")
print("Created local/identity-test.png (fictional data)")
