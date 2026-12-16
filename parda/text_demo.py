"""Text-only feasibility test; masks recognized structured identifiers."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter
import sys

import cv2
import numpy as np

from .redaction import opaque_mask
from .text import TextDetector


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.output.suffix.lower() != ".png" or args.output.exists():
            raise ValueError("Use a new PNG output")
        image = cv2.imdecode(np.fromfile(args.input, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Invalid input image")
        detector = TextDetector()
        start = perf_counter()
        regions = detector.detect(image)
        latency = (perf_counter() - start) * 1000
        if not regions:
            print("No supported identifiers detected. Export withheld.")
            return 2
        redacted = opaque_mask(image, regions, margin=0.08)
        ok, encoded = cv2.imencode(".png", redacted)
        if not ok:
            raise ValueError("Encoding failed")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            stream.write(encoded.tobytes())
        for category, count in sorted(Counter(r.category for r in regions).items()):
            print(f"{category}: {count}")
        print(f"OCR latency: {latency:.1f} ms (excludes model initialization)")
        print("Value-only regions:", sum(r.label_status == "preserved" for r in regions))
        print("Full-line label fallbacks (uncertain boundary):", sum(r.label_status == "fallback" for r in regions))
        print("Text-masked image saved. Inspect locally; faces and unsupported text are not protected.")
        return 0
    except Exception as error:
        print(f"Processing stopped ({type(error).__name__}); no raw-frame fallback.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
