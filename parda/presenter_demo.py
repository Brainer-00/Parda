"""Local still-image check of the consent-based presenter session."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

from .faces import FaceDetector
from .presenter import MODEL, FaceComparison, PresenterSession


def read_image(path):
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("Use JPG or PNG")
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid image")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--confirm-consent", action="store_true")
    parser.add_argument("--face-model", type=Path, default=Path("models/face_detection_yunet_2026may.onnx"))
    parser.add_argument("--comparison-model", type=Path, default=MODEL)
    args = parser.parse_args()
    session = None
    try:
        if not args.confirm_consent or args.output.exists() or args.output.suffix.lower() != ".png":
            raise ValueError("Consent confirmation and a new PNG are required")
        session = PresenterSession(FaceDetector(args.face_model), FaceComparison(args.comparison_model))
        session.enroll(read_image(args.reference), consent=True)
        result = session.process(read_image(args.input))
        print("Mode: presenter; experimental session comparison; no document ANN")
        print(f"Faces: {result.detected}; retained candidates: {result.retained}; masked: {result.masked}")
        print("Governance:", result.action)
        ok, encoded = cv2.imencode(".png", result.image)
        if not ok:
            raise ValueError("Encoding failed")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            stream.write(encoded.tobytes())
        print("Review locally for false matches and missed faces. No embedding saved.")
        return 0
    except Exception as error:
        print(f"Processing stopped ({type(error).__name__}); no raw-frame fallback.", file=sys.stderr)
        return 1
    finally:
        if session is not None:
            session.clear()


if __name__ == "__main__":
    raise SystemExit(main())
