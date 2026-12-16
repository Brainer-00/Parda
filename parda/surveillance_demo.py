"""Test public face and plate redaction on a local authorized still image."""
import argparse
from pathlib import Path
import sys


from .media import read_image, save_png
from .faces import FaceDetector
from .plates import MODEL, PlateDetector
from .surveillance import process_surveillance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plate-model", type=Path, default=MODEL)
    parser.add_argument("--face-model", type=Path, default=Path("models/face_detection_yunet_2026may.onnx"))
    args = parser.parse_args()
    try:
        if args.input.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError("Use JPG or PNG")
        if args.output.suffix.lower() != ".png" or args.output.exists():
            raise ValueError("Use a new PNG output")
        image = read_image(args.input)
        result = process_surveillance(image, FaceDetector(args.face_model), PlateDetector(args.plate_model))
        print("Mode: surveillance / public; rule-based monitoring only")
        print(f"Faces: {result.face_count}; plate candidates: {result.plate_candidates}")
        print(f"Face latency: {result.face_ms:.1f} ms; plate latency: {result.plate_ms:.1f} ms")
        print("Governance:", result.action)
        if result.image is None:
            print("No output written.")
            return 2
        save_png(result.image, args.output)
        print("Image saved. Review all faces and plates locally; misses are possible.")
        return 0
    except Exception as error:
        print(f"Processing stopped ({type(error).__name__}); no raw-frame fallback.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
