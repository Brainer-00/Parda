"""Local diagnostic of detector categories on selected video frames.

Output images are diagnostic originals with boxes, NOT redacted exports.
Never share or commit these images if the source contains sensitive content.
"""
import argparse
from pathlib import Path
import math
from time import perf_counter

import cv2

from .faces import FaceDetector
from .plates import MODEL, PlateDetector, DetailedPlateDetector
from .rtdetr import RTDETRPlateDetector, MODEL as RTDETR_MODEL


def annotate(image, faces, plates):
    canvas = image.copy()
    for regions, name, color in ((faces, "FACE", (0, 165, 255)),
                                 (plates, "PLATE", (255, 255, 0))):
        for r in regions:
            x, y = round(r.x), round(r.y)
            cv2.rectangle(canvas, (x, y), (round(r.x+r.width), round(r.y+r.height)), color, 2)
            cv2.putText(canvas, f"{name} {r.confidence:.2f}", (x, max(18, y-4)),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1]-1, 36), (0, 0, 0), -1)
    cv2.putText(canvas, "RAW LOCAL DIAGNOSTIC - NOT REDACTED", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--seconds", nargs="+", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("local/video-probe"))
    parser.add_argument("--plate-model", type=Path, default=MODEL)
    parser.add_argument("--face-model", type=Path, default=Path("models/face_detection_yunet_2026may.onnx"))
    parser.add_argument("--rtdetr", action="store_true", help="Compare RT-DETR with YOLOX baseline instead of detailed YOLOX")
    parser.add_argument("--rtdetr-model", type=Path, default=RTDETR_MODEL)
    parser.add_argument("--rtdetr-threshold", type=float, default=.08)
    args = parser.parse_args()
    cap = cv2.VideoCapture(str(args.input))
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open video")
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not math.isfinite(fps) or fps <= 0 or not math.isfinite(count) or count <= 0:
            raise ValueError("Invalid video metadata")
        faces, plates = FaceDetector(args.face_model), PlateDetector(args.plate_model)
        detail = (RTDETRPlateDetector(args.rtdetr_model, args.rtdetr_threshold)
                  if args.rtdetr else DetailedPlateDetector(plates))
        variant = "rtdetr" if args.rtdetr else "detail"
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for second in args.seconds:
            if not math.isfinite(second) or second < 0 or round(second*fps) >= count:
                raise ValueError("Timestamp outside video")
            index = round(second*fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = cap.read()
            if not ok:
                raise ValueError("Cannot decode requested frame")
            f = faces.detect(image)
            start = perf_counter()
            p = plates.detect(image)
            baseline_ms = (perf_counter()-start)*1000
            start = perf_counter()
            d = detail.detect(image)
            variant_ms = (perf_counter()-start)*1000
            print(f"{second:.3f}s frame {index}: faces={len(f)}, plates={len(p)}, {variant} plates={len(d)}")
            print(f"  YOLOX: {baseline_ms:.1f} ms; {variant}: {variant_ms:.1f} ms")
            for name, regions in (("face", f), ("plate", p), (variant, d)):
                for r in regions:
                    print(f"  {name}: box=({r.x:.0f},{r.y:.0f},{r.width:.0f},{r.height:.0f}) score={r.confidence:.3f}")
            for name, regions in (("baseline", p), (variant, d)):
                canvas = annotate(image, f, regions)
                ok, encoded = cv2.imencode(".png", canvas)
                if not ok:
                    raise ValueError("Diagnostic encoding failed")
                with (args.output_dir / f"frame-{index:04d}-{name}.png").open("xb") as stream:
                    stream.write(encoded.tobytes())
        print("Local diagnostic images saved; orange=face, cyan=plate. Not redacted.")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
