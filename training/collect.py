"""Collect actual pipeline outcomes on fictional text-only documents."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from parda.faces import FaceDetector
from parda.pipeline import process_image
from parda.policy import Policy
from parda.self_assessment import FEATURE_NAMES, FEATURE_SCHEMA, features, mask_map
from parda.text import TextDetector
from parda.value_geometry import UnresolvedFieldError

SEED = 42
VARIANTS = ("clear", "blur", "small", "dim_tilt")
FIELDS = (
    ("Name:", "Demo Student"),
    ("Student ID:", "DEMO-0001"),
    ("Address:", "House X, Sample Street"),
    ("CNIC:", "00000-0000000-0"),
    ("Phone:", "0300-0000000"),
    ("Email:", "demo@example.com"),
)


def split_templates(count: int) -> dict[int, str]:
    if count < 15:
        raise ValueError("Use at least 15 independent templates")
    ids = np.random.default_rng(SEED).permutation(count)
    a, b = int(.6*count), int(.8*count)
    return {int(i): split for split, group in
            (("train", ids[:a]), ("validation", ids[a:b]), ("test", ids[b:]))
            for i in group}


def sample(template: int, variant: str):
    """Render separate glyph annotations before applying the same transforms."""
    rng = np.random.default_rng(SEED + 1009*(template+1))
    h, w = 640, 1050
    tone = int(rng.integers(215, 256))
    image = np.full((h, w, 3), tone, np.uint8)
    font = int(rng.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
                           cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX]))
    scale = float(rng.uniform(.67, 1.12))
    thickness = int(rng.integers(1, 3))
    x = int(rng.integers(35, 100))
    y = int(rng.integers(130, 171))
    step = int(rng.integers(57, 72))
    gap = int(rng.integers(4, 21))
    ink = int(rng.integers(24, 65))
    cv2.putText(image, "FICTIONAL TRAINING SAMPLE", (x, 70),
                font, .8, (ink,)*3, 2, cv2.LINE_AA)
    annotations = []
    order = rng.permutation(len(FIELDS))[:int(rng.integers(3, 7))]
    for index in order:
        label, value = FIELDS[int(index)]
        if label == "Student ID:":
            value = f"DEMO-{template:04d}"
        label_width = cv2.getTextSize(label, font, scale, thickness)[0][0]
        value_x = x + label_width + gap
        for text, pos in [(label, (x, y)), (value, (value_x, y))]:
            cv2.putText(image, text, pos, font, scale, (ink,)*3, thickness, cv2.LINE_AA)
        mask = np.zeros((h, w), np.uint8)
        cv2.putText(mask, value, (value_x, y), font, scale, 255, thickness, cv2.LINE_AA)
        annotations.append(mask)
        y += step
    cv2.putText(image, "Department: Computer Science", (x, 600),
                font, .7, (ink,)*3, 1, cv2.LINE_AA)

    if variant == "blur":
        k = int(rng.choice([5, 9, 13, 17]))
        image = cv2.GaussianBlur(image, (k, k), 0)
        annotations = [cv2.GaussianBlur(m, (k, k), 0) for m in annotations]
    elif variant == "small":
        ratio = float(rng.uniform(.22, .53))
        size = (int(w*ratio), int(h*ratio))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        annotations = [cv2.resize(m, size, interpolation=cv2.INTER_AREA) for m in annotations]
    elif variant == "dim_tilt":
        angle = float(rng.choice([-1, 1]) * rng.uniform(4, 12))
        matrix = cv2.getRotationMatrix2D((w/2, h/2), angle, .86)
        image = cv2.warpAffine(image, matrix, (w, h), borderValue=(tone,)*3)
        annotations = [cv2.warpAffine(m, matrix, (w, h)) for m in annotations]
        image = np.clip(image.astype(float)*rng.uniform(.26, .62)+12, 0, 255).astype(np.uint8)
    elif variant != "clear":
        raise ValueError("Unknown variant")
    # Evaluate all reasonably supported glyph pixels after the same transforms.
    # Weak blurred traces below this annotation cutoff are not measured.
    masks = [m >= 32 for m in annotations]
    if any(not m.any() for m in masks):
        raise ValueError("A transformed sensitive field lost its annotation")
    return image, masks


def coverage(footprint: np.ndarray, annotations: list[np.ndarray]) -> float:
    """Worst required field coverage, not a heuristic confidence label."""
    if not annotations or any(m.shape != footprint.shape or not m.any() for m in annotations):
        raise ValueError("Invalid required-value annotation")
    return min(float(footprint[m].mean()) for m in annotations)


def collect(count: int, output: Path, model: Path):
    if output.exists():
        raise ValueError("Choose a new dataset path")
    splits = split_templates(count)
    face, text = FaceDetector(model), TextDetector()
    policy = Policy("public", frozenset())
    rows = []
    for template, split in splits.items():
        for variant in VARIANTS:
            image, annotations = sample(template, variant)
            row = dict(schema=FEATURE_SCHEMA, template=template, split=split, variant=variant)
            try:
                result = process_image(image, face, text, policy)
                if result.ocr_diagnostics.layout_fields:
                    # The original feature domain did not include associated fields.
                    raise UnresolvedFieldError("Outside evaluated layout")
                footprint = mask_map(image, result)
                # Ensure selected raster geometry agrees with the real output.
                if not np.all(result.image[footprint] == 0):
                    raise RuntimeError("Actual output disagrees with masking footprint")
                worst = coverage(footprint, annotations)
                row.update(status="processed", risk=int(worst < 1.0), min_coverage=worst)
                row.update(zip(FEATURE_NAMES, features(image, result)))
            except UnresolvedFieldError:
                # Already withheld by policy: not a successful provisional image.
                row.update(status="withheld")
            rows.append(row)
        print(f"Template {template+1}/{count} complete ({len(rows)}/{count*len(VARIANTS)} samples)", flush=True)
    columns = ["schema", "template", "split", "variant", "status", "risk", "min_coverage", *FEATURE_NAMES]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    for split in ("train", "validation", "test"):
        counts = Counter("withheld" if r["status"] == "withheld" else
                         "incomplete" if r["risk"] else "covered"
                         for r in rows if r["split"] == split)
        print(split, dict(counts))
    print(f"Saved {len(rows)} non-content rows; no images or recognized values.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates", type=int, default=24)
    parser.add_argument("--output", type=Path, default=Path("local/risk_dataset.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/face_detection_yunet_2026may.onnx"))
    args = parser.parse_args()
    collect(args.templates, args.output, args.model)


if __name__ == "__main__":
    main()
