"""Browser-independent orchestration; keep original inference and export rules."""
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from parda.faces import FaceDetector
from parda.text import TextDetector
from parda.pipeline import process_image
from parda.policy import SUPPORTED, Policy
from parda.self_assessment import RiskModel, assess_document
from parda.plates import PlateDetector
from parda.rtdetr import RTDETRPlateDetector
from parda.surveillance import process_surveillance
from parda.temporal import TemporalMasks
from parda.video import export_video

CATEGORIES = (("face", "Faces / portraits"), ("name", "Names"),
              ("cnic", "CNIC"), ("student_id", "Student / registration ID"),
              ("phone", "Phone numbers"), ("email", "Email addresses"),
              ("address", "Addresses"))
FACE_MODEL = Path("models/face_detection_yunet_2026may.onnx")


def policy_from_switches(switches):
    if len(switches) != len(CATEGORIES) or any(type(x) is not bool for x in switches):
        raise ValueError("Invalid redaction selection")
    retain = frozenset(key for (key, _), enabled in zip(CATEGORIES, switches) if not enabled)
    assert frozenset(key for key, _ in CATEGORIES) == SUPPORTED
    return Policy("custom" if retain else "public", retain)


def output_path(suffix):
    if suffix not in {".png", ".mp4"}:
        raise ValueError("Unsupported export")
    folder = Path("outputs") / "workspace"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / ("parda-" + uuid4().hex[:16] + suffix)


def image_job(rgb, switches, assess, *, faces=None, text=None, model=None, stage=None):
    """Return only permitted result; do not expose a withheld image."""
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
            or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size
            or rgb.shape[0]*rgb.shape[1] > 24_000_000):
        raise ValueError("Upload a valid RGB image (max 24 megapixels)")
    if stage is not None:
        stage("Preparing image")
    policy = policy_from_switches(switches)
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if assess and model is None:
        model = RiskModel.load(Path("models/document_risk.json"))
    if stage is not None:
        stage("Loading detectors")
    result = process_image(image, faces if faces is not None else FaceDetector(FACE_MODEL),
                           text if text is not None else TextDetector(), policy, stage=stage)
    if assess and stage is not None:
        stage("Assessing disclosure risk")
    decision = assess_document(image, result, policy, model) if assess else None
    permitted = bool(result.masked) and (decision is None or decision.action != "withhold")
    return result, decision, permitted


def save_image(image, path):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG encoding failed")
    with path.open("xb") as stream:
        stream.write(encoded.tobytes())


def video_job(source, destination, detector, stabilize, review, progress=None, stage=None):
    if detector not in {"RT-DETR", "YOLOX"}:
        raise ValueError("Unsupported detector")
    if stage is not None:
        stage("Loading detectors")
    faces = FaceDetector(FACE_MODEL)
    plates = RTDETRPlateDetector() if detector == "RT-DETR" else PlateDetector()
    temporal = TemporalMasks() if stabilize else None
    if stage is not None:
        stage("Redacting video")
    summary = export_video(Path(source), destination,
                           lambda frame: process_surveillance(frame, faces, plates, temporal=temporal),
                           review_copy=review, progress=progress, stage=stage)
    return summary, temporal
