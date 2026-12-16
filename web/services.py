"""Browser-independent orchestration; keep original inference and export rules."""
from pathlib import Path
from uuid import uuid4
import subprocess
from time import monotonic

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
from parda.video import export_video, verify_export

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


def validated_image(rgb):
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
            or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size
            or rgb.shape[0]*rgb.shape[1] > 24_000_000):
        raise ValueError("Upload a valid RGB image (max 24 megapixels)")
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def image_job(rgb, switches, assess, *, faces=None, text=None, model=None, stage=None):
    """Return only permitted result; do not expose a withheld image."""
    image = validated_image(rgb)
    if stage is not None:
        stage("Preparing image")
    policy = policy_from_switches(switches)
    if assess and model is None:
        model = RiskModel.load(Path("models/document_risk.json"))
    if stage is not None:
        stage("Loading detectors")
    result = process_image(image, faces if faces is not None else FaceDetector(FACE_MODEL),
                           text if text is not None else TextDetector(required_categories=SUPPORTED-policy.retain),
                           policy, stage=stage)
    if assess and stage is not None:
        stage("Assessing disclosure risk")
    decision = assess_document(image, result, policy, model) if assess else None
    permitted = bool(result.masked) and (decision is None or decision.action != "withhold")
    return result, decision, permitted


def surveillance_image_job(rgb, detector, *, faces=None, plates=None, stage=None):
    """Apply the existing surveillance policy to a still photo; no document ANN."""
    image = validated_image(rgb)
    if detector not in {"RT-DETR", "YOLOX"}:
        raise ValueError("Unsupported detector")
    if stage is not None:
        stage("Loading detectors")
    faces = faces if faces is not None else FaceDetector(FACE_MODEL)
    plates = plates if plates is not None else plate_detector(detector)
    if stage is not None:
        stage("Detecting faces and plates")
    return process_surveillance(image, faces, plates)


def plate_detector(detector):
    return RTDETRPlateDetector() if detector == "RT-DETR" else PlateDetector()


def save_image(image, path):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG encoding failed")
    stream = path.open("xb")
    try:
        with stream:
            stream.write(encoded.tobytes())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def video_job(source, destination, detector, stabilize, review, progress=None, stage=None, *, check_cancel=None):
    if detector not in {"RT-DETR", "YOLOX"}:
        raise ValueError("Unsupported detector")
    if stage is not None:
        stage("Loading detectors")
    check = check_cancel or (lambda: None)
    check()
    faces = FaceDetector(FACE_MODEL)
    check()
    plates = plate_detector(detector)
    check()
    temporal = TemporalMasks() if stabilize else None
    if stage is not None:
        stage("Redacting video")
    summary = export_video(Path(source), destination,
                           lambda frame: process_surveillance(frame, faces, plates, temporal=temporal),
                           review_copy=review, progress=progress, stage=stage, check_cancel=check)
    return summary, temporal


def prepare_video_preview(source, destination, summary, *, check_cancel=None):
    """Encode only the verified redacted export, not the source upload.

    The wheel supplies FFmpeg on Windows even when the executable is not on
    PATH. The original export remains the downloadable, verified artifact.
    """
    import imageio_ffmpeg

    check = check_cancel or (lambda: None)
    check()

    if destination.exists() or source.resolve() == destination.resolve():
        raise ValueError("Require a new preview path")
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error",
               "-i", str(source), "-map", "0:v:0", "-an", "-sn", "-dn",
               "-map_metadata", "-1", "-c:v", "libx264", "-preset", "ultrafast",
               "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               "-n", str(destination)]
    try:
        with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:
            deadline = monotonic() + 180
            try:
                while process.poll() is None:
                    check()
                    if monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(command, 180)
                    try:
                        process.wait(timeout=.1)
                    except subprocess.TimeoutExpired:
                        pass
                if process.returncode:
                    raise subprocess.CalledProcessError(process.returncode, command)
            finally:
                if process.poll() is None:
                    process.kill()
        check()
        verify_export(destination, summary.fps, summary.frames, summary.width, summary.height,
                      check_cancel=check)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return destination
