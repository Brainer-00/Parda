"""Bounded, constant-frame-rate video export; no audio or raw fallback."""
from collections.abc import Callable
from dataclasses import dataclass
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from .surveillance import SurveillanceResult

MAX_SECONDS = 60
MAX_FRAMES = 1800
MAX_PIXELS = 1920 * 1080


@dataclass(frozen=True)
class VideoSummary:
    frames: int
    withheld_frames: int
    face_detections: int
    plate_candidates: int
    fps: float
    width: int
    height: int
    elapsed_seconds: float
    empty_review_frames: int = 0


def frame_spec(capture):
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not all(math.isfinite(v) and v > 0 for v in (fps, count, width, height)):
        raise ValueError("Invalid video metadata")
    if any(not v.is_integer() for v in (count, width, height)):
        raise ValueError("Invalid video dimensions or frame count")
    n, w, h = int(count), int(width), int(height)
    if (fps > 60 or n > MAX_FRAMES or n/fps > MAX_SECONDS
            or w*h > MAX_PIXELS or w % 2 or h % 2):
        raise ValueError("Unsupported video size, duration or FPS")
    return fps, n, w, h


def verify_export(path, fps, count, width, height, *, check_cancel=None):
    """Decode the entire provisional export before publishing it."""
    check = check_cancel or (lambda: None)
    check()
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Encoded video cannot be opened")
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(actual_fps) or abs(actual_fps-fps) > .02:
            raise ValueError("Encoded frame rate differs from source")
        for _ in range(count):
            check()
            ok, frame = cap.read()
            if not ok or frame.shape != (height, width, 3):
                raise ValueError("Encoded video is incomplete or resized")
        check()
        if cap.read()[0]:
            raise ValueError("Unexpected extra encoded frames")
    finally:
        cap.release()


def export_video(source: Path, output: Path,
                 process: Callable[[np.ndarray], SurveillanceResult], *,
                 review_copy: bool = False,
                 progress: Callable[[int, int], None] | None = None,
                 stage: Callable[[str], None] | None = None,
                 check_cancel: Callable[[], None] | None = None) -> VideoSummary:
    """Process every decoded frame, preserving nominal CFR duration.

    By default, successful empty detections become black frames. Explicit
    local-review mode preserves those frames and marks the entire clip as
    unverified. Any processing exception or unexpected action aborts export.
    """
    check = check_cancel or (lambda: None)
    check()
    if source.suffix.lower() != ".mp4" or output.suffix.lower() != ".mp4":
        raise ValueError("Use MP4 input and output")
    if not source.is_file() or output.exists() or source.resolve() == output.resolve():
        raise ValueError("Require existing source and new output")
    start = perf_counter()
    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open source video")
        fps, count, width, height = frame_spec(cap)
        output.parent.mkdir(parents=True, exist_ok=True)
        withheld = faces = plates = empty_review = 0
        with TemporaryDirectory(prefix=".parda-video-", dir=output.parent) as directory:
            temp = Path(directory) / "processed.mp4"
            writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (width, height))
            try:
                if not writer.isOpened():
                    raise ValueError("MP4 encoder unavailable")
                for index in range(count):
                    check()
                    ok, frame = cap.read()
                    if not ok or frame.shape != (height, width, 3) or frame.dtype != np.uint8:
                        raise ValueError("Source video ended early or changed format")
                    result = process(frame)
                    check()
                    faces += result.face_count
                    plates += result.plate_candidates
                    if result.image is None:
                        if (result.action != "withhold_no_detections"
                                or result.face_count != 0 or result.plate_candidates != 0):
                            raise ValueError("Unexpected withheld frame result")
                        if review_copy:
                            safe_frame = frame.copy()
                            empty_review += 1
                        else:
                            safe_frame = np.zeros_like(frame)
                            withheld += 1
                    else:
                        if result.action != "proceed_with_review":
                            raise ValueError("Unexpected frame governance action")
                        safe_frame = result.image
                        if (safe_frame.shape != frame.shape or safe_frame.dtype != np.uint8
                                or np.shares_memory(safe_frame, frame)):
                            raise ValueError("Invalid processed frame")
                    if review_copy:
                        # This is an unverified local draft, not a release-ready file.
                        safe_frame = safe_frame.copy()
                        label = "LOCAL REVIEW - NOT VERIFIED"
                        font = cv2.FONT_HERSHEY_SIMPLEX
                        scale = min(.65, max(.15, (width-4)/400))
                        (tw, th), baseline = cv2.getTextSize(label, font, scale, 1)
                        cv2.rectangle(safe_frame, (0, 0),
                                      (min(width-1, tw+6), min(height-1, th+baseline+6)),
                                      (0, 0, 0), -1)
                        cv2.putText(safe_frame, label, (3, th+3), font, scale,
                                    (255, 255, 255), 1, cv2.LINE_AA)
                    writer.write(safe_frame)
                    if progress is not None:
                        progress(index + 1, count)
                check()
                if cap.read()[0]:
                    raise ValueError("Source frame count differs from metadata")
            finally:
                writer.release()
            if stage is not None:
                stage("Verifying video")
            verify_export(temp, fps, count, width, height, check_cancel=check)
            if stage is not None:
                stage("Preparing download")
            # Same-directory hard link publishes complete output without overwrite.
            # Unsupported filesystems fail closed; the temporary directory cleans up.
            check()
            os.link(temp, output)
            try:
                check()
            except BaseException:
                output.unlink(missing_ok=True)
                raise
    finally:
        cap.release()
    return VideoSummary(count, withheld, faces, plates, fps, width, height,
                        perf_counter()-start, empty_review)
