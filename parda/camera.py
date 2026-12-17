"""Single local camera session; processed preview, no recording."""
from threading import RLock
from time import perf_counter

import cv2
import numpy as np


class CameraUnavailableError(ValueError):
    """The device did not open or produce its initial frame."""


class CameraFrameError(ValueError):
    """An active device did not produce a valid frame."""


class CameraSession:
    def __init__(self, presenter, capture_factory=cv2.VideoCapture, *, document=None):
        self.presenter = presenter
        self.document = document
        self.mode = "presenter"
        self.capture_factory = capture_factory
        self.capture = None
        self.lock = RLock()

    @property
    def active(self):
        return self.capture is not None

    @property
    def frame_limit(self):
        return 1280 if self.mode == "document" and not getattr(self.document, "fast_text", False) else 640

    def start(self, index=0, *, mode="presenter"):
        with self.lock:
            self.stop()
            if mode not in {"presenter", "document"} or (mode == "document" and self.document is None):
                raise ValueError("Unavailable camera mode")
            self.mode = mode
            try:
                self.capture = self.capture_factory(index)
                width = self.frame_limit
                self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720 if width == 1280 else 480)
                for prop, value in ((cv2.CAP_PROP_FPS, 30), (cv2.CAP_PROP_BUFFERSIZE, 1)):
                    try:
                        self.capture.set(prop, value)
                    except cv2.error:
                        pass  # Optional driver hints.
                if not self.capture.isOpened():
                    raise CameraUnavailableError("Camera could not be opened")
            except Exception:
                self.stop()
                raise

    def stop(self):
        with self.lock:
            self.presenter.clear()
            capture, self.capture = self.capture, None
            if capture is not None:
                capture.release()

    def _read(self):
        if not self.active:
            raise ValueError("Camera is stopped")
        ok, frame = self.capture.read()
        if (not ok or not isinstance(frame, np.ndarray) or frame.ndim != 3
                or frame.shape[2] != 3 or not frame.size or frame.dtype != np.uint8):
            self.stop()
            raise CameraFrameError("Camera frame unavailable")
        h, w = frame.shape[:2]
        limit = self.frame_limit
        if max(h, w) > limit:
            scale = limit / max(h, w)
            frame = cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))))
        return frame

    def enroll(self, *, consent):
        with self.lock:
            self.presenter.clear()
            if self.mode != "presenter":
                raise ValueError("Enrollment only available in presenter mode")
            if consent is not True:
                raise ValueError("Explicit consent required")
            try:
                self.presenter.enroll(self._read(), consent=True)
            except Exception:
                self.presenter.clear()
                raise

    def clear(self):
        with self.lock:
            self.presenter.clear()

    def next_frame(self):
        with self.lock:
            start = perf_counter()
            try:
                frame = self._read()
                processor = self.document if self.mode == "document" else self.presenter
                result = processor.process(frame)
                if (result.image.shape != frame.shape or result.image.dtype != np.uint8
                        or np.shares_memory(result.image, frame)):
                    raise ValueError("Invalid protected preview")
                return result, (perf_counter()-start)*1000
            except Exception:
                self.stop()
                raise
