"""Single local camera session; processed output and explicit private framing snapshot."""
from threading import RLock
from time import perf_counter

import cv2
import numpy as np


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

    def start(self, index=0, *, mode="presenter"):
        with self.lock:
            self.stop()
            if mode not in {"presenter", "document"} or (mode == "document" and self.document is None):
                raise ValueError("Unavailable camera mode")
            self.mode = mode
            try:
                self.capture = self.capture_factory(index)
                if not self.capture.isOpened():
                    raise ValueError("Camera could not be opened")
                self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280 if mode == "document" else 640)
                self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720 if mode == "document" else 480)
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
            raise ValueError("Camera frame unavailable")
        h, w = frame.shape[:2]
        limit = 1280 if self.mode == "document" else 640
        if max(h, w) > limit:
            scale = limit / max(h, w)
            frame = cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))))
        return frame

    def framing_snapshot(self, *, confirmed=False):
        """Explicit private document framing only; never a processing fallback."""
        with self.lock:
            if confirmed is not True or self.mode != "document" or not self.active:
                raise ValueError("Active document mode and explicit confirmation required")
            return self._read().copy()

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
