"""Single local camera session; no raw preview or recording."""
from threading import RLock
from time import perf_counter

import cv2
import numpy as np


class CameraSession:
    def __init__(self, presenter, capture_factory=cv2.VideoCapture):
        self.presenter = presenter
        self.capture_factory = capture_factory
        self.capture = None
        self.lock = RLock()

    @property
    def active(self):
        return self.capture is not None

    def start(self, index=0):
        with self.lock:
            self.stop()
            try:
                self.capture = self.capture_factory(index)
                if not self.capture.isOpened():
                    raise ValueError("Camera could not be opened")
                self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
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
        if max(h, w) > 640:
            scale = 640 / max(h, w)
            frame = cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))))
        return frame

    def enroll(self, *, consent):
        with self.lock:
            self.presenter.clear()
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
                result = self.presenter.process(frame)
                if (result.image.shape != frame.shape or result.image.dtype != np.uint8
                        or np.shares_memory(result.image, frame)):
                    raise ValueError("Invalid protected preview")
                return result, (perf_counter()-start)*1000
            except Exception:
                self.stop()
                raise
