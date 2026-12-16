"""Bounded latest-frame capture and independently processed preview."""
from threading import Condition, Event, Lock, Thread
from time import monotonic
import cv2


class LatestCapture:
    def __init__(self, index, factory=cv2.VideoCapture):
        self.device = factory(index)
        self.cv = Condition()
        self.stop_event = Event()
        self.thread = None
        self.frame = None
        self.seq = self.consumed = 0
        self.failed = False

    def isOpened(self):
        return self.device.isOpened()

    def set(self, prop, value):
        return self.device.set(prop, value)

    def _loop(self):
        try:
            while not self.stop_event.is_set():
                ok, frame = self.device.read()
                if not ok or frame is None:
                    break
                with self.cv:
                    if self.stop_event.is_set():
                        break
                    self.frame = frame
                    self.seq += 1
                    self.cv.notify_all()
        finally:
            try:
                self.device.release()
            finally:
                with self.cv:
                    self.failed = True
                    self.frame = None
                    self.cv.notify_all()

    def read(self):
        with self.cv:
            if self.stop_event.is_set():
                return False, None
            if self.thread is None:
                self.thread = Thread(target=self._loop, daemon=True, name="parda-capture")
                self.thread.start()
            ready = self.cv.wait_for(
                lambda: self.failed or self.stop_event.is_set() or self.seq > self.consumed,
                timeout=3)
            if not ready or self.failed or self.stop_event.is_set():
                return False, None
            self.consumed = self.seq
            return True, self.frame.copy()

    def release(self):
        self.stop_event.set()
        with self.cv:
            self.frame = None
            self.cv.notify_all()
            thread = self.thread
        if thread is None:
            self.device.release()
        else:
            # Do not release a native device concurrently with a blocked read.
            thread.join(timeout=3)


class PreviewPump:
    """One inference worker and at most one processed result; no backlog."""
    def __init__(self, camera):
        self.camera = camera
        self.lock = Lock()
        self.stop_event = Event()
        self.thread = None
        self.latest = None
        self.error = None
        self.last_time = None
        self.fps = 0.

    def resume(self):
        if self.thread is not None:
            raise RuntimeError("Preview already running")
        self.stop_event.clear()
        with self.lock:
            self.latest = self.error = self.last_time = None
            self.fps = 0.
        self.thread = Thread(target=self._loop, daemon=True, name="parda-inference")
        self.thread.start()

    def _loop(self):
        try:
            while not self.stop_event.is_set():
                result, ms = self.camera.next_frame()
                now = monotonic()
                with self.lock:
                    if self.stop_event.is_set():
                        break
                    if self.last_time is not None:
                        current = 1/max(now-self.last_time, .001)
                        self.fps = current if not self.fps else .8*self.fps + .2*current
                    self.last_time = now
                    self.latest = (result, ms, self.fps)
        except Exception as error:
            with self.lock:
                self.latest = None
                self.error = type(error).__name__

    def take(self):
        with self.lock:
            value, self.latest = self.latest, None
            return value, self.error

    def pause(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        with self.lock:
            self.latest = self.error = self.last_time = None
            self.fps = 0.

    def stop(self):
        self.pause()
        self.camera.stop()
