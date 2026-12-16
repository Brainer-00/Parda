"""Bounded latest-frame capture and independently processed preview."""
from threading import Condition, Event, Lock, RLock, Thread
from time import monotonic
import sys

import cv2
import numpy as np


class LatestCapture:
    """Own all native camera operations on one reader thread.

    Windows capture backends may require open/configure/read/release on the
    same thread. A backend is accepted only after a valid first frame.
    """
    def __init__(self, index, factory=None):
        self.index = index
        self.factory = factory
        self.device = None
        self.properties = {}
        self.cv = Condition()
        self.stop_event = Event()
        self.thread = None
        self.frame = None
        self.seq = self.consumed = 0
        self.failed = False

    def _start(self):
        if self.thread is None and not self.stop_event.is_set():
            self.thread = Thread(target=self._loop, daemon=True, name="parda-capture")
            self.thread.start()

    def isOpened(self):
        with self.cv:
            self._start()
            ready = self.cv.wait_for(
                lambda: self.seq > 0 or self.failed or self.stop_event.is_set(),
                timeout=10)
            return bool(ready and not self.failed and not self.stop_event.is_set()
                        and self.seq > 0)

    def set(self, prop, value):
        with self.cv:
            if self.thread is not None or self.stop_event.is_set():
                return False
            self.properties[prop] = value
            return True

    def _devices(self):
        if self.factory is not None:
            yield lambda: self.factory(self.index)
        elif sys.platform == "win32":
            # DirectShow often avoids delayed MSMF startup; retry the other
            # backend if opening or the initial frame fails.
            yield lambda: cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
            yield lambda: cv2.VideoCapture(self.index, cv2.CAP_MSMF)
        else:
            yield lambda: cv2.VideoCapture(self.index)

    @staticmethod
    def _valid(ok, frame):
        return (ok and isinstance(frame, np.ndarray) and frame.ndim == 3
                and frame.shape[2] == 3 and frame.size and frame.dtype == np.uint8)

    def _publish(self, frame):
        with self.cv:
            if self.stop_event.is_set():
                return False
            self.frame = frame.copy()
            self.seq += 1
            self.cv.notify_all()
            return True

    def _loop(self):
        try:
            for create in self._devices():
                if self.stop_event.is_set():
                    break
                device = None
                started = False
                try:
                    device = self.device = create()
                    if not device.isOpened():
                        continue
                    for prop, value in self.properties.items():
                        device.set(prop, value)
                    # Allow a few warm-up reads before trying the next backend.
                    for _ in range(3):
                        if self.stop_event.is_set():
                            break
                        ok, frame = device.read()
                        if self._valid(ok, frame):
                            started = self._publish(frame)
                            break
                        self.stop_event.wait(.05)
                    if not started:
                        continue
                    while not self.stop_event.is_set():
                        ok, frame = device.read()
                        if not self._valid(ok, frame) or not self._publish(frame):
                            break
                except Exception:
                    # Driver errors are not permission to display raw media.
                    pass
                finally:
                    if device is not None:
                        try:
                            device.release()
                        except Exception:
                            pass
                if started:
                    break  # do not silently switch devices after streaming
        finally:
            with self.cv:
                self.failed = True
                self.frame = None
                self.cv.notify_all()

    def read(self):
        with self.cv:
            self._start()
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
        if thread is not None:
            # Do not release a native device concurrently with a blocked read.
            thread.join(timeout=3)


class PreviewPump:
    """One inference worker and at most one processed result; no backlog."""
    def __init__(self, camera):
        self.camera = camera
        self.lock = Lock()
        self.lifecycle = RLock()
        self.ready = Condition(self.lock)
        self.stop_event = Event()
        self.thread = None
        self.latest = None
        self.error = None
        self.last_time = None
        self.fps = 0.

    def start(self, index, *, mode, policy=None):
        with self.lifecycle:
            self.stop()
            self.camera.start(index, mode=mode)
            if policy is not None:
                self.camera.document.policy = policy
            self.resume()

    def resume(self):
        with self.lifecycle:
            self._resume()

    def _resume(self):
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
                    self.ready.notify_all()
        except Exception as error:
            with self.lock:
                self.latest = None
                self.error = type(error).__name__
                self.ready.notify_all()

    def take(self, wait=0):
        with self.ready:
            if wait and self.latest is None and self.error is None:
                self.ready.wait_for(lambda: self.latest is not None or self.error is not None
                                    or self.stop_event.is_set(), timeout=wait)
            value, self.latest = self.latest, None
            return value, self.error

    def pause(self):
        with self.lifecycle:
            self._pause()

    def _pause(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        with self.lock:
            self.latest = self.error = self.last_time = None
            self.fps = 0.
            self.ready.notify_all()

    def stop(self):
        with self.lifecycle:
            self._pause()
            self.camera.stop()

    def change_enrollment(self, enroll):
        with self.lifecycle:
            self._pause()
            try:
                if enroll:
                    self.camera.enroll(consent=True)
                else:
                    self.camera.clear()
            finally:
                if self.camera.active:
                    self._resume()

