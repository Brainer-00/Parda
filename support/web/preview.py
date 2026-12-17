"""Bounded latest-frame capture and independently processed preview."""
from threading import Condition, Event, Lock, RLock, Thread
from time import monotonic
from uuid import uuid4
import asyncio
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
                        try:
                            device.set(prop, value)
                        except cv2.error:
                            if prop not in (cv2.CAP_PROP_FPS, cv2.CAP_PROP_BUFFERSIZE):
                                raise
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
    """One inference worker and one encoded protected frame, with no backlog."""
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
        self.jpeg = None
        self.sequence = 0
        self.session = None
        self.ticket = None
        self.finished = None
        self.running = False

    def start(self, index, *, mode, policy=None, fast_text=False, ticket=None, finished=None):
        with self.lifecycle:
            self.stop()
            self.ticket, self.finished = ticket, finished
            if policy is not None:
                self.camera.document.policy = policy
                self.camera.document.fast_text = fast_text
            try:
                if ticket is not None:
                    ticket.check()
                self.camera.start(index, mode=mode)
                if ticket is not None:
                    ticket.check()
                with self.ready:
                    self.session = uuid4().hex
                    self.running = True
                self.resume()
                return self.session
            except BaseException:
                self._terminal()
                raise

    def resume(self):
        with self.lifecycle:
            self._resume()

    def _resume(self):
        if self.thread is not None:
            raise RuntimeError("Preview already running")
        self.stop_event.clear()
        with self.ready:
            self.latest = self.error = self.last_time = self.jpeg = None
            self.fps = 0.
            self.running = True
        self.thread = Thread(target=self._loop, daemon=True, name="parda-inference")
        self.thread.start()

    def _cancelled(self):
        return self.ticket is not None and self.ticket.cancelled

    def _loop(self):
        failed = False
        try:
            while not self.stop_event.is_set() and not self._cancelled():
                result, ms = self.camera.next_frame()
                ok,data = cv2.imencode(".jpg",result.image,[cv2.IMWRITE_JPEG_QUALITY,72])
                if not ok:
                    raise ValueError("Preview encoding failed")
                now = monotonic()
                with self.ready:
                    if self.stop_event.is_set() or self._cancelled():
                        break
                    if self.last_time is not None:
                        current = 1/max(now-self.last_time,.001)
                        self.fps = current if not self.fps else .8*self.fps + .2*current
                    self.last_time = now
                    self.latest = (result,ms,self.fps)
                    self.jpeg = data.tobytes()
                    self.sequence += 1
                    self.ready.notify_all()
        except Exception as error:
            failed = True
            with self.ready:
                self.latest = self.jpeg = None
                self.error = type(error).__name__
                self.ready.notify_all()
        finally:
            if failed or self._cancelled():
                self._terminal()

    def _terminal(self):
        # Called after the worker's final inference or after explicit join.
        # Release capture before allowing a replacement to acquire inference.
        try:
            self.camera.stop()
        finally:
            with self.ready:
                self.running = False
                self.latest = self.jpeg = None
                callback, ticket = self.finished, self.ticket
                self.finished = self.ticket = None
                self.ready.notify_all()
            if callback is not None and ticket is not None:
                callback(ticket)

    def take(self, wait=0):
        """Consume latest sample (used by local tests and diagnostics)."""
        with self.ready:
            if wait and self.latest is None and self.error is None:
                self.ready.wait_for(lambda: self.latest is not None or self.error is not None
                                    or self.stop_event.is_set(),timeout=wait)
            value,self.latest = self.latest,None
            return value,self.error

    def snapshot(self, session):
        with self.ready:
            if session != self.session:
                return None,None,False
            return self.latest,self.error,self.running and not self._cancelled()

    async def frames(self, session):
        """Multipart body; slow clients skip old protected JPEGs."""
        seq = -1
        while True:
            with self.ready:
                if session != self.session or not self.running or self.stop_event.is_set() or self._cancelled():
                    return
                data = self.jpeg if self.sequence != seq else None
                if data is not None:
                    seq = self.sequence
            if data is None:
                await asyncio.sleep(.025)
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(data)).encode("ascii") + b"\r\n\r\n" + data + b"\r\n")

    def pause(self):
        with self.lifecycle:
            self._pause()

    def _pause(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        with self.ready:
            self.latest = self.jpeg = self.last_time = None
            self.fps = 0.
            self.ready.notify_all()

    def stop(self):
        with self.lifecycle:
            self._pause()
            self._terminal()

    def change_enrollment(self, enroll, session=None):
        with self.lifecycle:
            if session is not None and session != self.session:
                raise ValueError("Camera session has changed")
            if not self.running or self._cancelled():
                raise ValueError("Camera is not active")
            self._pause()
            try:
                if not self.running or self._cancelled():
                    raise ValueError("Camera is stopping")
                if enroll:
                    self.camera.enroll(consent=True)
                else:
                    self.camera.clear()
            finally:
                if self.camera.active and not self._cancelled():
                    with self.ready:
                        self.session = uuid4().hex
                    self.resume()
                else:
                    self._terminal()
