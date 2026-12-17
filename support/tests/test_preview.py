from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
import numpy as np
from support.web.preview import LatestCapture, PreviewPump


class Device:
    def __init__(self,index):
        self.closed = False
        self.count = 0
    def isOpened(self):
        return not self.closed
    def set(self,prop,value):
        return True
    def read(self):
        sleep(.005)
        self.count += 1
        return True,np.full((8,8,3),self.count%255,np.uint8)
    def release(self):
        self.closed = True


def test_latest_capture_skips_old_frames_and_releases():
    cap = LatestCapture(0,Device)
    try:
        ok, first = cap.read()
        assert ok
        deadline = monotonic()+1
        while cap.device.count < int(first[0,0,0])+4 and monotonic()<deadline:
            sleep(.005)
        ok, second = cap.read()
        assert ok and int(second[0,0,0]) > int(first[0,0,0])+1
    finally:
        cap.release()
    assert cap.device.closed
    assert cap.read() == (False,None)


class Camera:
    def __init__(self):
        self.count = 0
        self.stopped = False
        self.ready = Event()
    def next_frame(self):
        sleep(.005)
        self.count += 1
        self.ready.set()
        return SimpleNamespace(image=np.zeros((8,8,3),np.uint8),index=self.count),5.
    def stop(self):
        self.stopped = True


def test_preview_retains_latest_and_clears_on_pause():
    camera = Camera()
    pump = PreviewPump(camera)
    pump.resume()
    try:
        assert camera.ready.wait(1)
        deadline = monotonic()+1
        while camera.count < 5 and monotonic()<deadline:
            sleep(.005)
        sample,error,running = pump.snapshot(pump.session)
        assert running
        assert error is None and sample[0].index >= 4
        assert not sample[0].image.any()
        pump.pause()
        assert pump.snapshot(pump.session) == (None,None,False)
        pump.resume()
    finally:
        pump.stop()
    assert camera.stopped and pump.snapshot(pump.session) == (None,None,False)


def test_preview_failure_is_reported_without_cached_image():
    camera = Camera()
    def fail():
        raise ValueError("test")
    camera.next_frame = fail
    pump = PreviewPump(camera)
    pump.resume()
    try:
        pump.thread.join(timeout=1)
        assert pump.snapshot(pump.session) == (None,"ValueError",False)
    finally:
        pump.stop()


def test_capture_native_calls_stay_on_owner_thread():
    from threading import get_ident
    calls = []

    class ThreadBound(Device):
        def __init__(self,index):
            self.owner = get_ident()
            calls.append("open")
            super().__init__(index)
        def isOpened(self):
            assert get_ident() == self.owner
            return super().isOpened()
        def set(self,prop,value):
            assert get_ident() == self.owner
            calls.append(("set",prop,value))
            return True
        def read(self):
            assert get_ident() == self.owner
            calls.append("read")
            return super().read()
        def release(self):
            assert get_ident() == self.owner
            calls.append("release")
            super().release()

    cap = LatestCapture(0,ThreadBound)
    assert cap.set(3,640)
    assert cap.set(4,480)
    try:
        assert cap.isOpened()
        assert cap.read()[0]
    finally:
        cap.release()
    assert calls[:4] == ["open",("set",3,640),("set",4,480),"read"]
    assert calls[-1] == "release" and cap.device.closed


def test_capture_tries_second_backend_after_first_frame_failure(monkeypatch):
    from support.web import preview
    devices = []

    class BadDevice(Device):
        def read(self):
            return False,None

    def create(index, backend):
        device = BadDevice(index) if not devices else Device(index)
        devices.append(device)
        return device

    monkeypatch.setattr(preview.sys,"platform","win32")
    monkeypatch.setattr(preview.cv2,"VideoCapture",create)
    cap = LatestCapture(0)
    try:
        assert cap.isOpened() and cap.read()[0]
        assert len(devices)==2 and devices[0].closed
    finally:
        cap.release()
    assert devices[1].closed


def test_capture_unavailable_releases_all_attempts():
    devices=[]
    class NoFrame(Device):
        def read(self): return False,None
    def create(index):
        device=NoFrame(index)
        devices.append(device)
        return device
    cap=LatestCapture(0,create)
    try:
        assert not cap.isOpened()
        assert cap.read() == (False,None)
    finally:
        cap.release()
    assert devices[0].closed
