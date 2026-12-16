from types import SimpleNamespace

import numpy as np
import pytest

from parda.camera import CameraSession


class Capture:
    def __init__(self, index=0):
        self.opened = True
        self.frame = np.full((480, 640, 3), 200, np.uint8)

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        return True

    def read(self):
        return self.opened, self.frame.copy()

    def release(self):
        self.opened = False


class Presenter:
    enrolled = False

    def clear(self):
        self.enrolled = False

    def enroll(self, image, *, consent):
        assert consent
        self.enrolled = True

    def process(self, image):
        return SimpleNamespace(image=np.zeros_like(image))


def camera():
    return CameraSession(Presenter(), Capture)


def test_start_defaults_to_no_authorization():
    c = camera()
    c.presenter.enrolled = True
    c.start()
    assert c.active and not c.presenter.enrolled
    result, _ = c.next_frame()
    assert not result.image.any()
    c.stop()


def test_explicit_enrollment_clear_and_stop():
    c = camera()
    c.start()
    cap = c.capture
    c.enroll(consent=True)
    assert c.presenter.enrolled
    c.clear()
    assert not c.presenter.enrolled
    c.enroll(consent=True)
    c.stop()
    assert not c.active and not c.presenter.enrolled and not cap.opened


def test_denied_enrollment_clears_previous():
    c = camera()
    c.start()
    c.enroll(consent=True)
    with pytest.raises(ValueError):
        c.enroll(consent=False)
    assert not c.presenter.enrolled


def test_bad_capture_releases_and_clears():
    c = camera()
    c.start()
    c.enroll(consent=True)
    c.capture.opened = False
    with pytest.raises(ValueError):
        c.next_frame()
    assert not c.active and not c.presenter.enrolled


def test_processing_failure_stops():
    c = camera()
    c.start()
    cap = c.capture
    c.enroll(consent=True)
    def broken(image):
        raise RuntimeError("inference")
    c.presenter.process = broken
    with pytest.raises(RuntimeError):
        c.next_frame()
    assert not c.active and not cap.opened and not c.presenter.enrolled


def test_raw_alias_rejected():
    c = camera()
    c.start()
    c.presenter.process = lambda image: SimpleNamespace(image=image)
    with pytest.raises(ValueError):
        c.next_frame()
    assert not c.active


def test_restart_releases_old_camera():
    c = camera()
    c.start()
    old = c.capture
    c.enroll(consent=True)
    c.start()
    assert not old.opened and c.active and not c.presenter.enrolled


def test_document_mode_clears_enrollment():
    c = CameraSession(Presenter(), Capture, document=Presenter())
    c.start()
    c.enroll(consent=True)
    c.start(mode="document")
    assert not c.presenter.enrolled
    with pytest.raises(ValueError):
        c.enroll(consent=True)
    c.document.process = lambda image: SimpleNamespace(image=np.full_like(image, 42))
    result, _ = c.next_frame()
    assert np.all(result.image == 42)
    c.stop()


def test_unavailable_document_mode_stops_camera():
    c = camera()
    c.start()
    cap = c.capture
    with pytest.raises(ValueError):
        c.start(mode="document")
    assert not c.active and not cap.opened


def test_private_framing_requires_active_document_and_confirmation():
    c = CameraSession(Presenter(), Capture, document=Presenter())
    with pytest.raises(ValueError):
        c.framing_snapshot(confirmed=True)
    c.start()
    with pytest.raises(ValueError):
        c.framing_snapshot(confirmed=True)
    c.start(mode="document")
    with pytest.raises(ValueError):
        c.framing_snapshot()
    snapshot = c.framing_snapshot(confirmed=True)
    assert np.all(snapshot == 200)
    assert not np.shares_memory(snapshot, c.capture.frame)
    c.stop()
    with pytest.raises(ValueError):
        c.framing_snapshot(confirmed=True)
