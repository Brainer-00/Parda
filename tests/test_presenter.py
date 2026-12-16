import numpy as np
import pytest

from parda.presenter import PresenterSession

IMAGE = np.full((240, 480, 3), 200, np.uint8)


def row(x, score=.99, size=100):
    return np.array([x, 40, size, size, x+25, 65, x+65, 65,
                     x+45, 85, x+30, 110, x+60, 110, score], np.float32)


class Faces:
    rows = [row(30)]

    def landmarks(self, image):
        return np.asarray(self.rows)


class Comparison:
    def feature(self, image, face):
        v = np.zeros(128, np.float32)
        v[0 if face[0] < 150 else 1] = 1
        return v


def session():
    faces = Faces()
    s = PresenterSession(faces, Comparison())
    s.enroll(IMAGE, consent=True)
    return s, faces


def test_only_matching_candidate_retained():
    s, f = session()
    f.rows = [row(30), row(250)]
    r = s.process(IMAGE)
    assert (r.detected, r.retained, r.masked) == (2, 1, 1)
    assert np.all(r.image[40:140, 30:130] == 200)
    assert not r.image[40:140, 250:350].any()
    assert np.all(IMAGE == 200)


def test_ambiguous_multiple_matches_mask_all():
    s, f = session()
    f.rows = [row(10), row(120)]
    r = s.process(IMAGE)
    assert (r.retained, r.masked) == (0, 2)


def test_clear_removes_authorization():
    s, f = session()
    s.clear()
    assert not s.enrolled
    assert s.process(IMAGE).masked == 1


def test_no_detection_black_frame():
    s, f = session()
    f.rows = []
    r = s.process(IMAGE)
    assert not r.image.any()
    assert r.action == "withhold_no_detections"


@pytest.mark.parametrize("rows,consent", [
    ([row(30)], False),
    ([], True),
    ([row(30), row(250)], True),
    ([row(30, .7)], True),
    ([row(30, size=60)], True),
])
def test_failed_enrollment_clears_prior_reference(rows, consent):
    s, f = session()
    f.rows = rows
    with pytest.raises(ValueError):
        s.enroll(IMAGE, consent=consent)
    assert not s.enrolled


def test_uncertain_face_is_masked():
    s, f = session()
    f.rows = [row(30, .7)]
    assert s.process(IMAGE).masked == 1


def test_comparison_error_masks_face():
    s, f = session()
    class Broken:
        def feature(self, image, row):
            raise RuntimeError("comparison failed")
    s.comparison = Broken()
    assert s.process(IMAGE).masked == 1
