import numpy as np
import pytest

from parda.pipeline import process_image
from parda.policy import Policy, load_policy
from parda.redaction import Region


class StubDetector:
    def __init__(self, regions):
        self.regions = regions

    def detect(self, image):
        return self.regions


def test_public_masks_face_and_text():
    source = np.full((100, 100, 3), 255, dtype=np.uint8)
    faces = StubDetector([Region("face", 10, 10, 10, 10, .9)])
    text = StubDetector([Region("phone", 50, 50, 10, 10, .9)])
    result = process_image(source, faces, text, Policy("public", frozenset()))
    assert result.masked == {"face": 1, "phone": 1}
    assert np.all(result.image[10:20, 10:20] == 0)
    assert np.all(result.image[50:60, 50:60] == 0)
    assert np.all(source == 255)


def test_custom_retains_phone_only():
    source = np.full((100, 100, 3), 255, dtype=np.uint8)
    faces = StubDetector([Region("face", 10, 10, 10, 10, .9)])
    text = StubDetector([Region("phone", 50, 50, 10, 10, .9)])
    result = process_image(source, faces, text, Policy("custom", frozenset({"phone"})))
    assert result.detected["phone"] == 1
    assert result.masked == {"face": 1}
    assert np.all(result.image[50:60, 50:60] == 255)


def test_selected_overlapping_mask_wins():
    source = np.full((100, 100, 3), 255, dtype=np.uint8)
    text = StubDetector([Region("phone", 10, 10, 20, 20, .9),
                         Region("email", 10, 10, 20, 20, .9)])
    result = process_image(source, StubDetector([]), text, Policy("custom", frozenset({"phone"})))
    assert np.all(result.image[10:30, 10:30] == 0)


def test_retain_requires_confirmation():
    with pytest.raises(ValueError):
        load_policy("custom", ["phone"], False)


def test_public_cannot_retain():
    with pytest.raises(ValueError):
        load_policy("public", ["phone"], True)


def test_detector_exception_is_not_swallowed():
    class FailingDetector:
        def detect(self, image):
            raise RuntimeError("test failure")
    with pytest.raises(RuntimeError):
        process_image(np.zeros((10, 10, 3), dtype=np.uint8), StubDetector([]),
                      FailingDetector(), Policy("public", frozenset()))


def test_custom_policy_loads_confirmed_override():
    policy = load_policy("custom", ["phone"], True)
    assert policy.retain == frozenset({"phone"})


def test_custom_defaults_to_conceal_all():
    assert load_policy("custom", [], False).retain == frozenset()


def test_name_and_id_retention_is_independent_of_address():
    policy = load_policy("custom", ["name", "student_id"], True)
    regions = [Region(c, 10, 10, 20, 20, .9) for c in ["name", "student_id", "address"]]
    assert [r.category for r in policy.selected(regions)] == ["address"]


def test_public_masks_all_supported_categories():
    from parda.policy import SUPPORTED
    policy = load_policy("public", [], False)
    regions = [Region(c, 10, 10, 20, 20, .9) for c in sorted(SUPPORTED)]
    assert policy.selected(regions) == regions
