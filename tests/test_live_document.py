import numpy as np
import pytest
from parda.live_document import LiveDocument
from parda.redaction import Region
from parda.value_geometry import UnresolvedFieldError


class Stub:
    def __init__(self, regions):
        self.regions = regions

    def detect(self, image):
        return self.regions


def image():
    return np.full((100, 200, 3), 220, np.uint8)


def test_document_masks_text_and_face():
    original = image()
    result = LiveDocument(Stub([Region("face", 10, 10, 30, 30, .9)]),
                          Stub([Region("student_id", 100, 50, 60, 15, .98, "preserved")])).process(original)
    assert "local_review_only" in result.status
    assert not result.image[10:40, 10:40].any()
    assert not result.image[50:65, 100:160].any()
    assert np.all(result.image[50:65, 95:100] == 220)
    assert np.all(original == 220)


@pytest.mark.parametrize("faces", [[], [Region("face", 10, 10, 30, 30, .9)]])
def test_empty_sensitive_text_withheld(faces):
    result = LiveDocument(Stub(faces), Stub([])).process(image())
    assert not result.image.any()
    assert result.status.startswith("withhold")


def test_unresolved_field():
    class Broken:
        def detect(self, image):
            raise UnresolvedFieldError("test")
    assert not LiveDocument(Stub([]), Broken()).process(image()).image.any()


def test_unexpected_error_propagates():
    class Broken:
        def detect(self, image):
            raise RuntimeError("test")
    with pytest.raises(RuntimeError):
        LiveDocument(Stub([]), Broken()).process(image())
