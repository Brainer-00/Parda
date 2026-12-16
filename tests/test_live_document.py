import numpy as np
import pytest
from parda.live_document import LiveDocument
from parda.redaction import Region
from parda.value_geometry import UnresolvedFieldError
from parda.text import regions_from_ocr, OCRDiagnostics
from types import SimpleNamespace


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
def test_empty_sensitive_text_keeps_scene_visible(faces):
    original = image()
    result = LiveDocument(Stub(faces), Stub([])).process(original)
    assert result.image[80, 180].tolist() == [220, 220, 220]
    assert "no sensitive text found" in result.status
    assert not np.shares_memory(result.image, original)
    if faces:
        assert not result.image[10:40, 10:40].any()
    else:
        assert np.array_equal(result.image, original)


def test_unresolved_field():
    class Broken:
        def detect(self, image):
            raise UnresolvedFieldError("test")
    with pytest.raises(UnresolvedFieldError):
        LiveDocument(Stub([]), Broken()).process(image())


def test_unexpected_error_propagates():
    class Broken:
        def detect(self, image):
            raise RuntimeError("test")
    with pytest.raises(RuntimeError):
        LiveDocument(Stub([]), Broken()).process(image())


def test_live_ocr_unresolved_label_keeps_other_findings():
    sample = SimpleNamespace(
        boxes=[[[10,10],[70,10],[70,20],[10,20]],
               [[10,40],[160,40],[160,55],[10,55]]],
        txts=["Name:", "Phone: 03001234567"], scores=[.99,.99])
    diag = OCRDiagnostics()
    regions = regions_from_ocr(sample, image=image(), diagnostics=diag,
                               allow_unresolved=True)
    assert diag.unresolved == 1
    assert [r.category for r in regions] == ["phone"]
    with pytest.raises(UnresolvedFieldError):
        regions_from_ocr(sample, image=image())


def test_live_preview_reports_unresolved_labels():
    text = Stub([Region("phone", 100, 50, 60, 15, .98)])
    text.last_diagnostics = OCRDiagnostics(line_count=2, unresolved=1)
    result = LiveDocument(Stub([]), text).process(image())
    assert "unresolved labels=1" in result.status
    assert not result.image[50:65,100:160].any()
