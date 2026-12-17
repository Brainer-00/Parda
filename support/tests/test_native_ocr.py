"""Real local OCR on synthetic card glyphs, never real IDs or network downloads."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import rapidocr

from parda.live_document import LiveDocument
from parda.pipeline import process_image
from parda.policy import Policy
from parda.text import TextDetector
from support.fixtures.make_split_card import sample
from support.fixtures.make_public_samples import ROOT, SAMPLES


@pytest.fixture(scope="module")
def detector():
    if len(list((Path(rapidocr.__file__).parent/"models").glob("*.onnx"))) < 3:
        pytest.skip("Bundled OCR weights unavailable; offline test only")
    return TextDetector()


@pytest.mark.parametrize("size", [(1000,600),(640,384)])
def test_split_card_native_ocr(detector,size):
    image,labels,annotations = sample()
    image = cv2.resize(image,size)
    labels = cv2.resize(labels,size)>=32
    class NoFaces:
        def detect(self, image):
            return []
    if size == (1000,600):
        result = process_image(image,NoFaces(),detector,Policy("public",frozenset()))
        output = result.image
        assert {"name","student_id","address","phone"} <= set(result.masked)
    else:
        result = LiveDocument(NoFaces(),detector).process(image)
        output = result.image
        assert all(f"{key}=" in result.status for key in ("name","student_id","address","phone"))
    assert detector.last_diagnostics.unresolved==0
    for _,raw in annotations:
        glyphs = cv2.resize(raw,size)>=32
        assert np.all(output[glyphs]==0), "Required fictional value not fully masked"
    assert np.array_equal(output[labels],image[labels]), "Separate labels must remain visible"


def test_fast_live_native_detection_conceals_all_located_text():
    image,labels,annotations = sample()
    size = (640,384)
    image = cv2.resize(image,size)
    class NoFaces:
        def detect(self, image):
            return []
    live = LiveDocument(NoFaces(),TextDetector())
    live.fast_text = True
    result = live.process(image)
    assert "fast all-text" in result.status
    for mask in [labels,*(raw for _,raw in annotations)]:
        assert np.all(result.image[cv2.resize(mask,size)>=32]==0)


@pytest.mark.parametrize("filename", SAMPLES)
def test_public_document_sample_native_ocr(detector, filename):
    image, labels, annotations = SAMPLES[filename]()
    saved = cv2.imread(str(ROOT / filename))
    assert np.array_equal(saved, image), "Committed sample differs from its generator"

    class NoFaces:
        def detect(self, image):
            return []

    result = process_image(saved, NoFaces(), detector, Policy("public", frozenset()))
    assert detector.last_diagnostics.unresolved == 0
    assert np.array_equal(result.image[labels >= 32], saved[labels >= 32])
    for category, mask in annotations:
        assert category in result.masked
        assert np.all(result.image[mask >= 32] == 0), "Annotated fictional value not fully masked"
