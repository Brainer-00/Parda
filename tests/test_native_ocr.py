"""Real local OCR on synthetic card glyphs, never real IDs or network downloads."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import rapidocr

from parda.redaction import opaque_mask
from parda.text import TextDetector
from scripts.make_split_card import sample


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
    regions = detector.detect(image)
    output = opaque_mask(image,regions,margin=.08)
    assert detector.last_diagnostics.unresolved==0
    assert {"name","student_id","address","phone"} <= {r.category for r in regions}
    for _,raw in annotations:
        glyphs = cv2.resize(raw,size)>=32
        assert np.all(output[glyphs]==0), "Required fictional value not fully masked"
    assert np.array_equal(output[labels],image[labels]), "Separate labels must remain visible"
