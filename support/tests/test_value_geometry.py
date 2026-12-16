from types import SimpleNamespace

import numpy as np
import pytest

from parda.pipeline import process_image
from parda.policy import Policy
from parda.redaction import opaque_mask
from parda.text import regions_from_ocr
from parda.value_geometry import UnresolvedFieldError


def box(x0, x1, y0=10, y1=30):
    return [[x0,y0], [x1,y0], [x1,y1], [x0,y1]]


def fixture(label="Name:", value="Demo Student", space=" "):
    # Annotated synthetic glyph blocks; native OCR output shape is mocked.
    image = np.full((50, 400, 3), 255, dtype=np.uint8)
    words = []
    label_pixels, value_pixels = [], []
    x = 10
    for part, pixels in [(label, label_pixels), (value, value_pixels)]:
        for char in part:
            if char == " ":
                x += 5
                continue
            words.append((char, .99, box(x, x+10)))
            image[15:25, x+2:x+8] = 20
            pixels.append(slice(x+2,x+8))
            x += 10
        x += 4
    result = SimpleNamespace(boxes=[box(10, x-4)], txts=[label+space+value],
                             scores=[.99], word_results=[words])
    return image, result, label_pixels, value_pixels


@pytest.mark.parametrize("label,value", [
    ("Name:", "Demo Student"), ("Student ID:", "DEMO-0001"),
    ("CNIC:", "00000-0000000-0"), ("Phone:", "0300-0000000"),
    ("Email:", "demo@example.com"), ("Address:", "House X, Sample Street"),
])
@pytest.mark.parametrize("space", ["", " "])
def test_value_pixels_covered_and_labels_unchanged(label, value, space):
    image, result, labels, values = fixture(label, value, space)
    before = image.copy()
    region, = regions_from_ocr(result, image=image)
    assert region.label_status == "preserved"
    output = opaque_mask(image, [region], margin=.08)
    for xs in labels:
        assert np.array_equal(output[15:25, xs], image[15:25, xs])
    for xs in values:
        assert np.all(output[15:25, xs] == 0)
    assert np.array_equal(image, before)


@pytest.mark.parametrize("failure", ["missing", "wrong_text", "low_score", "reverse", "tilted", "no_gap", "mixed"])
def test_uncertain_boundary_falls_back(failure):
    image, result, _, values = fixture()
    if failure == "missing":
        result.word_results = None
    elif failure == "wrong_text":
        result.word_results[0][0] = ("X", .99, box(10,20))
    elif failure == "low_score":
        result.scores = [.8]
    elif failure == "reverse":
        result.word_results[0].reverse()
    elif failure == "tilted":
        result.boxes[0][1][1] += 8
    elif failure == "no_gap":
        image[15:25, 10:result.boxes[0][1][0]] = 20
    else:
        image, result, _, values = fixture("Name:", "Demo demo@example.com")
    regions = regions_from_ocr(result, image=image)
    assert regions and all(r.label_status == "fallback" for r in regions)
    output = opaque_mask(image, regions, margin=.08)
    for xs in values:
        assert np.all(output[15:25, xs] == 0)


@pytest.mark.parametrize("text", ["Name:", "Student ID:", "Phone: "])
def test_unlocalized_label_withholds(text):
    result = SimpleNamespace(boxes=[box(10,100)], txts=[text], scores=[.99])
    with pytest.raises(UnresolvedFieldError):
        regions_from_ocr(result)


def test_retry_keeps_full_line_mask():
    image, result, _, _ = fixture("Phone:", "0300-0000000")
    result.txts = ["unrecognized"]
    result.scores = [.87]
    region, = regions_from_ocr(result, lambda _: [("Phone:0300-0000000", .99)], image)
    assert region.label_status == "fallback"
    assert region.x == 10


def test_pipeline_reports_value_only_and_retention():
    image, result, _, values = fixture()
    class Empty:
        def detect(self, image):
            return []
    class Text:
        def detect(self, image):
            return regions_from_ocr(result, image=image)
    public = process_image(image, Empty(), Text(), Policy("public", frozenset()))
    assert public.labels_preserved == 1 and public.label_fallbacks == 0
    custom = process_image(image, Empty(), Text(), Policy("custom", frozenset({"name"})))
    assert custom.labels_preserved == 0 and np.array_equal(custom.image, image)
    for xs in values:
        assert np.all(public.image[15:25, xs] == 0)
