from types import SimpleNamespace

import numpy as np
import pytest

from parda.pii import classify_line
from parda.text import regions_from_ocr


@pytest.mark.parametrize(("value", "category"), [
    ("CNIC: 00000-0000000-0", "cnic"),
    ("CNIC: 0000000000000", "cnic"),
    ("Phone: 0300-0000000", "phone"),
    ("Phone: +92 300 0000000", "phone"),
    ("Email: demo@example.com", "email"),
])
def test_supported_patterns(value, category):
    assert category in classify_line(value)


def test_non_sensitive_line():
    assert classify_line("Department: Computer Science") == set()


def test_polygon_coordinates():
    result = SimpleNamespace(
        boxes=np.array([[[10, 20], [90, 20], [90, 40], [10, 40]]]),
        txts=["Email: demo@example.com"], scores=[0.92],
    )
    region, = regions_from_ocr(result)
    assert (region.category, region.x, region.y, region.width, region.height) == ("email", 10, 20, 80, 20)


def test_empty_ocr_result():
    assert regions_from_ocr(SimpleNamespace(boxes=None, txts=None, scores=None)) == []
