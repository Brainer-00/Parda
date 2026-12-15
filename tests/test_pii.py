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


@pytest.mark.parametrize(("value", "category"), [
    ("Phone: O3OO-OOOOOOO", "phone"),
    ("Mobile No: 03OO—OOOOOOO", "phone"),
    ("CNIC: OOOOO-OOOOOOO-O", "cnic"),
    ("Email: demo (at) example", "email"),
    ("0300–0000000", "phone"),
])
def test_ocr_corrupted_labelled_fields(value, category):
    assert category in classify_line(value)


def test_label_without_value_does_not_imply_detection():
    assert classify_line("Phone:") == set()


def test_unlabelled_ordinary_text_is_not_a_phone_field():
    assert classify_line("Purpose: phone registration tutorial") == set()


def test_low_confidence_line_retried_at_original_coordinates():
    from parda.text import regions_from_ocr
    points = np.array([[10, 20], [90, 20], [90, 40], [10, 40]])
    result = SimpleNamespace(boxes=np.array([points]),
                             txts=["0000000-0000:0000d"], scores=[0.871])
    calls = []
    def retry(box):
        calls.append(box)
        return [("Phone:0300-0000000", 0.99)]
    region, = regions_from_ocr(result, retry)
    assert region.category == "phone"
    assert (region.x, region.y, region.width, region.height) == (10, 20, 80, 20)
    assert region.confidence == 0.99
    assert len(calls) == 1
    assert np.array_equal(calls[0], points)


def test_clear_non_sensitive_line_not_retried():
    result = SimpleNamespace(boxes=np.array([[[10, 20], [90, 20], [90, 40], [10, 40]]]),
                             txts=["Department: Computer Science"], scores=[0.999])
    def unexpected_retry(box):
        pytest.fail("High confidence line should not be retried")
    assert regions_from_ocr(result, unexpected_retry) == []


def test_crop_retry_is_clipped_to_original_image():
    from parda.text import crop_line
    image = np.zeros((30, 40, 3), dtype=np.uint8)
    points = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
    crop = crop_line(image, points)
    assert crop.shape == (12, 12, 3)
    assert not np.shares_memory(crop, image)


@pytest.mark.parametrize(("value", "category"), [
    ("Name: Demo Student", "name"),
    ("Father's Name: Sample Guardian", "name"),
    ("Student ID: DEMO-0001", "student_id"),
    ("Registration No: DEMO-001", "student_id"),
    ("Roll Number: DEMO-002", "student_id"),
    ("Address: House X, Sample Street", "address"),
    ("Permanent Address: Sample Block", "address"),
])
def test_labelled_identity_fields(value, category):
    assert classify_line(value) == {category}


@pytest.mark.parametrize("value", ["Department Name: Computer Science", "Address:", "Purpose: address verification"])
def test_non_matching_identity_labels(value):
    assert classify_line(value) == set()
