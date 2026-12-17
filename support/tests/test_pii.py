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


@pytest.mark.parametrize(("text", "expected"), [
    ("Father Name Sample Guardian", {"name"}),
    ("Reg. # 12345678", {"student_id"}),
    ("Res. Address House X", {"address"}),
    ("Res. Tel # 0210000000", {"phone"}),
    ("Cell # 0300 000 0000", {"phone"}),
    ("Identity Number 00000-0000000-0", {"cnic"}),
    ("In case of emergency, please inform Sample Guardian", {"name", "phone"}),
    ("+92 300 000 0000", {"phone"}),
])
def test_card_aliases_and_grouped_numbers(text, expected):
    assert classify_line(text) == expected


def test_spatial_fields_on_fictional_card():
    from parda.text import OCRDiagnostics
    rows = [
        ("Name", 20, 20, 55, 10),
        ("Example Student", 20, 35, 125, 15),
        ("Father Name", 20, 65, 100, 10),
        ("Example Guardian", 20, 80, 130, 15),
        ("Reg #", 20, 115, 40, 13),
        ("12345678", 95, 115, 75, 13),
        ("Res. Address", 20, 145, 90, 13),
        ("House X", 130, 145, 60, 13),
        ("Sample Block", 198, 145, 85, 13),
        ("In case of emergency please inform", 20, 180, 210, 10),
        ("Sample Parent", 110, 195, 95, 13),
        ("0300-0000000", 213, 195, 90, 13),
        ("Class", 20, 220, 35, 12),
        ("BS AI", 95, 220, 50, 12),
    ]
    # OCR reading order is not guaranteed.
    rows.reverse()
    result = SimpleNamespace(
        boxes=[[[x,y],[x+w,y],[x+w,y+h],[x,y+h]] for _,x,y,w,h in rows],
        txts=[t for t,*_ in rows], scores=[.99]*len(rows))
    diagnostics = OCRDiagnostics()
    regions = regions_from_ocr(result, diagnostics=diagnostics)
    observed = {(r.category, r.x, r.y) for r in regions}
    assert {("name",20,35),("name",20,80),("student_id",95,115),
            ("address",130,145),("address",198,145),("name",110,195),
            ("phone",213,195)} <= observed
    assert all(r.label_status == "preserved" for r in regions)
    assert all(r.y != 220 for r in regions)
    assert diagnostics.layout_fields and diagnostics.unresolved == 0


def test_unresolved_field_not_associated_across_next_label():
    from parda.value_geometry import UnresolvedFieldError
    boxes = [[[10,y],[100,y],[100,y+10],[10,y+10]] for y in (10,25,40)]
    result = SimpleNamespace(boxes=boxes, txts=["Name","Class","BS AI"],scores=[.99]*3)
    with pytest.raises(UnresolvedFieldError):
        regions_from_ocr(result)
    assert regions_from_ocr(result, required_categories=frozenset({"phone"})) == []


def test_layout_association_does_not_claim_unlabelled_name():
    result = SimpleNamespace(boxes=[[[10,10],[100,10],[100,25],[10,25]]],
                             txts=["Example Student"],scores=[.99])
    assert regions_from_ocr(result) == []


def test_overlapping_label_value_boxes_on_separate_rows():
    from parda.text import OCRDiagnostics
    def box(x,y,w,h):
        return [[x,y],[x+w,y],[x+w,y+h],[x,y+h]]
    lines = SimpleNamespace(
        boxes=[box(10,10,35,20),box(12,27,125,20),
               box(10,64,85,20),box(12,81,125,20),
               box(10,118,90,20),box(12,135,140,20)],
        txts=["Name","Example Student","Father Name","Example Guardian",
              "Identity Number","00000-0000000-0"],
        scores=[.99]*6)
    diagnostics = OCRDiagnostics()
    result = regions_from_ocr(lines,diagnostics=diagnostics,allow_unresolved=True)
    assert diagnostics.unresolved == 0
    assert {(r.category,r.y) for r in result} == {("name",27),("name",81),("cnic",135)}
