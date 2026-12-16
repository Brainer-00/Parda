from types import SimpleNamespace

import numpy as np
import pytest

from parda.pipeline import ProcessedImage
from parda.redaction import Region, opaque_mask
from parda.self_assessment import FEATURE_NAMES, features, mask_map, rule_risk
from parda.text import OCRDiagnostics, regions_from_ocr
from training.collect import VARIANTS, coverage, sample, split_templates


def test_ocr_diagnostics_include_unclassified_lines_and_retry():
    box = [[2, 2], [40, 2], [40, 12], [2, 12]]
    result = SimpleNamespace(boxes=[box, box], txts=["Unknown", "Phone: X"],
                             scores=[.8, .99])
    diagnostics = OCRDiagnostics()
    image = np.full((100, 100, 3), 255, np.uint8)
    regions_from_ocr(result, lambda _: [], image, diagnostics)
    assert diagnostics.line_count == 2 and diagnostics.retries == 1
    assert diagnostics.min_confidence == .8
    assert diagnostics.min_relative_height == .1


def test_runtime_features_and_exact_mask():
    image = np.full((100, 100, 3), 255, np.uint8)
    image[0:5] = 0  # Naturally black, not a redaction mask.
    region = Region("name", 20, 20, 20, 10, .99, "preserved")
    result = ProcessedImage(opaque_mask(image, [region], margin=.08),
                            {"name": 1}, {"name": 1}, 0, 0,
                            selected_regions=(region,),
                            ocr_diagnostics=OCRDiagnostics(1, .99, .1, 0))
    footprint = mask_map(image, result)
    assert footprint[20:30, 20:40].all() and not footprint[:5].any()
    vector = features(image, result)
    assert vector.shape == (len(FEATURE_NAMES),)
    assert vector[-1] == footprint.mean()
    assert not rule_risk(vector)


def test_missing_diagnostics_rejected():
    image = np.full((10, 10, 3), 255, np.uint8)
    with pytest.raises(ValueError):
        features(image, ProcessedImage(image, {}, {}, 0, 0))


def test_coverage_uses_worst_required_field():
    a = np.array([[True, False], [False, False]])
    b = np.array([[False, True], [False, True]])
    footprint = np.array([[True, True], [False, False]])
    assert coverage(footprint, [a, b]) == .5
    assert coverage(np.ones((2, 2), dtype=bool), [a, b]) == 1


def test_template_split_is_grouped_and_reproducible():
    first = split_templates(24)
    assert first == split_templates(24)
    assert set(first) == set(range(24))
    assert set(first.values()) == {"train", "validation", "test"}


@pytest.mark.parametrize("variant", VARIANTS)
def test_generated_annotations_align(variant):
    image, masks = sample(7, variant)
    assert len(masks) >= 3
    assert all(m.shape == image.shape[:2] and m.any() for m in masks)
    same, _ = sample(7, variant)
    assert np.array_equal(image, same)


def test_empty_detection_is_risky():
    assert rule_risk(np.zeros(8))
