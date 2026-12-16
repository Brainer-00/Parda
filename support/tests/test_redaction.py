import numpy as np
import pytest

from parda.redaction import Region, opaque_mask


def test_masks_region_without_changing_source():
    image = np.full((20, 20, 3), 255, dtype=np.uint8)
    result = opaque_mask(image, [Region("face", 5, 5, 5, 5, 0.9)], margin=0)
    assert np.all(result[5:10, 5:10] == 0)
    assert np.all(image == 255)
    assert np.all(result[:5] == 255)
    assert np.all(result[10:] == 255)


def test_mask_clips_and_expands():
    image = np.full((10, 10, 3), 255, dtype=np.uint8)
    result = opaque_mask(image, [Region("face", 0, 0, 5, 5, 0.8)])
    assert np.all(result[:6, :6] == 0)
    assert np.all(result[6:, :] == 255)


def test_invalid_detection_is_rejected():
    image = np.full((10, 10, 3), 255, dtype=np.uint8)
    with pytest.raises(ValueError):
        opaque_mask(image, [Region("face", 2, 2, -3, 4, 0.9)])
