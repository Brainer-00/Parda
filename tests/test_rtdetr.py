import numpy as np
import pytest

from parda.rtdetr import prepare, decode


def sample():
    return np.full((1, 300, 1), -20., np.float32), np.zeros((1, 300, 4), np.float32)


def test_preprocess_rgb_normalized():
    image = np.full((20, 40, 3), [10, 20, 30], np.uint8)
    tensor = prepare(image)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32 and tensor.flags.c_contiguous
    assert tensor[0, :, 0, 0] == pytest.approx(np.array([30, 20, 10])/255)


def test_threshold_and_original_coordinates():
    logits, boxes = sample()
    for i, score in enumerate([.108, .057, .150]):
        logits[0, i, 0] = np.log(score/(1-score))
        boxes[0, i] = [.5, .5, .2, .4]
    regions = decode(logits, boxes, (100, 200, 3))
    assert len(regions) == 2
    assert regions[0].confidence == pytest.approx(.108)
    assert (regions[0].x, regions[0].y, regions[0].width, regions[0].height) == pytest.approx((80, 30, 40, 40))
    assert regions[0].category == "license_plate"


def test_clips_bounds():
    logits, boxes = sample()
    logits[0, 0, 0] = 0
    boxes[0, 0] = [.02, .5, .2, .4]
    region, = decode(logits, boxes, (100, 200, 3))
    assert region.x == 0
    assert region.width == pytest.approx(24)


@pytest.mark.parametrize("bad", ["shape", "nan", "geometry", "threshold"])
def test_reject_invalid_output(bad):
    logits, boxes = sample()
    threshold = .08
    if bad == "shape":
        boxes = boxes[:, :2]
    elif bad == "nan":
        logits[0, 0, 0] = np.nan
    elif bad == "geometry":
        logits[0, 0, 0] = 0
    else:
        threshold = np.nan
    with pytest.raises(ValueError):
        decode(logits, boxes, (100, 200, 3), threshold)
