from types import SimpleNamespace

import numpy as np
import pytest

from parda.plates import prepare, decode, validate_input, DetailedPlateDetector
from parda.redaction import Region
from parda.surveillance import process_surveillance


def test_letterbox_rgb_raw_pixels():
    image = np.full((320, 640, 3), [10, 20, 30], np.uint8)
    tensor, scale, pad = prepare(image)
    assert tensor.shape == (1, 3, 640, 640) and tensor.dtype == np.float32
    assert scale == (1, 1) and pad == (0, 160)
    assert np.array_equal(tensor[0, :, 200, 100], [30, 20, 10])
    assert np.all(tensor[0, :, 0, 0] == 114)


def test_plate_coordinate_mapping_and_confidence():
    output = np.zeros((1, 8400, 6), np.float32)
    output[0, 0] = [200, 260, 100, 20, .8, .9]
    output[0, 1] = [300, 260, 100, 20, .1, .9]
    region, = decode(output, (320, 640, 3), (1, 1), (0, 160))
    assert (region.x, region.y, region.width, region.height) == (150, 90, 100, 20)
    assert region.category == "license_plate"
    assert region.confidence == pytest.approx(.72)


def test_plate_clips_and_keeps_overlaps():
    output = np.zeros((1, 8400, 6), np.float32)
    output[0, 0] = [5, 20, 30, 20, .9, .9]
    output[0, 1] = [10, 20, 30, 20, .9, .9]
    regions = decode(output, (320, 640, 3), (1, 1), (0, 0))
    assert len(regions) == 2 and regions[0].x == 0 and regions[0].width == 20


@pytest.mark.parametrize("bad", ["shape", "nan", "confidence", "geometry"])
def test_invalid_model_output_stops(bad):
    output = np.zeros((1, 8400, 6), np.float32)
    if bad == "shape":
        output = output[:, :2]
    elif bad == "nan":
        output[0, 0, 0] = np.nan
    elif bad == "confidence":
        output[0, 0, 4] = 1.1
    else:
        output[0, 0] = [20, 20, -2, 10, .9, .9]
    with pytest.raises(ValueError):
        decode(output, (320, 640, 3), (1, 1), (0, 0))


class Stub:
    def __init__(self, regions):
        self.regions = regions

    def detect(self, image):
        return self.regions


def test_surveillance_masks_both_categories_and_preserves_source():
    image = np.full((100, 100, 3), 255, np.uint8)
    result = process_surveillance(image, Stub([Region("face", 10, 10, 20, 20, .9)]),
                                  Stub([Region("license_plate", 60, 70, 20, 10, .9)]))
    assert result.action == "proceed_with_review"
    assert result.face_count == result.plate_candidates == 1
    assert np.all(result.image[10:30, 10:30] == 0)
    assert np.all(result.image[70:80, 60:80] == 0)
    assert np.all(image == 255)


def test_no_detections_withholds():
    image = np.full((100, 100, 3), 255, np.uint8)
    result = process_surveillance(image, Stub([]), Stub([]))
    assert result.image is None and result.action == "withhold_no_detections"


def test_detector_failure_propagates():
    class Broken:
        def detect(self, image):
            raise RuntimeError("test")
    with pytest.raises(RuntimeError):
        process_surveillance(np.zeros((10, 10, 3), np.uint8), Stub([]), Broken())


@pytest.mark.parametrize("shape", [
    [1, 3, 640, 640],
    ["batch", 3, "height", "width"],
    [None, 3, None, None],
])
def test_accept_compatible_onnx_input(shape):
    validate_input(SimpleNamespace(shape=shape, type="tensor(float)"))


@pytest.mark.parametrize("shape,dtype", [
    ([1, 640, 640, 3], "tensor(float)"),
    ([1, 3, 320, 320], "tensor(float)"),
    ([2, 3, 640, 640], "tensor(float)"),
    ([3, 640, 640], "tensor(float)"),
    ([1, 3, 640, 640], "tensor(uint8)"),
])
def test_reject_incompatible_onnx_input(shape, dtype):
    with pytest.raises(ValueError):
        validate_input(SimpleNamespace(shape=shape, type=dtype))


def test_detailed_plate_mapping_and_overlap():
    class Recording:
        def __init__(self):
            self.shapes = []

        def detect(self, image):
            self.shapes.append(image.shape)
            return [Region("license_plate", 10, 20, 30, 10, .9)]

    base = Recording()
    regions = DetailedPlateDetector(base).detect(np.zeros((1080, 1920, 3), np.uint8))
    assert base.shapes == [(1080, 1920, 3)] + [(648, 1152, 3)]*4
    assert [(r.x, r.y) for r in regions] == [(10, 20), (10, 20), (778, 20),
                                             (10, 452), (778, 452)]


def test_small_image_uses_only_full_scan():
    base = Stub([Region("license_plate", 10, 20, 30, 10, .9)])
    assert len(DetailedPlateDetector(base).detect(np.zeros((480, 640, 3), np.uint8))) == 1


def test_detailed_crop_failure_propagates():
    class BrokenCrop:
        def detect(self, image):
            if image.shape[1] < 1920:
                raise RuntimeError("crop error")
            return []
    with pytest.raises(RuntimeError):
        DetailedPlateDetector(BrokenCrop()).detect(np.zeros((1080, 1920, 3), np.uint8))


def test_plate_filter_preserves_candidate_order_and_boundary():
    output = np.zeros((1, 8400, 6), np.float32)
    # An invalid geometry below threshold must not affect selected boxes.
    output[0, 1] = [100, 100, -10, 10, .1, 1]
    output[0, 50] = [100, 100, 20, 10, .25, 1]
    output[0, 8399] = [300, 100, 20, 10, .6, 1]
    regions = decode(output, (320, 640, 3), (1, 1), (0, 0))
    assert [r.x for r in regions] == [90, 290]
    assert regions[0].confidence == .25


@pytest.mark.parametrize("threshold", [float("nan"), 0, 1])
def test_plate_decoder_rejects_invalid_threshold(threshold):
    output = np.zeros((1, 8400, 6), np.float32)
    with pytest.raises(ValueError, match="threshold"):
        decode(output, (320, 640, 3), (1, 1), (0, 0), threshold)
