import cv2
import numpy as np
import pytest

from parda.redaction import Region
from parda.temporal import TemporalMasks, move_region
from parda.surveillance import process_surveillance


def frame(x=40, y=40):
    image = np.full((160, 200, 3), 180, np.uint8)
    patch = np.random.default_rng(17).integers(0, 256, (20, 30), np.uint8)
    image[y:y+20, x:x+30] = patch[:, :, None]
    return image


def region(x=40, y=40, category="license_plate"):
    return Region(category, x, y, 30, 20, .1)


def test_propagates_motion_not_old_coordinates():
    t = TemporalMasks()
    t.update(frame(), [region()])
    moved, = t.update(frame(47, 44), [])
    assert (moved.x, moved.y) == (47, 44)
    assert t.propagated_frames == t.propagated_regions == 1


def test_fresh_detection_replaces_track():
    t = TemporalMasks()
    t.update(frame(), [region()])
    new = region(47, 44)
    assert t.update(frame(47, 44), [new]) == [new]
    assert t.propagated_frames == 0


def test_expiry_without_fresh_detection():
    t = TemporalMasks(max_gap=2)
    t.update(frame(), [region()])
    assert t.update(frame(41), [])
    assert t.update(frame(42), [])
    assert not t.update(frame(43), [])


def test_scene_cut_discards_history():
    t = TemporalMasks()
    t.update(frame(), [region()])
    assert not t.update(np.zeros_like(frame()), [])


def test_low_texture_rejects_motion():
    gray = np.full((160, 200), 100, np.uint8)
    assert move_region(gray, gray, region()) is None


def test_ambiguous_match_rejected():
    previous = cv2.cvtColor(frame(), cv2.COLOR_BGR2GRAY)
    current = previous.copy()
    current[40:60, 71:101] = previous[40:60, 40:70]
    r = Region("license_plate", 40, 40, 30, 20, .1)
    # A second patch 31 px away is outside the default search for width 30.
    # Use two competing patches inside the search for this narrower test.
    r = Region("license_plate", 40, 40, 12, 20, .1)
    current = previous.copy()
    current[40:60, 52:64] = previous[40:60, 40:52]
    assert move_region(previous, current, r) is None


def test_invalid_geometry_stops():
    t = TemporalMasks()
    with pytest.raises(ValueError):
        t.update(frame(), [Region("face", 20, 20, -1, 20, .9)])


def test_integration_masks_missing_frame_and_keeps_fresh_counts():
    class Stub:
        def __init__(self, regions):
            self.regions = regions
        def detect(self, image):
            return self.regions
    t = TemporalMasks()
    faces, plates = Stub([]), Stub([region()])
    process_surveillance(frame(), faces, plates, temporal=t)
    plates.regions = []
    image = frame(47, 44)
    result = process_surveillance(image, faces, plates, temporal=t)
    assert result.plate_candidates == 0 and result.action == "proceed_with_review"
    assert not result.image[44:64, 47:77].any()
    assert image[44:64, 47:77].any()


def test_oversized_fresh_region_is_masked_but_not_propagated():
    t = TemporalMasks()
    image = frame()
    large = Region("license_plate", 20, 20, 160, 100, .12)
    assert t.update(image, [large]) == [large]
    assert not t.tracks
    assert not t.update(image, [])


@pytest.mark.parametrize("category", ["face", "license_plate"])
def test_oversized_motion_patch_rejected(category):
    gray = cv2.cvtColor(frame(), cv2.COLOR_BGR2GRAY)
    large = Region(category, 20, 20, 160, 100, .12)
    assert move_region(gray, gray, large) is None
