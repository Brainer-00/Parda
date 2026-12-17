"""Public authorized clips must remain small, usable and fully decodable."""
from pathlib import Path

import cv2
import pytest

from parda.video import frame_spec, verify_export


@pytest.mark.parametrize("name", ["parking-cctv.mp4", "pakistan-traffic.mp4"])
def test_public_video_fully_decodable(name):
    path = Path("sample_media/video") / name
    assert 0 < path.stat().st_size < 2_000_000
    cap = cv2.VideoCapture(str(path))
    try:
        assert cap.isOpened()
        fps, count, width, height = frame_spec(cap)
    finally:
        cap.release()
    assert (fps, count, width, height) == (15, 120, 960, 540)
    verify_export(path, fps, count, width, height)
