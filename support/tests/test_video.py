import cv2
import numpy as np
import pytest

from parda.redaction import Region
from parda.surveillance import SurveillanceResult, process_surveillance
from parda.video import export_video, frame_spec


@pytest.fixture
def clip(tmp_path):
    source = tmp_path / "input.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"),
                             10, (64, 48))
    try:
        assert writer.isOpened(), "MP4 codec required for video feasibility"
        for _ in range(3):
            writer.write(np.full((48, 64, 3), 210, np.uint8))
    finally:
        writer.release()
    return source, tmp_path / "output.mp4"


class Stub:
    def __init__(self, regions):
        self.regions = regions

    def detect(self, frame):
        return self.regions


def test_video_processes_all_frames_and_withholds_empty(clip):
    source, output = clip
    before = source.read_bytes()
    seen = []

    def process(frame):
        seen.append(1)
        face = [] if len(seen) == 2 else [Region("face", 5, 5, 16, 16, .9)]
        plate = [] if len(seen) == 2 else [Region("license_plate", 40, 30, 16, 10, .9)]
        return process_surveillance(frame, Stub(face), Stub(plate))

    summary = export_video(source, output, process)
    assert (len(seen), summary.frames, summary.withheld_frames) == (3, 3, 1)
    assert summary.face_detections == summary.plate_candidates == 2
    assert source.read_bytes() == before
    assert not list(output.parent.glob(".parda-video-*"))
    cap = cv2.VideoCapture(str(output))
    try:
        assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(10)
        frames = [cap.read()[1] for _ in range(3)]
        assert not cap.read()[0]
    finally:
        cap.release()
    assert all(frame.shape == (48, 64, 3) for frame in frames)
    for i in (0, 2):
        assert frames[i][8:16, 8:16].max() < 15
        assert frames[i][32:37, 43:52].max() < 15
        assert frames[i][24:27, 25:35].mean() > 150
    assert frames[1].max() < 15


def test_video_failure_discards_partial_export(clip):
    source, output = clip
    calls = []

    def process(frame):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("detector error")
        return SurveillanceResult(None, 0, 0, 0, 0, "withhold_no_detections")

    with pytest.raises(RuntimeError):
        export_video(source, output, process)
    assert not output.exists()
    assert not list(output.parent.glob(".parda-video-*"))


def test_video_rejects_existing_output(clip):
    source, output = clip
    output.write_bytes(b"keep")
    with pytest.raises(ValueError):
        export_video(source, output, lambda frame: None)
    assert output.read_bytes() == b"keep"


def test_video_rejects_raw_alias(clip):
    source, output = clip
    with pytest.raises(ValueError):
        export_video(source, output, lambda frame: SurveillanceResult(
            frame, 1, 0, 0, 0, "proceed_with_review"))
    assert not output.exists()


@pytest.mark.parametrize("fps,count,w,h", [
    (0, 30, 640, 480),
    (30, 1801, 640, 480),
    (30, 30, 641, 480),
    (30, 30, 3840, 2160),
    (10, 610, 640, 480),
])
def test_reject_unsupported_metadata(fps, count, w, h):
    class Capture:
        def get(self, prop):
            return {cv2.CAP_PROP_FPS: fps, cv2.CAP_PROP_FRAME_COUNT: count,
                    cv2.CAP_PROP_FRAME_WIDTH: w, cv2.CAP_PROP_FRAME_HEIGHT: h}[prop]
    with pytest.raises(ValueError):
        frame_spec(Capture())


def test_review_copy_preserves_empty_frames_and_masks_detections(clip):
    source, output = clip
    calls = []

    def process(frame):
        calls.append(1)
        regions = [] if len(calls) == 2 else [Region("face", 20, 24, 15, 15, .9)]
        return process_surveillance(frame, Stub(regions), Stub([]))

    summary = export_video(source, output, process, review_copy=True)
    assert (summary.frames, summary.withheld_frames, summary.empty_review_frames) == (3, 0, 1)
    assert len(calls) == 3
    cap = cv2.VideoCapture(str(output))
    try:
        frames = [cap.read()[1] for _ in range(3)]
    finally:
        cap.release()
    assert frames[1][25:35, 22:32].mean() > 150
    assert frames[0][25:35, 22:32].max() < 15
    assert frames[2][25:35, 22:32].max() < 15
    assert frames[1][:8, :20].mean() < 150  # Local-review label area.


def test_review_copy_still_aborts_on_detector_error(clip):
    source, output = clip
    calls = []

    def process(frame):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("detector error")
        return SurveillanceResult(None, 0, 0, 0, 0, "withhold_no_detections")

    with pytest.raises(RuntimeError):
        export_video(source, output, process, review_copy=True)
    assert not output.exists()
    assert not list(output.parent.glob(".parda-video-*"))


@pytest.mark.parametrize("result", [
    SurveillanceResult(None, 0, 0, 0, 0, "processing_error"),
    SurveillanceResult(None, 1, 0, 0, 0, "withhold_no_detections"),
])
def test_review_copy_rejects_unexpected_withhold(clip, result):
    source, output = clip
    with pytest.raises(ValueError):
        export_video(source, output, lambda frame: result, review_copy=True)
    assert not output.exists()


def test_progress_reports_each_processed_frame(clip):
    source, output = clip
    updates = []
    export_video(source,output,lambda frame: process_surveillance(frame,Stub([]),Stub([])),
                 review_copy=True,progress=lambda done,total:updates.append((done,total)))
    assert updates == [(1,3),(2,3),(3,3)]


@pytest.mark.parametrize("when", ["frames","verification","publish"])
def test_cancel_discards_partial_video(clip, when):
    from parda.cancellation import Cancellation, ProcessingCancelled
    source, output = clip
    token = Cancellation()
    seen = []
    def process(frame):
        seen.append(1)
        if when == "frames" and len(seen) == 2:
            token.cancel()
        return process_surveillance(frame, Stub([]), Stub([]))
    def stage(name):
        if (when == "verification" and name == "Verifying video") or (
                when == "publish" and name == "Preparing download"):
            token.cancel()
    with pytest.raises(ProcessingCancelled):
        export_video(source,output,process,stage=stage,check_cancel=token.check)
    assert not output.exists()
    assert not list(output.parent.glob(".parda-video-*"))
    assert len(seen) == (2 if when == "frames" else 3)
