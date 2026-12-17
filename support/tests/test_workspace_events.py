"""Exercise actual Gradio 6.x event serialization with fictional inputs.

Detectors/camera are fakes; video encoding, raster masking, file postprocessing
and event payloads are real. No hardware, personal media or model downloads.
"""
import asyncio
from pathlib import Path
from time import sleep
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from parda.camera import CameraSession
from parda.live_document import DocumentPreview
from parda.redaction import Region
from support.web import app, services
from gradio.state_holder import SessionState
from support.web.preview import LatestCapture, PreviewPump


def event(demo, name, output_id=None):
    return next(fn for fn in demo.fns.values()
                if fn.name == name and (output_id is None or
                getattr(fn.outputs[0], "elem_id", None) == output_id))


def call(demo, fn, inputs):
    async def run():
        state = SessionState(demo)
        result = await demo.process_api(fn, inputs, state=state)
        events = [result["data"]]
        while result["is_generating"]:
            result = await demo.process_api(fn, inputs, state=state, iterator=result["iterator"])
            if result["is_generating"]:
                events.append(result["data"])
        return events
    return asyncio.run(run())


def file_payload(path):
    return {"path": str(path), "meta": {"_type": "gradio.FileData"}}


class Detector:
    def __init__(self, regions):
        self.regions = regions
    def detect(self, image):
        return list(self.regions)


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    monkeypatch.setattr(services, "FaceDetector", lambda *_: Detector([]))
    monkeypatch.setattr(services, "TextDetector", lambda **_: Detector([Region("phone", 10, 10, 20, 10, .99)]))
    monkeypatch.setattr(services, "RTDETRPlateDetector", lambda: Detector([Region("license_plate", 35, 24, 20, 10, .9)]))
    monkeypatch.setattr(app, "output_path", lambda suffix: tmp_path / ("redacted" + suffix))
    demo = app.build(SimpleNamespace(stop=lambda: None))
    yield demo
    demo.close()


@pytest.mark.parametrize("mode", [app.DOCUMENT, app.SURVEILLANCE])
def test_image_events_deliver_file_and_preview(workspace, tmp_path, mode):
    source = tmp_path / "source.png"
    assert cv2.imwrite(str(source), np.full((48,64,3),200,np.uint8))
    events = call(workspace, event(workspace,"process","image-result"),
                  ["",file_payload(source),mode,"RT-DETR",False,*([True]*7)])
    publish = next(data for data in events if isinstance(data[0], dict) and "path" in data[0])
    assert Path(publish[0]["path"]).is_file()
    assert Path(publish[2]["path"]).is_file()
    result = cv2.imread(publish[0]["path"])
    assert result.min() == 0 and result.max() == 200
    assert np.all(cv2.imread(str(source)) == 200)
    assert any(isinstance(data[1], (list,tuple)) and len(data[1])==2 for data in events)


def test_withheld_image_events_show_reason_without_export(workspace, tmp_path, monkeypatch):
    monkeypatch.setattr(services,"TextDetector",lambda **_:Detector([]))
    source = tmp_path / "source.png"
    assert cv2.imwrite(str(source), np.full((48,64,3),200,np.uint8))
    events = call(workspace, event(workspace,"process","image-result"),
                  ["",file_payload(source),app.DOCUMENT,"RT-DETR",False,*([True]*7)])
    assert events[-1][0] is None and events[-1][2] is None
    assert "Withheld" in events[-1][4] and "number plates" in events[-1][4]
    assert not (tmp_path/"redacted.png").exists()


def synthetic_clip(path):
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),10,(64,48))
    try:
        assert writer.isOpened()
        for _ in range(3):
            writer.write(np.full((48,64,3),210,np.uint8))
    finally:
        writer.release()


@pytest.mark.parametrize("fail_preview", [False, True])
def test_video_events_preserve_export(workspace,tmp_path,monkeypatch,fail_preview):
    source = tmp_path/"source.mp4"
    synthetic_clip(source)
    if fail_preview:
        def fail(*args, **kwargs):
            raise RuntimeError("preview failure")
        monkeypatch.setattr(app,"prepare_video_preview",fail)
    events = call(workspace,event(workspace,"process","video-result"),
                  ["",file_payload(source),"RT-DETR",False,False])
    published = next(data for data in events if isinstance(data[1],dict) and "path" in data[1])
    assert Path(published[1]["path"]).is_file()
    assert "Download ready" in published[3]
    assert events[-1][-1]["interactive"] is True
    assert events[-1][1].get("__type__") == "update"
    if fail_preview:
        assert events[-1][0] is None and "preview unavailable" in events[-1][3]
    else:
        preview = events[-1][0]
        # Gradio caches the temporary H.264 file before the generator closes.
        assert isinstance(preview,dict)
        path = preview.get("path") or preview["video"]["path"]
        cap = cv2.VideoCapture(path)
        try:
            assert cap.isOpened()
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            assert "".join(chr((fourcc >> 8*i) & 255) for i in range(4)).lower() in {"h264","avc1"}
            frames = [cap.read()[1] for _ in range(3)]
            assert not cap.read()[0]
            assert all(frame[27:31,39:50].max() < 25 for frame in frames)
        finally:
            cap.release()


class Device:
    def __init__(self,index):
        self.closed=False
    def isOpened(self): return not self.closed
    def set(self,prop,value): return True
    def read(self):
        sleep(.01)
        return not self.closed,np.full((48,64,3),220,np.uint8)
    def release(self): self.closed=True


class Presenter:
    def clear(self): self.enrolled=False
    def enroll(self,image,*,consent): self.enrolled=consent
    def process(self,image):
        return SimpleNamespace(image=np.zeros_like(image),detected=1,
                               masked=int(not self.enrolled),retained=int(self.enrolled))


class Document:
    def process(self,image):
        return DocumentPreview(np.zeros_like(image),"local_review_only | masked: phone=1")


@pytest.mark.parametrize("mode",["document","presenter"])
def test_camera_start_publishes_first_protected_frame_and_stops(mode):
    camera=CameraSession(Presenter(),lambda i:LatestCapture(i,Device),document=Document())
    pump=PreviewPump(camera)
    demo=app.build(camera,pump)
    target=mode+"-preview"
    try:
        events=call(demo,event(demo,"begin",target),["","0",*([False,*([True]*7)] if mode=="document" else [])])
        assert "Opening camera" in events[0][1]
        assert "/parda/preview/" in events[-1][0]
        assert events[-1][2]["active"] is True
        assert camera.active
        async def frame():
            stream = pump.frames(pump.session)
            chunk = await asyncio.wait_for(anext(stream),2)
            await stream.aclose()
            return chunk
        jpeg = asyncio.run(frame()).split(b"\r\n\r\n",1)[1][:-2]
        assert cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR).max() == 0
        tick=call(demo,event(demo,"tick",target),[])[0]
        assert tick[0].get("__type__") == "update" and "processed FPS" in tick[1]
        if mode=="presenter":
            call(demo,event(demo,"authorize"),[])
            assert camera.presenter.enrolled
            call(demo,event(demo,"revoke"),[])
            assert not camera.presenter.enrolled
        device=camera.capture.device
        task = pump.ticket
        end=call(demo,event(demo,"end",target),[])[0]
        assert task.done.wait(2)
        assert end[2]["active"] is False and not camera.active and device.closed
        assert "data:image" not in end[0]
    finally:
        pump.stop()
        demo.close()


def test_failed_camera_start_and_stale_tick_keep_error_message():
    class Unavailable(Device):
        def isOpened(self): return False

    camera=CameraSession(Presenter(),lambda i:LatestCapture(i,Unavailable),document=Document())
    pump=PreviewPump(camera)
    demo=app.build(camera,pump)
    try:
        events=call(demo,event(demo,"begin","document-preview"),["","0",False,*([True]*7)])
        assert "Camera unavailable" in events[-1][1]
        assert events[-1][2]["active"] is False
        assert not camera.active and "data:image" not in events[-1][0]
        tick=call(demo,event(demo,"tick","document-preview"),[])[0]
        assert tick[1] == {"__type__":"update"} and tick[2]["active"] is False
    finally:
        pump.stop()
        demo.close()


def test_navigation_preserves_capture_and_authorization():
    camera=CameraSession(Presenter(),lambda i:LatestCapture(i,Device),document=Document())
    pump=PreviewPump(camera)
    demo=app.build(camera,pump)
    try:
        call(demo,event(demo,"begin","presenter-preview"),["","0"])
        call(demo,event(demo,"authorize"),[])
        assert camera.presenter.enrolled
        cap=camera.capture.device
        updates=call(demo,event(demo,"navigate"),["Model"])[0]
        assert updates[4]["visible"] is True
        assert len(updates) == 5
        assert not cap.closed and camera.active and camera.presenter.enrolled
        assert demo.task_gate.snapshot()["section"] == "Presenter"
        task = pump.ticket
        demo.task_gate.cancel()
        assert task.done.wait(2)
        assert cap.closed and not camera.active and not camera.presenter.enrolled
    finally:
        pump.stop()
        demo.close()


def test_video_upload_replacement_cancels_inflight_and_allows_new_job(workspace,tmp_path,monkeypatch):
    from threading import Event
    from time import monotonic
    entered, release, timed_out = Event(), Event(), Event()
    source = tmp_path/"old.mp4"
    replacement = tmp_path/"new.mp4"
    synthetic_clip(source)
    synthetic_clip(replacement)
    calls = []
    destination = tmp_path/"redacted.mp4"

    class Slow:
        def detect(self, image):
            calls.append(1)
            if len(calls) == 1:
                entered.set()
                if not release.wait(5):
                    timed_out.set()
                    raise RuntimeError("Test worker timeout")
            return [Region("license_plate",35,24,20,10,.9)]
    monkeypatch.setattr(services,"RTDETRPlateDetector",Slow)
    run = event(workspace,"process","video-result")
    clear = event(workspace,"clear_result","video-result")
    assert run.queue and not clear.queue
    assert not any(run._id in d.get("cancels", []) for d in workspace.config["dependencies"])

    async def exercise():
        state = SessionState(workspace)
        inputs = ["",file_payload(source),"RT-DETR",False,False]
        result = await workspace.process_api(run,inputs,state=state)
        # Advance to the redaction stage, then wait for the detector without
        # advancing the progress generator (which could block on this frame).
        deadline = monotonic()+3
        while not entered.is_set() and monotonic()<deadline:
            result = await workspace.process_api(run,inputs,state=state,iterator=result["iterator"])
            if "Redacting video" in str(result["data"]):
                assert await asyncio.to_thread(entered.wait,2)
                break
        assert entered.is_set() and not timed_out.is_set()
        assert result["is_generating"]
        try:
            nav = await workspace.process_api(event(workspace,"navigate"),["Images"],state=state)
            assert nav["data"][0]["visible"] is True
            active = workspace.task_gate.snapshot()
            assert active["section"] == "Video" and not active["cancelling"]
            image = tmp_path/"other.png"
            cv2.imwrite(str(image),np.full((48,64,3),210,np.uint8))
            blocked = await workspace.process_api(event(workspace,"process","image-result"),
                ["",file_payload(image),app.DOCUMENT,"RT-DETR",False,*([True]*7)],state=state)
            assert "Video is active" in blocked["data"][4]
            assert workspace.task_gate.snapshot()["id"] == active["id"]
            cleared = await workspace.process_api(clear,[],state=state)
            assert cleared["data"][0] is None and cleared["data"][1] is None
            assert cleared["data"][-1]["interactive"] is True
        finally:
            release.set()
        while result["is_generating"]:
            result = await workspace.process_api(run,inputs,state=state,iterator=result["iterator"])
            assert not result["is_generating"], "Cancelled request emitted stale UI"
        assert not timed_out.is_set()
        assert len(calls)==1 and not destination.exists()
        assert not list(tmp_path.glob(".parda-video-*"))

    try:
        asyncio.run(exercise())
    finally:
        release.set()
    events = call(workspace,run,["",file_payload(replacement),"RT-DETR",False,False])
    assert destination.is_file() and events[-1][-1]["interactive"]
    assert len(calls)==4


def test_preview_cancellation_kills_encoder_preserves_verified_source(tmp_path,monkeypatch):
    import subprocess
    from parda.cancellation import Cancellation, ProcessingCancelled
    from parda.video import VideoSummary
    source, preview = tmp_path/"verified.mp4",tmp_path/"preview.mp4"
    synthetic_clip(source)
    before=source.read_bytes()
    token=Cancellation()
    stopped=[]
    class Encoder:
        returncode=None
        def __enter__(self):
            preview.write_bytes(b"partial preview")
            return self
        def __exit__(self,*args):
            assert self.returncode is not None
        def poll(self): return self.returncode
        def wait(self,timeout):
            token.cancel()
            raise subprocess.TimeoutExpired("ffmpeg",timeout)
        def kill(self):
            self.returncode=-9
            stopped.append(True)
    monkeypatch.setattr(services.subprocess,"Popen",lambda *a,**k: Encoder())
    with pytest.raises(ProcessingCancelled):
        services.prepare_video_preview(source,preview,VideoSummary(3,0,0,1,10,64,48,1),
                                       check_cancel=token.check)
    assert stopped and not preview.exists() and source.read_bytes()==before


def test_partial_image_is_visible_but_not_downloadable(workspace,tmp_path,monkeypatch):
    from parda.text import OCRDiagnostics
    text = Detector([Region("phone",10,10,20,10,.99)])
    text.last_diagnostics = OCRDiagnostics(unresolved=1)
    monkeypatch.setattr(services,"TextDetector",lambda **_:text)
    source = tmp_path/"partial.png"
    assert cv2.imwrite(str(source),np.full((100,300,3),200,np.uint8))
    events = call(workspace,event(workspace,"process","image-result"),
                  ["",file_payload(source),app.DOCUMENT,"RT-DETR",False,*([True]*7)])
    partial = events[-1]
    assert Path(partial[0]["path"]).is_file()
    assert partial[2] is None and "download withheld" in partial[4]
    assert not (tmp_path/"redacted.png").exists()
    assert cv2.imread(partial[0]["path"])[12:18,14:24].max() == 0


def test_active_camera_can_be_replaced_by_image(workspace,tmp_path):
    # Actual event handlers, camera worker, and image output. No hardware.
    camera = CameraSession(Presenter(),lambda i:LatestCapture(i,Device),document=Document())
    pump = PreviewPump(camera)
    demo = app.build(camera,pump)
    try:
        call(demo,event(demo,"begin","presenter-preview"),["","0"])
        active = demo.task_gate.snapshot()
        cap = camera.capture.device
        source = tmp_path/"replacement.png"
        assert cv2.imwrite(str(source),np.full((48,64,3),200,np.uint8))
        inputs = [file_payload(source),app.DOCUMENT,"RT-DETR",False,*([True]*7)]
        run = event(demo,"process","image-result")
        denied = call(demo,run,["",*inputs])
        assert "Presenter is active" in denied[0][4] and camera.active
        accepted = call(demo,run,[active["id"],*inputs])
        assert cap.closed and not camera.active
        assert any(isinstance(data[0],dict) and "path" in data[0] for data in accepted)
        assert demo.task_gate.snapshot() is None
    finally:
        pump.stop()
        demo.close()


def test_empty_input_cannot_cancel_other_section(workspace):
    active = workspace.task_gate.claim("Presenter")
    try:
        image = call(workspace,event(workspace,"process","image-result"),
                     [active.id,None,app.DOCUMENT,"RT-DETR",False,*([True]*7)])
        assert "Select an image" in image[0][4]
        video = call(workspace,event(workspace,"process","video-result"),
                     [active.id,None,"RT-DETR",False,False])
        assert "Select an MP4" in video[0][3]
        assert workspace.task_gate.owns(active)
    finally:
        workspace.task_gate.finish(active)


def test_video_finishes_while_model_section_is_open(workspace,tmp_path):
    source = tmp_path/"source.mp4"
    synthetic_clip(source)
    run = event(workspace,"process","video-result")
    async def exercise():
        state = SessionState(workspace)
        inputs = ["",file_payload(source),"RT-DETR",False,False]
        result = await workspace.process_api(run,inputs,state=state)
        active = workspace.task_gate.snapshot()
        assert active["section"] == "Video"
        nav = await workspace.process_api(event(workspace,"navigate"),["Model"],state=state)
        assert nav["data"][-1]["visible"] is True
        assert workspace.task_gate.snapshot()["id"] == active["id"] and not workspace.task_gate.snapshot()["cancelling"]
        published = False
        while result["is_generating"]:
            result = await workspace.process_api(run,inputs,state=state,iterator=result["iterator"])
            data = result["data"]
            published |= isinstance(data[1],dict) and "path" in data[1]
        assert published and workspace.task_gate.snapshot() is None
    asyncio.run(exercise())
