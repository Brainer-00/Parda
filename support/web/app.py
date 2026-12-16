"""Parda workspace: images, recorded video and native live camera."""
import base64
from contextlib import closing
import os
from pathlib import Path
from time import monotonic
from tempfile import TemporaryDirectory

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ.setdefault("OPENCV_FORCE_DNN_ENGINE", "4")

import cv2
import gradio as gr

from parda.camera import CameraSession
from parda.cancellation import ProcessingCancelled
from parda.faces import FaceDetector
from parda.presenter import FaceComparison, PresenterSession
from parda.live_document import LiveDocument
from parda.text import TextDetector
from parda.value_geometry import UnresolvedFieldError
from .services import (CATEGORIES, FACE_MODEL, policy_from_switches, image_job,
                       surveillance_image_job, save_image, output_path, video_job, prepare_video_preview)
from .metrics import stats, report_html
from .theme import make_theme
from .activity import EMBLEM, JobSlot, activity_text, stream_job
from .preview import LatestCapture, PreviewPump
from .icons import icon

ROOT = Path(__file__).resolve().parent
DOCUMENT = "Documents & portraits"
SURVEILLANCE = "Faces & number plates"
PAGES = ("Images", "Video", "Live camera", "Presenter", "Model")
EMPTY = '<div class="parda-empty"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="3" y="5" width="13" height="14" rx="2"/><path d="m16 10 5-3v10l-5-3"/></svg><span>Camera inactive</span></div>'
IDLE = stats([("Regions", "—"), ("Latency", "—"), ("Assessment", "—")])


def preview_html(image):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 78])
    if not ok:
        raise ValueError("Preview encoding failed")
    encoded = base64.b64encode(data.tobytes()).decode("ascii")
    return '<img class="parda-camera-frame" alt="Local review camera preview" src="data:image/jpeg;base64,' + encoded + '">'


def switches():
    with gr.Column(elem_classes=["parda-switch-list"]):
        return [gr.Checkbox(value=True, label=label, container=False,
                            elem_classes=["parda-switch", "parda-icon-"+key])
                for key, label in CATEGORIES]


def title(name, subtitle=None):
    key = {"Images":"image","Video":"video","Live camera":"camera","Presenter":"presenter","Model":"model"}[name]
    gr.HTML('<div class="parda-page-title">'+icon(key)+'<h2>'+name+'</h2></div>', elem_classes=["parda-heading"])
    if subtitle:
        gr.Markdown(subtitle, elem_classes=["parda-muted"])


def activity_panel():
    with gr.Column(visible=False, elem_classes=["parda-activity"]) as panel:
        gr.HTML(EMBLEM)
        detail = gr.HTML(activity_text("Preparing…"))
    return panel, detail


def job_error(error, media):
    if isinstance(error, UnresolvedFieldError):
        return "Withheld · a selected field label was found but its value could not be localized. Try a clear, straight image."
    if isinstance(error, FileNotFoundError):
        return "Stopped · required file or model is missing. Check setup."
    if isinstance(error, ValueError):
        return f"Stopped · invalid {media}, unsupported size, missing model or unresolved detection."
    return f"Stopped · {type(error).__name__}. Check terminal and retry."


def image_workspace(common):
    slot = JobSlot()
    title("Images")
    with gr.Row(elem_classes=["parda-workspace"]):
        with gr.Column(scale=3, min_width=320):
            source = gr.Image(type="numpy", image_mode="RGB", sources=["upload"], format="png",
                              label="Original", height=320, buttons=["fullscreen"],
                              elem_classes=["parda-media"], elem_id="image-source")
            status = gr.Textbox(value="Ready · select an image and redaction mode",
                                show_label=False, interactive=False, elem_classes=["parda-status"])
            busy, activity = activity_panel()
            result_view = gr.Image(label="Redacted image", interactive=False, type="filepath",
                                   format="png", height=400, buttons=["fullscreen"],
                                   elem_classes=["parda-media", "parda-result"], elem_id="image-result")
            with gr.Accordion("Compare original and redacted · private review", open=False, visible=False) as comparison:
                compare = gr.ImageSlider(label="Before / after", interactive=False,
                                         format="png", height=400, buttons=["fullscreen"],
                                         elem_classes=["parda-media"])
            metrics = gr.HTML(IDLE)
        with gr.Column(scale=1, min_width=240, elem_classes=["parda-panel"]):
            mode = gr.Radio([DOCUMENT, SURVEILLANCE], value=DOCUMENT, label="Image type",
                            elem_classes=["parda-segment"])
            with gr.Column() as document_settings:
                gr.HTML('<div class="parda-section-title">'+icon("scan")+'<h3>Redaction</h3></div>')
                chosen = switches()
                gr.Markdown("Off leaves that category visible.", elem_classes=["parda-muted"])
                gr.HTML('<div class="parda-section-title">'+icon("ann")+'<h3>Self-assessment</h3></div>')
                assess = gr.Checkbox(value=False, label="Risk assessment", container=False, elem_classes=["parda-switch","parda-icon-ann"])
                gr.Markdown("ANN: fictional text-only documents, all categories on.", elem_classes=["parda-muted"])
            with gr.Column(visible=False) as surveillance_settings:
                detector = gr.Radio(["RT-DETR","YOLOX"], value="RT-DETR", label="Plate detector",
                                    elem_classes=["parda-segment"])
                gr.Markdown("Faces and number plates are concealed. No document OCR or ANN in this mode.",
                            elem_classes=["parda-muted"])
            run = gr.Button("Process image", variant="primary", elem_classes=["parda-action","parda-btn-scan"])
            reset = gr.Button("Reset", variant="secondary",elem_classes=["parda-btn-reset"])
            download = gr.File(label="Redacted PNG", interactive=False)

    def process(rgb, kind, model, use_ann, *selected):
        token = slot.begin()
        path, created, published = None, False, False
        try:
            yield None, None, None, IDLE, "Processing…", gr.update(open=False,visible=False), gr.Column(visible=True), activity_text("Preparing image"), gr.Button(interactive=False)
            def job(emit):
                captions = {"Preparing image": "Checking input and redaction settings",
                            "Loading detectors": "Initializing neural models",
                            "Detecting faces": "Locating faces and portraits",
                            "Detecting faces and plates": "Locating sensitive regions",
                            "Reading document text": "Recognizing sensitive fields",
                            "Applying redaction masks": "Concealing selected regions",
                            "Assessing disclosure risk": "Evaluating ANN and governance rules"}
                stage = lambda name: emit(name, captions.get(name, ""))
                if kind == DOCUMENT:
                    result, decision, allowed = image_job(rgb, selected, use_ann, stage=stage)
                    score = ("Outside domain" if decision and decision.score is None else
                             f"{decision.score:.4f}" if decision else "Off")
                    info = stats([("Regions masked",sum(result.masked.values())),
                                  ("Latency",f"{result.face_ms+result.ocr_ms:.0f} ms"),
                                  ("ANN score",score),("Labels kept",result.labels_preserved),
                                  ("Full-line masks",result.label_fallbacks)])
                    counts = ", ".join(f"{k}: {n}" for k,n in sorted(result.masked.items()))
                    reason = decision.reason.replace("_"," ") if decision and decision.action=="withhold" else "No selected detections. For vehicle plates, choose Faces & number plates."
                elif kind == SURVEILLANCE:
                    result = surveillance_image_job(rgb, model, stage=stage)
                    allowed = result.image is not None
                    info = stats([("Faces",result.face_count),("Plate candidates",result.plate_candidates),
                                  ("Latency",f"{result.face_ms+result.plate_ms:.0f} ms")])
                    counts = f"{result.face_count} faces · {result.plate_candidates} plate candidates"
                    reason = "No faces or plates detected. Review the original; no export was created."
                else:
                    raise ValueError("Invalid image type")
                nonlocal path, created
                if allowed:
                    emit("Preparing download", "Encoding redacted PNG")
                    path = output_path(".png")
                    save_image(result.image, path)
                    created = True
                    token.check()
                return path, info, counts, reason
            with closing(stream_job(job, token)) as stream:
                for event, payload in stream:
                    token.check()
                    if event == "progress":
                        yield gr.skip(),gr.skip(),gr.skip(),gr.skip(),gr.skip(),gr.skip(),gr.skip(),activity_text(*payload),gr.skip()
                    else:
                        path, info, counts, reason = payload
            token.check()
            if path is None:
                yield None,None,None,info,"Withheld · "+reason,gr.update(visible=False),gr.Column(visible=False),"",gr.Button(interactive=True)
                return
            published = True
            yield str(path),None,str(path),info,"Review before sharing · "+counts,gr.update(visible=False),gr.Column(visible=False),"",gr.Button(interactive=True)
            token.check()
            yield gr.skip(),(rgb,str(path)),gr.skip(),gr.skip(),gr.skip(),gr.update(visible=True,open=False),gr.skip(),gr.skip(),gr.skip()
        except ProcessingCancelled:
            return
        except Exception as error:
            if not token.cancelled:
                yield None,None,None,IDLE,job_error(error, "image"),gr.update(visible=False),gr.Column(visible=False),"",gr.Button(interactive=True)
        finally:
            token.cancel()
            slot.finish(token)
            if created and not published:
                path.unlink(missing_ok=True)

    outputs = [result_view,compare,download,metrics,status,comparison,busy,activity,run]
    run_event = run.click(process,[source,mode,detector,assess,*chosen],outputs,
                          show_progress="hidden",trigger_mode="multiple",**common)
    immediate = dict(queue=False, show_progress="hidden", cancels=[run_event])
    def clear_result():
        slot.cancel()
        return None,None,None,IDLE,"Ready",gr.update(visible=False,open=False),gr.Column(visible=False),"",gr.Button(interactive=True)
    for control in [source,detector,assess,*chosen]:
        control.input(clear_result,None,outputs,**immediate)
    def change_mode(kind):
        return (*clear_result(),gr.Column(visible=kind==DOCUMENT),gr.Column(visible=kind==SURVEILLANCE))
    mode.input(change_mode,mode,[*outputs,document_settings,surveillance_settings],**immediate)
    reset.click(lambda: (None,*clear_result(),DOCUMENT,"RT-DETR",False,*([True]*len(chosen)),
                         gr.Column(visible=True),gr.Column(visible=False)),
                None,[source,*outputs,mode,detector,assess,*chosen,document_settings,surveillance_settings],**immediate)
    return slot, outputs, clear_result, run_event


def video_workspace(common):
    slot = JobSlot()
    title("Video")
    with gr.Row(elem_classes=["parda-workspace"]):
        with gr.Column(scale=3,min_width=320):
            source = gr.File(file_types=[".mp4"],type="filepath",label="Upload MP4 · up to 60 seconds",elem_classes=["parda-media"])
            status = gr.Textbox(value="Ready · upload an MP4",show_label=False,interactive=False,elem_classes=["parda-status"])
            busy, activity = activity_panel()
            preview = gr.Video(label="Processed video",interactive=False,height=440,buttons=[],
                               elem_classes=["parda-media","parda-result"],elem_id="video-result")
            metrics = gr.HTML(IDLE)
        with gr.Column(scale=1,min_width=240,elem_classes=["parda-panel"]):
            gr.HTML('<div class="parda-section-title">'+icon("video")+'<h3>Surveillance</h3></div>')
            detector = gr.Radio(["RT-DETR","YOLOX"],value="RT-DETR",label="Plate detector",elem_classes=["parda-segment"])
            stabilize = gr.Checkbox(value=True,label="Stabilize masks",container=False,elem_classes=["parda-switch","parda-icon-stabilize"])
            review = gr.Checkbox(value=True,label="Continuous review copy",container=False,elem_classes=["parda-switch","parda-icon-review"])
            gr.Markdown("Faces + plates · audio removed. Review copies may contain missed details.",elem_classes=["parda-muted"])
            run = gr.Button("Process video",variant="primary",elem_classes=["parda-action","parda-btn-scan"])
            cancel = gr.Button("Cancel processing", variant="stop", elem_classes=["parda-btn-stop"])
            reset = gr.Button("Reset",elem_classes=["parda-btn-reset"])
            download = gr.File(label="Redacted MP4",interactive=False)

    def process(path, model, track, continuous):
        token = slot.begin()
        dest, created, published = None, False, False
        try:
            yield None,None,IDLE,"Processing…",gr.Column(visible=True),activity_text("Preparing video"),gr.Button(interactive=False)
            def job(emit):
                if not path:
                    raise ValueError("Select an MP4")
                nonlocal dest, created
                dest = output_path(".mp4")
                last = 0.
                def update(done,total):
                    nonlocal last
                    now = monotonic()
                    if done == 1 or done == total or now-last >= .35:
                        emit("Redacting video",f"Frame {done:,} of {total:,}",done/total)
                        last = now
                captions = {"Loading detectors": "Initializing face and plate models",
                            "Redacting video": "Processing each frame",
                            "Verifying video": "Checking the complete encoded clip",
                            "Preparing download": "Publishing verified file structure"}
                summary, temporal = video_job(path,dest,model,track,continuous,update,
                                               stage=lambda name: emit(name,captions.get(name,"")),
                                               check_cancel=token.check)
                created = True
                return dest, summary, temporal
            with closing(stream_job(job, token)) as stream:
                for kind,payload in stream:
                    token.check()
                    if kind == "progress":
                        yield gr.skip(),gr.skip(),gr.skip(),gr.skip(),gr.skip(),activity_text(*payload),gr.skip()
                    else:
                        dest,summary,temporal = payload
            token.check()
            info = stats([("Frames",summary.frames),("Face detections",summary.face_detections),
                          ("Plate candidates",summary.plate_candidates),
                          ("Throughput",f"{summary.frames/max(summary.elapsed_seconds,1e-9):.2f} fps"),
                          ("Tracked frames",temporal.propagated_frames if temporal else 0),
                          ("Black frames",summary.withheld_frames)])
            # Publish only the verified export; preview failure cannot clear it.
            published = True
            yield None,str(dest),info,"Download ready · preparing playback",gr.Column(visible=True),activity_text("Preparing preview","Encoding browser-compatible playback"),gr.skip()
            with TemporaryDirectory(prefix="parda-preview-") as folder:
                try:
                    token.check()
                    playable = prepare_video_preview(dest,Path(folder)/"preview.mp4",summary,check_cancel=token.check)
                except ProcessingCancelled:
                    return
                except Exception as error:
                    if not token.cancelled:
                        yield None,gr.skip(),gr.skip(),f"Download ready · preview unavailable ({type(error).__name__}). Open the MP4 locally.",gr.Column(visible=False),"",gr.Button(interactive=True)
                    return
                token.check()
                yield str(playable),gr.skip(),gr.skip(),"Review the complete clip · audio removed",gr.Column(visible=False),"",gr.Button(interactive=True)
        except ProcessingCancelled:
            return
        except Exception as error:
            if not token.cancelled:
                yield None,None,IDLE,job_error(error,"video"),gr.Column(visible=False),"",gr.Button(interactive=True)
        finally:
            token.cancel()
            slot.finish(token)
            if created and not published:
                dest.unlink(missing_ok=True)

    outputs = [preview,download,metrics,status,busy,activity,run]
    run_event = run.click(process,[source,detector,stabilize,review],outputs,
                          show_progress="hidden",trigger_mode="multiple",**common)
    immediate = dict(queue=False,show_progress="hidden",cancels=[run_event])
    def clear_result(message="Ready"):
        slot.cancel()
        return None,None,IDLE,message,gr.Column(visible=False),"",gr.Button(interactive=True)
    source.upload(clear_result,None,outputs,**immediate)
    source.clear(clear_result,None,outputs,**immediate)
    for control in [detector,stabilize,review]:
        control.input(clear_result,None,outputs,**immediate)
    cancel.click(lambda: clear_result("Cancelled · ready to retry"),None,outputs,**immediate)
    reset.click(lambda: (None,*clear_result(),"RT-DETR",True,True),
                None,[source,*outputs,detector,stabilize,review],**immediate)
    return slot, outputs, clear_result, run_event


def camera_workspace(camera, pump, mode, common):
    title("Live camera" if mode=="document" else "Presenter")
    with gr.Row(elem_classes=["parda-workspace"]):
        with gr.Column(scale=3,min_width=320):
            status = gr.Textbox(value="Ready",show_label=False,interactive=False,elem_classes=["parda-status"])
            preview = gr.HTML(EMPTY,elem_classes=["parda-viewfinder"],elem_id=f"{mode}-preview")
        with gr.Column(scale=1,min_width=240,elem_classes=["parda-panel"]):
            gr.HTML('<div class="parda-section-title">'+icon("camera")+'<h3>Camera</h3></div>')
            index = gr.Dropdown(["0","1","2"],value="0",label="Device")
            if mode=="document":
                gr.HTML('<div class="parda-section-title">'+icon("scan")+'<h3>Redaction</h3></div>')
                chosen = switches()
                gr.Markdown("Off = visible. Start applies changes.",elem_classes=["parda-muted"])
            else:
                chosen = []
            start = gr.Button("Start camera",variant="primary",elem_classes=["parda-action","parda-btn-play"])
            if mode=="presenter":
                enroll = gr.Button("Enroll me",elem_classes=["parda-btn-presenter"])
                clear = gr.Button("Clear enrollment",elem_classes=["parda-btn-reset"])
                gr.Markdown("Enroll yourself while alone to allow your face to remain visible.",elem_classes=["parda-muted"])
            stop = gr.Button("Stop camera",variant="stop",elem_classes=["parda-btn-stop"])
            gr.Markdown("Review only · missed details may be visible.",elem_classes=["parda-muted"])
    timer = gr.Timer(.08,active=False)
    def failure(error):
        if error == "CameraUnavailableError":
            return "Camera unavailable · close Camera/Teams/Zoom, check Windows camera permissions or try another device."
        if error == "CameraFrameError":
            return "Camera stopped · no valid frame received. Reconnect or try another device."
        return f"Camera stopped · {error}. Check terminal and retry."

    def render_sample(sample):
        result,ms,fps = sample
        if mode=="document":
            message = result.status.replace("local_review_only | ","").replace(" | "," · ")
        else:
            message = f"{result.detected} faces · {result.masked} masked · {result.retained} retained"
            if not result.detected:
                message += " · no face detected; preview withheld"
        return preview_html(result.image),message+f" · {ms:.0f} ms · {fps:.1f} processed FPS"

    def begin(device,*selection):
        yield '<div class="parda-camera-loading">'+EMBLEM+activity_text("Starting camera","Waiting for first protected frame")+"</div>","Opening camera…",gr.update(value=.08,active=False)
        try:
            policy = policy_from_switches(selection) if mode=="document" else None
            pump.start(int(device),mode=mode,policy=policy)
            sample,error = pump.take(wait=3)
            if error:
                pump.stop()
                yield EMPTY,failure(error),gr.update(value=.08,active=False)
            elif sample is not None and camera.active:
                image,message = render_sample(sample)
                yield image,message,gr.update(value=.08,active=True)
            elif camera.active:
                yield gr.skip(),"Camera open · processing first frame",gr.update(value=.08,active=True)
            else:
                yield EMPTY,"Camera stopped",gr.update(value=.08,active=False)
        except Exception as error:
            pump.stop()
            yield EMPTY,failure(type(error).__name__),gr.update(value=.08,active=False)

    def tick():
        if camera.mode != mode:
            return gr.skip(),gr.skip(),gr.update(value=.08,active=False)
        sample,error = pump.take()
        if error:
            pump.stop()
            return EMPTY,failure(error),gr.update(value=.08,active=False)
        if not camera.active:
            # A queued tick must not erase a useful failure/stop message.
            return gr.skip(),gr.skip(),gr.update(value=.08,active=False)
        if sample is None:
            return gr.skip(),gr.skip(),gr.skip()
        try:
            image,message = render_sample(sample)
            return image,message,gr.skip()
        except Exception as error:
            pump.stop()
            return EMPTY,failure(type(error).__name__),gr.update(value=.08,active=False)
    def end():
        pump.stop()
        return EMPTY,"Camera stopped",gr.update(value=.08,active=False)
    outputs = [preview,status,timer]
    start.click(begin,[index,*chosen],outputs,show_progress="hidden",**common)
    stop.click(end,None,outputs,**common)
    timer.tick(tick,None,outputs,show_progress="hidden",trigger_mode="once",**common)
    if mode=="presenter":
        def authorize():
            try:
                pump.change_enrollment(True)
                return EMPTY,"Presenter enrolled"
            except Exception:
                return EMPTY,"Enrollment failed · start camera and face it alone"
        def revoke():
            pump.change_enrollment(False)
            return EMPTY,"Enrollment cleared"
        enroll.click(authorize,None,[preview,status],**common)
        clear.click(revoke,None,[preview,status],**common)
    return outputs


def build(camera, pump=None):
    pump = pump if pump is not None else PreviewPump(camera)
    common = dict(concurrency_id="workspace",concurrency_limit=1)
    with gr.Blocks(title="Parda",analytics_enabled=False,fill_width=True,delete_cache=(3600,3600)) as demo:
        with gr.Row(elem_id="parda-shell"):
            with gr.Column(scale=0,min_width=194,elem_id="parda-sidebar"):
                mark = (ROOT/"assets/parda-mark.svg").read_text(encoding="utf-8")
                gr.HTML('<div class="parda-brand">'+mark+'<span>parda<b>.</b></span></div>')
                nav = gr.Radio(list(PAGES),value="Images",show_label=False,elem_id="parda-nav",container=False)
            with gr.Column(scale=1,min_width=340,elem_id="parda-main"):
                with gr.Column(elem_classes=["parda-page"]) as images:
                    image_job_ui = image_workspace(common)
                with gr.Column(visible=False,elem_classes=["parda-page"]) as videos:
                    video_job_ui = video_workspace(common)
                with gr.Column(visible=False,elem_classes=["parda-page"]) as live:
                    live_outputs = camera_workspace(camera,pump,"document",common)
                with gr.Column(visible=False,elem_classes=["parda-page"]) as presenter:
                    presenter_outputs = camera_workspace(camera,pump,"presenter",common)
                with gr.Column(visible=False,elem_classes=["parda-page"]) as model:
                    title("Model","Document risk assessment")
                    gr.HTML(report_html())
        def cancel_media():
            media = []
            for slot, outputs, clear, _ in (image_job_ui, video_job_ui):
                media.extend(clear() if slot.cancel() else [gr.skip()]*len(outputs))
            return media

        def navigate(page):
            pump.stop()
            return (*[gr.Column(visible=page==name) for name in PAGES],
                    EMPTY,"Ready",gr.update(value=.08,active=False),EMPTY,"Ready",gr.update(value=.08,active=False))

        # Cancellation bypasses the long-running inference queue. Actual page
        # switching stays serialized with camera start/stop to prevent a hidden
        # camera reopening after navigation.
        nav.input(cancel_media,None,[*image_job_ui[1],*video_job_ui[1]],
                  show_progress="hidden",queue=False,
                  cancels=[image_job_ui[3],video_job_ui[3]]).then(
                      navigate,nav,[images,videos,live,presenter,model,*live_outputs,*presenter_outputs],
                      show_progress="hidden",**common)
        def unload():
            image_job_ui[0].cancel()
            video_job_ui[0].cancel()
            pump.stop()
        demo.unload(unload)
    return demo


def main():
    presenter = PresenterSession(FaceDetector(FACE_MODEL),FaceComparison())
    capture_factory = cv2.VideoCapture if os.environ.get('PARDA_LEGACY_CAMERA') == '1' else LatestCapture
    camera = CameraSession(presenter,capture_factory=capture_factory,document=LiveDocument(presenter.faces,TextDetector(allow_unresolved=True)))
    pump = PreviewPump(camera)
    demo = build(camera,pump)
    try:
        demo.queue().launch(server_name="127.0.0.1",server_port=7860,share=False,inbrowser=True,
                            theme=make_theme(),css=(ROOT/"static/ui.css").read_text(encoding="utf-8"),
                            js=(ROOT/"static/ui.js").read_text(encoding="utf-8"),
                            favicon_path=str(ROOT/"assets/parda-mark.svg"),footer_links=[],max_file_size="150mb")
    finally:
        pump.stop()


if __name__ == "__main__":
    main()
