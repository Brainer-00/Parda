"""Parda workspace: images, recorded video and native live camera."""
import base64
import os
from pathlib import Path
from time import monotonic

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ.setdefault("OPENCV_FORCE_DNN_ENGINE", "4")

import cv2
import gradio as gr

from parda.camera import CameraSession
from parda.faces import FaceDetector
from parda.presenter import FaceComparison, PresenterSession
from parda.live_document import LiveDocument
from parda.text import TextDetector
from .services import CATEGORIES, FACE_MODEL, policy_from_switches, image_job, save_image, output_path, video_job
from .metrics import stats, report_html
from .theme import make_theme
from .activity import EMBLEM, activity_text, stream_job
from .preview import LatestCapture, PreviewPump
from .icons import icon

ROOT = Path(__file__).resolve().parent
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


def image_workspace(common):
    title("Images")
    with gr.Row(elem_classes=["parda-workspace"]):
        with gr.Column(scale=3, min_width=320):
            source = gr.Image(type="numpy", image_mode="RGB", sources=["upload"], format="png",
                              label="Original", height=320, buttons=["fullscreen"],
                              elem_classes=["parda-media"])
            compare = gr.ImageSlider(label="Before / after · private review", interactive=False,
                                     format="png", height=380, buttons=["fullscreen"], elem_classes=["parda-media"])
            busy, activity = activity_panel()
            metrics = gr.HTML(IDLE)
            status = gr.Textbox(value="Ready", show_label=False, interactive=False, elem_classes=["parda-status"])
        with gr.Column(scale=1, min_width=240, elem_classes=["parda-panel"]):
            gr.HTML('<div class="parda-section-title">'+icon("scan")+'<h3>Redaction</h3></div>')
            chosen = switches()
            gr.Markdown("Off leaves that category visible.", elem_classes=["parda-muted"])
            gr.HTML('<div class="parda-section-title">'+icon("ann")+'<h3>Self-assessment</h3></div>')
            assess = gr.Checkbox(value=False, label="Risk assessment", container=False, elem_classes=["parda-switch","parda-icon-ann"])
            gr.Markdown("ANN: fictional text-only documents, all categories on.", elem_classes=["parda-muted"])
            run = gr.Button("Process image", variant="primary", elem_classes=["parda-action","parda-btn-scan"])
            reset = gr.Button("Reset", variant="secondary",elem_classes=["parda-btn-reset"])
            download = gr.File(label="Redacted PNG", interactive=False)

    def process(rgb, use_ann, *selected):
        yield None, None, IDLE, "Processing…", gr.Column(visible=True), activity_text("Preparing image"), gr.Button(interactive=False)
        def job(emit):
            captions = {"Preparing image": "Checking input and redaction settings",
                        "Loading detectors": "Initializing neural models",
                        "Detecting faces": "Locating faces and portraits",
                        "Reading document text": "Recognizing sensitive fields",
                        "Applying redaction masks": "Concealing selected regions",
                        "Assessing disclosure risk": "Evaluating ANN and governance rules"}
            result, decision, allowed = image_job(rgb, selected, use_ann,
                                                 stage=lambda name: emit(name, captions.get(name, "")))
            path = None
            if allowed:
                emit("Preparing download", "Encoding redacted PNG")
                path = output_path(".png")
                save_image(result.image, path)
            return result, decision, allowed, path
        try:
            for kind, payload in stream_job(job):
                if kind == "progress":
                    yield gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), activity_text(*payload), gr.skip()
                else:
                    result, decision, allowed, path = payload
            score = ("Outside domain" if decision and decision.score is None else
                     f"{decision.score:.4f}" if decision else "Off")
            info = stats([("Regions masked",sum(result.masked.values())),
                          ("Latency",f"{result.face_ms+result.ocr_ms:.0f} ms"),
                          ("ANN score",score),("Labels kept",result.labels_preserved),
                          ("Full-line masks",result.label_fallbacks)])
            counts = ", ".join(f"{k}: {n}" for k,n in sorted(result.masked.items()))
            if not allowed:
                reason = decision.reason if decision and decision.action=="withhold" else "No selected detections"
                yield None, None, info, "Withheld · " + reason.replace("_"," "), gr.Column(visible=False), "", gr.Button(interactive=True)
                return
            yield (rgb, cv2.cvtColor(result.image, cv2.COLOR_BGR2RGB)), str(path), info, "Review before sharing · " + counts, gr.Column(visible=False), "", gr.Button(interactive=True)
        except Exception as error:
            yield None, None, IDLE, f"Stopped · {type(error).__name__}", gr.Column(visible=False), "", gr.Button(interactive=True)

    outputs = [compare,download,metrics,status,busy,activity,run]
    run.click(process,[source,assess,*chosen],outputs,show_progress="hidden",**common)
    def clear_result():
        return None,None,IDLE,"Ready",gr.Column(visible=False),"",gr.Button(interactive=True)
    for control in [source,assess,*chosen]:
        control.input(clear_result,None,outputs,show_progress="hidden",**common)
    reset.click(lambda: (None,*clear_result(),False,*([True]*len(chosen))),
                None,[source,*outputs,assess,*chosen],**common)


def video_workspace(common):
    title("Video")
    with gr.Row(elem_classes=["parda-workspace"]):
        with gr.Column(scale=3,min_width=320):
            source = gr.File(file_types=[".mp4"],type="filepath",label="Upload MP4 · up to 60 seconds",elem_classes=["parda-media"])
            preview = gr.Video(label="Processed video",interactive=False,height=440,buttons=[],elem_classes=["parda-media"])
            busy, activity = activity_panel()
            metrics = gr.HTML(IDLE)
            status = gr.Textbox(value="Ready",show_label=False,interactive=False,elem_classes=["parda-status"])
        with gr.Column(scale=1,min_width=240,elem_classes=["parda-panel"]):
            gr.HTML('<div class="parda-section-title">'+icon("video")+'<h3>Surveillance</h3></div>')
            detector = gr.Radio(["RT-DETR","YOLOX"],value="RT-DETR",label="Plate detector",elem_classes=["parda-segment"])
            stabilize = gr.Checkbox(value=True,label="Stabilize masks",container=False,elem_classes=["parda-switch","parda-icon-stabilize"])
            review = gr.Checkbox(value=True,label="Continuous review copy",container=False,elem_classes=["parda-switch","parda-icon-review"])
            gr.Markdown("Faces + plates · audio removed. Review copies may contain missed details.",elem_classes=["parda-muted"])
            run = gr.Button("Process video",variant="primary",elem_classes=["parda-action","parda-btn-scan"])
            reset = gr.Button("Reset",elem_classes=["parda-btn-reset"])
            download = gr.File(label="Redacted MP4",interactive=False)

    def process(path, model, track, continuous):
        yield None,None,IDLE,"Processing…",gr.Column(visible=True),activity_text("Preparing video"),gr.Button(interactive=False)
        def job(emit):
            if not path:
                raise ValueError("Select an MP4")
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
                                           stage=lambda name: emit(name,captions.get(name,"")))
            return dest, summary, temporal
        try:
            for kind,payload in stream_job(job):
                if kind == "progress":
                    yield gr.skip(),gr.skip(),gr.skip(),gr.skip(),gr.skip(),activity_text(*payload),gr.skip()
                else:
                    dest,summary,temporal = payload
            info = stats([("Frames",summary.frames),("Face detections",summary.face_detections),
                          ("Plate candidates",summary.plate_candidates),
                          ("Throughput",f"{summary.frames/max(summary.elapsed_seconds,1e-9):.2f} fps"),
                          ("Tracked frames",temporal.propagated_frames if temporal else 0),
                          ("Black frames",summary.withheld_frames)])
            yield None,str(dest),info,"Review the complete clip · audio removed",gr.Column(visible=True),activity_text("Preparing preview","The MP4 download is ready"),gr.skip()
            yield str(dest),gr.skip(),gr.skip(),gr.skip(),gr.Column(visible=False),"",gr.Button(interactive=True)
        except Exception as error:
            yield None,None,IDLE,f"Stopped · {type(error).__name__}",gr.Column(visible=False),"",gr.Button(interactive=True)

    outputs = [preview,download,metrics,status,busy,activity,run]
    run.click(process,[source,detector,stabilize,review],outputs,show_progress="hidden",**common)
    def clear_result():
        return None,None,IDLE,"Ready",gr.Column(visible=False),"",gr.Button(interactive=True)
    source.change(clear_result,None,outputs,show_progress="hidden",**common)
    for control in [detector,stabilize,review]:
        control.input(clear_result,None,outputs,show_progress="hidden",**common)
    reset.click(lambda: (None,*clear_result(),"RT-DETR",True,True),
                None,[source,*outputs,detector,stabilize,review],**common)


def camera_workspace(camera, pump, mode, common):
    title("Live camera" if mode=="document" else "Presenter")
    with gr.Row(elem_classes=["parda-workspace"]):
        with gr.Column(scale=3,min_width=320):
            preview = gr.HTML(EMPTY,elem_classes=["parda-viewfinder"])
            status = gr.Textbox(value="Ready",show_label=False,interactive=False,elem_classes=["parda-status"])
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
    def begin(device,*selection):
        try:
            pump.stop()
            camera.start(int(device),mode=mode)
            if mode=="document":
                camera.document.policy = policy_from_switches(selection)
            pump.resume()
            return '<div class="parda-camera-loading">'+EMBLEM+activity_text("Starting camera","Waiting for first processed frame")+"</div>","Starting…",gr.Timer(value=.08,active=True)
        except Exception as error:
            pump.stop()
            return EMPTY,f"Stopped · {type(error).__name__}",gr.Timer(active=False)
    def tick():
        if camera.mode != mode:
            return EMPTY,"Ready",gr.Timer(active=False)
        sample,error = pump.take()
        if error:
            pump.stop()
            return EMPTY,f"Stopped · {error}",gr.Timer(active=False)
        if not camera.active:
            return EMPTY,"Ready",gr.Timer(active=False)
        if sample is None:
            return gr.skip(),gr.skip(),gr.skip()
        try:
            result,ms,fps = sample
            if mode=="document":
                message = result.status.replace("local_review_only | ","").replace(" | "," · ")
            else:
                message = f"{result.detected} faces · {result.masked} masked · {result.retained} retained"
            return preview_html(result.image),message+f" · {ms:.0f} ms · {fps:.1f} processed FPS",gr.skip()
        except Exception as error:
            pump.stop()
            return EMPTY,f"Stopped · {type(error).__name__}",gr.Timer(active=False)
    def end():
        pump.stop()
        return EMPTY,"Camera stopped",gr.Timer(active=False)
    outputs = [preview,status,timer]
    start.click(begin,[index,*chosen],outputs,**common)
    stop.click(end,None,outputs,**common)
    timer.tick(tick,None,outputs,show_progress="hidden",trigger_mode="once",**common)
    if mode=="presenter":
        def authorize():
            try:
                pump.pause()
                camera.enroll(consent=True)
                return EMPTY,"Presenter enrolled"
            except Exception:
                return EMPTY,"Enrollment failed · face camera alone"
            finally:
                if camera.active:
                    pump.resume()
        def revoke():
            pump.pause()
            camera.clear()
            if camera.active:
                pump.resume()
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
                    image_workspace(common)
                with gr.Column(visible=False,elem_classes=["parda-page"]) as videos:
                    video_workspace(common)
                with gr.Column(visible=False,elem_classes=["parda-page"]) as live:
                    live_outputs = camera_workspace(camera,pump,"document",common)
                with gr.Column(visible=False,elem_classes=["parda-page"]) as presenter:
                    presenter_outputs = camera_workspace(camera,pump,"presenter",common)
                with gr.Column(visible=False,elem_classes=["parda-page"]) as model:
                    title("Model","Document risk assessment")
                    gr.HTML(report_html())
        def navigate(page):
            pump.stop()
            return (*[gr.Column(visible=page==name) for name in PAGES],
                    EMPTY,"Ready",gr.Timer(active=False),EMPTY,"Ready",gr.Timer(active=False))
        nav.change(navigate,nav,[images,videos,live,presenter,model,*live_outputs,*presenter_outputs],
                   show_progress="hidden",**common)
        demo.unload(pump.stop)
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
