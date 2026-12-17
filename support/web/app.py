"""Parda workspace: images, recorded video and native live camera."""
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
from .activity import EMBLEM, activity_text, stream_job
from .tasks import TaskCoordinator, BusyTask
from .preview import LatestCapture, PreviewPump
from .icons import icon

ROOT = Path(__file__).resolve().parent
DOCUMENT = "Documents & portraits"
SURVEILLANCE = "Faces & number plates"
PAGES = ("Images", "Video", "Live camera", "Presenter", "Model")
EMPTY = '<div class="parda-empty"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="3" y="5" width="13" height="14" rx="2"/><path d="m16 10 5-3v10l-5-3"/></svg><span>Camera inactive</span></div>'
IDLE = stats([("Regions", "—"), ("Latency", "—"), ("Assessment", "—")])


def preview_html(pump):
    return (f'<img class="parda-camera-frame" alt="Local review camera preview" '
            f'src="/parda/preview/{pump.session}">')


def start_js(section):
    # A fresh server snapshot identifies the exact task being confirmed.
    # The backend checks the ID again to avoid cancelling a different task.
    validate = "if (!args[0]) return ['', ...args];" if section in {"Images", "Video"} else ""
    return """async (approval, ...args) => {
      """+validate+"""
      try {
        const response = await fetch('/parda/task', {cache:'no-store'});
        if (!response.ok) throw new Error('task status');
        const task = await response.json();
        if (!task) return ['', ...args];
        const yes = window.confirm(task.section + ' is ' +
          (task.cancelling ? 'stopping' : 'currently running') + ' · ' + task.stage +
          '. Cancel it and start """+section+""" instead?');
        return [yes ? task.id : 'declined', ...args];
      } catch { return ['unavailable', ...args]; }
    }"""


def review_image(image):
    """Watermarked partial preview; never supplied as a download."""
    display = image.copy()
    h,w = display.shape[:2]
    scale = max(.35, min(1.25,w/680))
    label = "LOCAL REVIEW - INCOMPLETE"
    (tw,th), baseline = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,scale,1)
    cv2.rectangle(display,(0,max(0,h-th-baseline-12)),(w,h),(20,20,20),-1)
    cv2.putText(display,label,(max(0,(w-tw)//2),max(th,h-baseline-5)),
                cv2.FONT_HERSHEY_SIMPLEX,scale,(255,255,255),1,cv2.LINE_AA)
    return cv2.cvtColor(display,cv2.COLOR_BGR2RGB)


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


def image_workspace(gate, approval):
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

    def process(confirmed, rgb, kind, model, use_ann, *selected):
        if rgb is None:
            yield gr.skip(),gr.skip(),gr.skip(),gr.skip(),"Select an image first.",gr.skip(),gr.skip(),gr.skip(),gr.skip()
            return
        try:
            token = gate.claim("Images", confirmed)
        except ProcessingCancelled:
            return
        except BusyTask as error:
            yield gr.skip(),gr.skip(),gr.skip(),gr.skip(),str(error),gr.skip(),gr.skip(),gr.skip(),gr.skip()
            return
        path, created, published = None, False, False
        try:
            yield None, None, None, IDLE, "Processing…", gr.update(open=False,visible=False), gr.Column(visible=True), activity_text("Preparing image"), gr.Button(interactive=False)
            token.wait()
            def job(emit):
                captions = {"Preparing image": "Checking input and redaction settings",
                            "Loading detectors": "Initializing neural models",
                            "Detecting faces": "Locating faces and portraits",
                            "Detecting faces and plates": "Locating sensitive regions",
                            "Reading document text": "Recognizing sensitive fields",
                            "Applying redaction masks": "Concealing selected regions",
                            "Assessing disclosure risk": "Evaluating ANN and governance rules"}
                stage = lambda name: emit(name, captions.get(name, ""))
                partial = None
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
                    unresolved = result.ocr_diagnostics.unresolved if result.ocr_diagnostics else 0
                    if unresolved:
                        reason = f"{unresolved} selected label(s) have no localized value. Try a clear, straight image."
                        if result.masked and not use_ann:
                            partial = review_image(result.image)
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
                return path, info, counts, reason, partial
            with closing(stream_job(job, token)) as stream:
                for event, payload in stream:
                    token.check()
                    if event == "progress":
                        token.stage = " · ".join(str(x) for x in payload[:2] if x)
                        yield gr.skip(),gr.skip(),gr.skip(),gr.skip(),gr.skip(),gr.skip(),gr.skip(),activity_text(*payload),gr.skip()
                    else:
                        path, info, counts, reason, partial = payload
            token.check()
            if path is None:
                yield partial,None,None,info,("Review only · download withheld · " if partial is not None else "Withheld · ")+reason,gr.update(visible=False),gr.Column(visible=False),"",gr.Button(interactive=True)
                return
            published = True
            yield str(path),None,str(path),info,"Review before sharing · "+counts,gr.update(visible=False),gr.Column(visible=False),"",gr.Button(interactive=True)
            token.check()
            yield gr.skip(),(rgb,str(path)),gr.skip(),gr.skip(),gr.skip(),gr.update(visible=True,open=False),gr.skip(),gr.skip(),gr.skip()
        except ProcessingCancelled:
            if not token.silent:
                yield None,None,None,IDLE,"Cancelled · ready to retry",gr.update(visible=False),gr.Column(visible=False),"",gr.Button(interactive=True)
            return
        except Exception as error:
            if not token.silent:
                message = "Cancelled · ready to retry" if token.cancelled else job_error(error, "image")
                yield None,None,None,IDLE,message,gr.update(visible=False),gr.Column(visible=False),"",gr.Button(interactive=True)
        finally:
            token.cancel()
            try:
                if created and not published:
                    path.unlink(missing_ok=True)
            finally:
                gate.finish(token)

    outputs = [result_view,compare,download,metrics,status,comparison,busy,activity,run]
    run.click(process,[approval,source,mode,detector,assess,*chosen],outputs,
                          js=start_js("Images"),show_progress="hidden",trigger_mode="multiple",concurrency_limit=1)
    immediate = dict(queue=False, show_progress="hidden")
    def clear_result():
        gate.cancel("Images",silent=True)
        return None,None,None,IDLE,"Ready",gr.update(visible=False,open=False),gr.Column(visible=False),"",gr.Button(interactive=True)
    for control in [source,detector,assess,*chosen]:
        control.input(clear_result,None,outputs,**immediate)
    def change_mode(kind):
        return (*clear_result(),gr.Column(visible=kind==DOCUMENT),gr.Column(visible=kind==SURVEILLANCE))
    mode.input(change_mode,mode,[*outputs,document_settings,surveillance_settings],**immediate)
    reset.click(lambda: (None,*clear_result(),DOCUMENT,"RT-DETR",False,*([True]*len(chosen)),
                         gr.Column(visible=True),gr.Column(visible=False)),
                None,[source,*outputs,mode,detector,assess,*chosen,document_settings,surveillance_settings],**immediate)
    return outputs


def video_workspace(gate, approval):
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

    def process(confirmed, path, model, track, continuous):
        if not path:
            yield gr.skip(),gr.skip(),gr.skip(),"Select an MP4 first.",gr.skip(),gr.skip(),gr.skip()
            return
        try:
            token = gate.claim("Video", confirmed)
        except ProcessingCancelled:
            return
        except BusyTask as error:
            yield gr.skip(),gr.skip(),gr.skip(),str(error),gr.skip(),gr.skip(),gr.skip()
            return
        dest, created, published = None, False, False
        try:
            yield None,None,IDLE,"Processing…",gr.Column(visible=True),activity_text("Preparing video"),gr.Button(interactive=False)
            token.wait()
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
                        token.stage = " · ".join(str(x) for x in payload[:2] if x)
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
            token.stage = "Preparing browser playback"
            published = True
            yield None,str(dest),info,"Download ready · preparing playback",gr.Column(visible=True),activity_text("Preparing preview","Encoding browser-compatible playback"),gr.skip()
            with TemporaryDirectory(prefix="parda-preview-") as folder:
                try:
                    token.check()
                    playable = prepare_video_preview(dest,Path(folder)/"preview.mp4",summary,check_cancel=token.check)
                except ProcessingCancelled:
                    raise
                except Exception as error:
                    if not token.cancelled:
                        yield None,gr.skip(),gr.skip(),f"Download ready · preview unavailable ({type(error).__name__}). Open the MP4 locally.",gr.Column(visible=False),"",gr.Button(interactive=True)
                    return
                token.check()
                yield str(playable),gr.skip(),gr.skip(),"Review the complete clip · audio removed",gr.Column(visible=False),"",gr.Button(interactive=True)
        except ProcessingCancelled:
            if not token.silent:
                yield gr.skip(),gr.skip(),gr.skip(),"Cancelled · ready to retry",gr.Column(visible=False),"",gr.Button(interactive=True)
            return
        except Exception as error:
            if not token.silent:
                message = "Cancelled · ready to retry" if token.cancelled else job_error(error,"video")
                yield gr.skip() if published else None,gr.skip() if published else None,gr.skip() if published else IDLE,message,gr.Column(visible=False),"",gr.Button(interactive=True)
        finally:
            token.cancel()
            try:
                if created and not published:
                    dest.unlink(missing_ok=True)
            finally:
                gate.finish(token)

    outputs = [preview,download,metrics,status,busy,activity,run]
    run.click(process,[approval,source,detector,stabilize,review],outputs,
                          js=start_js("Video"),show_progress="hidden",trigger_mode="multiple",concurrency_limit=1)
    immediate = dict(queue=False,show_progress="hidden")
    def clear_result(message="Ready"):
        gate.cancel("Video",silent=True)
        return None,None,IDLE,message,gr.Column(visible=False),"",gr.Button(interactive=True)
    source.upload(clear_result,None,outputs,**immediate)
    source.clear(clear_result,None,outputs,**immediate)
    for control in [detector,stabilize,review]:
        control.input(clear_result,None,outputs,**immediate)
    cancel.click(lambda: clear_result("Cancelled · ready to retry"),None,outputs,**immediate)
    reset.click(lambda: (None,*clear_result(),"RT-DETR",True,True),
                None,[source,*outputs,detector,stabilize,review],**immediate)
    return outputs


def camera_workspace(camera, pump, mode, gate, approval):
    section = "Live camera" if mode == "document" else "Presenter"
    token = None
    session = None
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
                fast = gr.Checkbox(value=False,label="Faster preview · conceal all detected text",container=False)
                chosen = switches()
                gr.Markdown("Detailed mode uses category switches. Faster mode masks all detected text, including labels. Start applies changes.",elem_classes=["parda-muted"])
                fast.input(lambda enabled: [gr.Checkbox(interactive=not enabled) for _ in chosen[1:]],
                           fast,chosen[1:],queue=False,show_progress="hidden")
            else:
                chosen = []
            start = gr.Button("Start camera",variant="primary",elem_classes=["parda-action","parda-btn-play"])
            if mode=="presenter":
                enroll = gr.Button("Enroll me",elem_classes=["parda-btn-presenter"])
                clear = gr.Button("Clear enrollment",elem_classes=["parda-btn-reset"])
                gr.Markdown("Enroll yourself while alone to allow your face to remain visible.",elem_classes=["parda-muted"])
            stop = gr.Button("Stop camera",variant="stop",elem_classes=["parda-btn-stop"])
            gr.Markdown("Review only · missed details may be visible.",elem_classes=["parda-muted"])
    timer = gr.Timer(.5,active=False)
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
        return message+f" · {ms:.0f} ms · {fps:.1f} processed FPS"

    def begin(confirmed,device,*selection):
        nonlocal token, session
        try:
            owner = gate.claim(section, confirmed)
        except ProcessingCancelled:
            return
        except BusyTask as error:
            yield gr.skip(),str(error),gr.skip()
            return
        token, session = owner, None
        handed_off = False
        try:
            yield '<div class="parda-camera-loading">'+EMBLEM+activity_text("Starting camera","Waiting for first processed frame")+"</div>","Opening camera…",gr.update(active=False)
            owner.wait()
            owner.stage = "Opening camera"
            fast_text = bool(selection[0]) if mode=="document" else False
            policy = policy_from_switches(selection[1:]) if mode=="document" else None
            session = pump.start(int(device),mode=mode,policy=policy,fast_text=fast_text,
                                 ticket=owner,finished=gate.finish)
            handed_off = True
            owner.check()
            owner.stage = "Processed camera preview"
            yield preview_html(pump),"Camera open · waiting for processed frame",gr.update(active=True)
        except ProcessingCancelled:
            if not owner.silent:
                yield EMPTY,"Camera cancelled",gr.update(active=False)
        except Exception as error:
            if not owner.silent:
                yield EMPTY,failure(type(error).__name__),gr.update(active=False)
        finally:
            if not handed_off:
                gate.finish(owner)
                if token is owner:
                    token,session = None,None

    def tick():
        if session is None:
            return gr.skip(),gr.skip(),gr.update(active=False)
        sample,error,running = pump.snapshot(session)
        if not running:
            return EMPTY,failure(error) if error else "Camera stopped",gr.update(active=False)
        if sample is None:
            return gr.skip(),gr.skip(),gr.skip()
        return gr.skip(),render_sample(sample),gr.skip()

    def end():
        nonlocal session
        gate.cancel(section,silent=True)
        session = None
        return EMPTY,"Camera stopped",gr.update(active=False)

    outputs = [preview,status,timer]
    start.click(begin,[approval,index,*([fast,*chosen] if mode=="document" else [])],outputs,
                js=start_js(section),show_progress="hidden",concurrency_limit=1,trigger_mode="multiple")
    stop.click(end,None,outputs,queue=False,show_progress="hidden")
    timer.tick(tick,None,outputs,show_progress="hidden",trigger_mode="once",queue=False)
    if mode=="presenter":
        def change(enroll):
            nonlocal session
            with pump.lifecycle:
                if token is None or not gate.owns(token):
                    return EMPTY,"Start Presenter first"
                try:
                    pump.change_enrollment(enroll,session=session)
                    session = pump.session
                    return preview_html(pump),"Presenter enrolled" if enroll else "Enrollment cleared"
                except Exception:
                    session = pump.session
                    return (preview_html(pump) if gate.owns(token) and camera.active else EMPTY,
                            "Enrollment change failed · face the camera alone")
        def authorize():
            return change(True)
        def revoke():
            return change(False)
        enroll.click(authorize,None,[preview,status],queue=False,show_progress="hidden")
        clear.click(revoke,None,[preview,status],queue=False,show_progress="hidden")
    return outputs


def build(camera, pump=None, gate=None):
    pump = pump if pump is not None else PreviewPump(camera)
    gate = gate if gate is not None else TaskCoordinator()
    with gr.Blocks(title="Parda",analytics_enabled=False,fill_width=True,delete_cache=(3600,3600)) as demo:
        approval = gr.Textbox(value="",visible=False)
        with gr.Row(elem_id="parda-shell"):
            with gr.Column(scale=0,min_width=194,elem_id="parda-sidebar"):
                mark = (ROOT/"assets/parda-mark.svg").read_text(encoding="utf-8")
                gr.HTML('<div class="parda-brand">'+mark+'<span>parda<b>.</b></span></div>')
                nav = gr.Radio(list(PAGES),value="Images",show_label=False,elem_id="parda-nav",container=False)
                gr.HTML('<div id="parda-task-status" class="parda-task-status" role="status"></div>')
                stop_active = gr.Button("Stop active task",size="sm",variant="stop",elem_id="parda-stop-active")
                stop_active.click(lambda: gate.cancel(),None,None,queue=False,show_progress="hidden")
            with gr.Column(scale=1,min_width=340,elem_id="parda-main"):
                with gr.Column(elem_classes=["parda-page"]) as images:
                    image_workspace(gate,approval)
                with gr.Column(visible=False,elem_classes=["parda-page"]) as videos:
                    video_workspace(gate,approval)
                with gr.Column(visible=False,elem_classes=["parda-page"]) as live:
                    camera_workspace(camera,pump,"document",gate,approval)
                with gr.Column(visible=False,elem_classes=["parda-page"]) as presenter:
                    camera_workspace(camera,pump,"presenter",gate,approval)
                with gr.Column(visible=False,elem_classes=["parda-page"]) as model:
                    title("Model","Document risk assessment")
                    gr.HTML(report_html())
        def navigate(page):
            return tuple(gr.Column(visible=page==name) for name in PAGES)

        nav.input(navigate,nav,[images,videos,live,presenter,model],
                  show_progress="hidden",queue=False,trigger_mode="always_last")

        def unload():
            gate.cancel()
        demo.unload(unload)
    demo.task_gate = gate
    demo.preview_pump = pump
    return demo


def launch(demo, *, inbrowser=True):
    from fastapi.responses import JSONResponse, StreamingResponse
    import webbrowser

    server, url, _ = demo.queue().launch(server_name="127.0.0.1",server_port=7860,share=False,
                        prevent_thread_lock=True,inbrowser=False,ssr_mode=False,
                        theme=make_theme(),css=(ROOT/"static/ui.css").read_text(encoding="utf-8"),
                        js=(ROOT/"static/ui.js").read_text(encoding="utf-8"),
                        favicon_path=str(ROOT/"assets/parda-mark.svg"),footer_links=[],max_file_size="150mb")
    @server.get("/parda/task", include_in_schema=False)
    def task():
        return JSONResponse(demo.task_gate.snapshot(),headers={"Cache-Control":"no-store"})

    @server.get("/parda/preview/{generation}", include_in_schema=False)
    def preview(generation: str):
        pump = demo.preview_pump
        if not generation or not pump.snapshot(generation)[2]:
            return JSONResponse(None,status_code=404,headers={"Cache-Control":"no-store"})
        return StreamingResponse(pump.frames(generation),media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control":"no-store, max-age=0","X-Content-Type-Options":"nosniff"})

    if inbrowser:
        webbrowser.open(url)
    return server, url


def main():
    # Bound native CPU pools on ordinary laptops.
    cv2.setNumThreads(2)
    presenter = PresenterSession(FaceDetector(FACE_MODEL),FaceComparison())
    capture_factory = cv2.VideoCapture if os.environ.get('PARDA_LEGACY_CAMERA') == '1' else LatestCapture
    camera = CameraSession(presenter,capture_factory=capture_factory,document=LiveDocument(presenter.faces,TextDetector(allow_unresolved=True)))
    pump = PreviewPump(camera)
    demo = build(camera,pump)
    try:
        launch(demo)
        demo.block_thread()
    finally:
        demo.task_gate.cancel()
        pump.stop()


if __name__ == "__main__":
    main()
