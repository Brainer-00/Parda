"""First Parda browser tab: live presenter feasibility, single local operator."""
import base64
import os
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ.setdefault("OPENCV_FORCE_DNN_ENGINE", "4")

import cv2
import gradio as gr

from parda.camera import CameraSession
from parda.faces import FaceDetector
from parda.presenter import FaceComparison, PresenterSession
from parda.live_document import LiveDocument
from parda.text import TextDetector

EMPTY = '<div style="padding:3rem;text-align:center">No preview — camera stopped or awaiting a processed frame.</div>'


def preview_html(image):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Preview encoding failed")
    encoded = base64.b64encode(data.tobytes()).decode("ascii")
    return ('<img alt="Processed local camera preview" style="width:100%;max-height:65vh;object-fit:contain" '
            'src="data:image/jpeg;base64,' + encoded + '">')


def build(camera):
    with gr.Blocks(title="Parda | Local Privacy Lab", analytics_enabled=False) as demo:
        gr.Markdown("# Parda\nLocal visual privacy · Research prototype")
        with gr.Tab("Live camera"):
            gr.Markdown("**Local preview only.** Start with all detected faces concealed. "
                        "Only explicitly enroll yourself while alone and facing the camera. "
                        "Missed faces and false matches remain possible. No audio or recording. "
                        "Document mode is a slower local review preview: hold a fictional card steady. "
                        "No live ANN claim.")
            with gr.Row():
                with gr.Column(scale=2):
                    preview = gr.HTML(EMPTY)
                    status = gr.Textbox(label="Session / governance", interactive=False)
                with gr.Column(scale=1):
                    mode = gr.Radio(["presenter", "document"], value="presenter", label="Camera mode (applied on Start)")
                    index = gr.Dropdown(["0", "1", "2"], value="0", label="Camera index")
                    start_btn = gr.Button("Start camera", variant="primary")
                    consent = gr.Checkbox(label="I consent to my face being retained in this local session", value=False)
                    enroll_btn = gr.Button("Enroll me now")
                    clear_btn = gr.Button("Clear authorization")
                    stop_btn = gr.Button("Stop camera", variant="stop")
            timer = gr.Timer(.25, active=False)

            def start(index, mode):
                try:
                    camera.start(int(index), mode=mode)
                    message = ("Document mode: awaiting OCR; local review only." if mode == "document"
                               else "Camera started; all detected faces concealed.")
                    return EMPTY, message, gr.Timer(value=2.0 if mode == "document" else .25, active=True), False
                except Exception as error:
                    camera.stop()
                    return EMPTY, f"Camera stopped ({type(error).__name__}). Check access.", gr.Timer(active=False), False

            def tick():
                if not camera.active:
                    return EMPTY, "Camera stopped.", gr.Timer(active=False)
                try:
                    result, ms = camera.next_frame()
                    if camera.mode == "document":
                        status_text = f"{result.status} | processing {ms:.1f} ms | sampled preview"
                    else:
                        status_text = (f"{result.action} | enrolled={camera.presenter.enrolled} | "
                                       f"detected={result.detected}, retained={result.retained}, "
                                       f"masked={result.masked} | processing {ms:.1f} ms")
                    return preview_html(result.image), status_text, gr.skip()
                except Exception as error:
                    camera.stop()
                    return EMPTY, f"Processing stopped ({type(error).__name__}); no raw fallback.", gr.Timer(active=False)

            def enroll(confirmed):
                if camera.mode != "presenter":
                    return EMPTY, "Enrollment is unavailable in document mode.", False
                try:
                    camera.enroll(consent=confirmed)
                    return EMPTY, "Reference enrolled. Wait for the next processed frame.", False
                except Exception:
                    return EMPTY, "Enrollment rejected. Confirm consent and face the camera alone, closer and in good light.", False

            def clear():
                camera.clear()
                return EMPTY, "Authorization cleared; all detected faces concealed.", False

            def stop():
                camera.stop()
                return EMPTY, "Camera stopped; authorization cleared.", gr.Timer(active=False), False

            common = dict(concurrency_id="camera", concurrency_limit=1)
            start_btn.click(start, [index, mode], [preview, status, timer, consent], **common)
            timer.tick(tick, None, [preview, status, timer], show_progress="hidden", **common)
            enroll_btn.click(enroll, consent, [preview, status, consent], **common)
            clear_btn.click(clear, None, [preview, status, consent], **common)
            stop_btn.click(stop, None, [preview, status, timer, consent], **common)
        demo.unload(camera.stop)
    return demo


def main():
    presenter = PresenterSession(
        FaceDetector(Path("models/face_detection_yunet_2026may.onnx")), FaceComparison())
    camera = CameraSession(presenter, document=LiveDocument(presenter.faces, TextDetector()))
    demo = build(camera)
    try:
        demo.queue().launch(server_name="127.0.0.1", server_port=7860, share=False, inbrowser=True)
    finally:
        camera.stop()


if __name__ == "__main__":
    main()
