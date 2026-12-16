"""Parda local browser camera interface, single local operator."""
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

EMPTY = '<div style="padding:3rem;text-align:center">Camera stopped or awaiting a processed frame.</div>'


def preview_html(image):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Preview encoding failed")
    encoded = base64.b64encode(data.tobytes()).decode("ascii")
    return ('<img alt="Local review camera preview" style="width:100%;max-height:65vh;object-fit:contain" '
            'src="data:image/jpeg;base64,' + encoded + '">')


def build(camera):
    with gr.Blocks(title="Parda | Local Privacy Lab", analytics_enabled=False) as demo:
        gr.Markdown("# Parda\nLocal visual privacy · Research prototype")
        with gr.Tab("Live camera"):
            gr.Markdown("**Local review only.** Missed faces or text may remain visible. "
                        "Document preview updates as OCR finishes; no audio or recording.")
            with gr.Row():
                with gr.Column(scale=2):
                    preview = gr.HTML(EMPTY)
                    status = gr.Textbox(label="Status", interactive=False)
                with gr.Column(scale=1):
                    mode = gr.Radio(["presenter", "document"], value="presenter", label="Camera mode")
                    index = gr.Dropdown(["0", "1", "2"], value="0", label="Camera index")
                    start_btn = gr.Button("Start camera", variant="primary")
                    enroll_btn = gr.Button("Enroll my face (allow it to be visible)")
                    clear_btn = gr.Button("Clear enrollment")
                    stop_btn = gr.Button("Stop camera", variant="stop")
            timer = gr.Timer(.25, active=False)

            def start(index, mode):
                try:
                    camera.start(int(index), mode=mode)
                    return EMPTY, "Camera started; processing frames.", gr.Timer(value=.25, active=True)
                except Exception as error:
                    camera.stop()
                    return EMPTY, f"Camera stopped ({type(error).__name__}). Check access.", gr.Timer(active=False)

            def tick():
                if not camera.active:
                    return EMPTY, "Camera stopped.", gr.Timer(active=False)
                try:
                    result, ms = camera.next_frame()
                    if camera.mode == "document":
                        status_text = f"{result.status} | {ms:.0f} ms"
                    else:
                        status_text = (f"{result.action} | enrolled={camera.presenter.enrolled} | "
                                       f"detected={result.detected}, retained={result.retained}, "
                                       f"masked={result.masked} | {ms:.0f} ms")
                    return preview_html(result.image), status_text, gr.skip()
                except Exception as error:
                    camera.stop()
                    return EMPTY, f"Processing stopped ({type(error).__name__}); no raw fallback.", gr.Timer(active=False)

            def enroll():
                try:
                    camera.enroll(consent=True)
                    return EMPTY, "Enrolled. Wait for the next processed frame."
                except Exception:
                    return EMPTY, "Enrollment rejected. Face the camera alone, closer and in good light."

            def clear():
                camera.clear()
                return EMPTY, "Enrollment cleared."

            def stop():
                camera.stop()
                return EMPTY, "Camera stopped; enrollment cleared.", gr.Timer(active=False)

            def switch(mode):
                camera.stop()
                visible = mode == "presenter"
                return (EMPTY, "Mode selected. Press Start camera.", gr.Timer(active=False),
                        gr.Button(visible=visible), gr.Button(visible=visible))

            common = dict(concurrency_id="camera", concurrency_limit=1)
            start_btn.click(start, [index, mode], [preview, status, timer], **common)
            timer.tick(tick, None, [preview, status, timer], show_progress="hidden", trigger_mode="once", **common)
            enroll_btn.click(enroll, None, [preview, status], **common)
            clear_btn.click(clear, None, [preview, status], **common)
            stop_btn.click(stop, None, [preview, status, timer], **common)
            mode.change(switch, mode, [preview, status, timer, enroll_btn, clear_btn], **common)
        demo.unload(camera.stop)
    return demo


def main():
    presenter = PresenterSession(
        FaceDetector(Path("models/face_detection_yunet_2026may.onnx")), FaceComparison())
    camera = CameraSession(presenter, document=LiveDocument(presenter.faces, TextDetector(allow_unresolved=True)))
    demo = build(camera)
    try:
        demo.queue().launch(server_name="127.0.0.1", server_port=7860, share=False, inbrowser=True)
    finally:
        camera.stop()


if __name__ == "__main__":
    main()
