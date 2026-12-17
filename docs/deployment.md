# Local deployment

Parda is a single-operator localhost Gradio application. GitHub distributes source, not the runtime. No hosting, database, account or cloud inference is required.

## Windows setup and launch

From the repository root:

```powershell
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force models, local, outputs
# Download required ONNX models using the instructions in models/README.md.
$env:OPENCV_FORCE_DNN_ENGINE = "4"
python -m pytest -q
python -m support.web.app
```

Open http://127.0.0.1:7860. The previous `python -m web.app` command is replaced by the support-package entrypoint. The existing venv and downloaded models do not move. Stop camera and close the server (Ctrl+C) when finished. No raw browser webcam upload; device capture is native and local.

If capture is unavailable: close other camera apps, check Windows desktop-app camera permissions, try device 0/1/2. On Windows the reader tries DirectShow and Media Foundation, with open/configure/read/release on one thread. If needed for diagnosis, set `$env:PARDA_LEGACY_CAMERA = "1"` before launch, then remove with `Remove-Item Env:PARDA_LEGACY_CAMERA -ErrorAction SilentlyContinue`. Driver stalls can delay release; OCR throughput depends on actual inference, no guaranteed FPS. Use fast all-text mode for a lower-cost live preview when hiding labels is acceptable.

## CLI demonstrations

These existing modules remain available; use new output paths for each run. Use synthetic or authorized input only.

```powershell
python -m support.fixtures.make_text_sample
python -m support.fixtures.make_identity_sample
python -m support.fixtures.make_split_card
python -m parda local/test.jpg outputs/test-redacted.png
python -m parda.text_demo local/text-test.png outputs/text-redacted.png
python -m parda.image_demo local/identity-test.png outputs/identity-public.png
python -m parda.image_demo local/identity-test.png outputs/identity-custom.png --profile custom --retain name --confirm-retain
python -m parda.image_demo local/identity-test.png outputs/identity-risk.png --risk-model models/document_risk.json
python -m parda.surveillance_demo local/plate-test.jpg outputs/plate-public.png
python -m parda.video_demo local/cctv-test.mp4 outputs/cctv-review.mp4 --review-copy --rtdetr --stabilize
python -m parda.presenter_demo local/presenter.jpg local/presenter-test.jpg outputs/presenter.png --confirm-consent
```

Optional combined sample: place an authorized image in `local/test.jpg` and run `python -m support.fixtures.make_combined_sample` after generating the text sample. The diagnostic `python -m parda.video_probe local/cctv-test.mp4 --seconds 1 3 --output-dir local/video-probe-v1` writes **unredacted local overlays**; never publish them. The `--detail-plates` CLI option adds overlapping crop passes, costs additional CPU time, and cannot remove baseline false positives. Use `--help` on the existing modules for options.

## Release checklist

- Confirm all seven categories on a fictional split-layout card; check labels and value pixels. Test at least one custom retention setting.
- Process a short authorized MP4; confirm playback, audio removal, and full-frame review. During another clip, replace the upload and use Cancel/Reset. Process a new clip without restarting. Cancellation waits for the current inference call, not all frames.
- Start and stop each physical camera mode. Enroll only a consenting presenter. Change workspace and confirm the camera stays active; try starting another task, decline once, then confirm replacement and check camera release and enrollment clearance. Test the package and models on the second laptop and offline.
- Gradio may retain local upload/preview caches for periodic cleanup. Reset clears workspace results, not completed user-owned exports. Delete unused sensitive inputs, exports and caches manually. A crashed process may leave processed staging files; remove abandoned `.parda-video-*` directories only after confirming no job is active.

Latest regression tests exercised actual Gradio event serialization and encoding in Linux; browser rendering and Windows hardware remain subject to this native checklist. Bundled imageio-ffmpeg supplies the H.264 encoding executable; no system-wide FFmpeg installation is required for the preview when bundled binary is available.
