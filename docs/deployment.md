# Local deployment

Status: implemented local workspace; latest native Windows verification pending. 17 December 2026.

Parda's demonstration release runs in a local browser using a Python/Gradio process bound to localhost. No public service, account, or cloud inference is required. GitHub distributes source code and documented setup instructions; it does not host the runtime. Dependencies and model weights may need an initial internet connection.

Keep the interface in `web/` and reuse the core in `parda/`. Provide a reproducible setup and launch procedure after implementation. Test the complete process from a fresh clone on a second laptop, including camera permissions, model availability, image export and short video playback. Verify offline operation after setup, and disable public sharing and unnecessary telemetry.

Use short-lived local temporary files; test cleanup, input validation and failure behavior. Do not log recognized personal values. Export video without audio and show the limitations of face-only and low-rate document modes.

Hosted processing and browser-only inference are deferred. Earlier hosting research is superseded by this local-only release decision.


Initial local camera tab: install the pinned requirements, run python -m web.app, open http://127.0.0.1:7860. Uses a native camera on the same machine and in-memory processed previews; no raw webcam upload through Gradio. One local operator/tab only. No public sharing; analytics disabled. Stop camera or Ctrl+C to release and clear session. Browser/OS lifecycle and package resolution still require native testing; full interface and second-laptop verification remain pending.

Latest workspace setup: run `python -m pip install -r requirements.txt` in the existing environment to install the pinned imageio-ffmpeg wheel for H.264 preview conversion; the model downloads and Python version are unchanged. No system-wide FFmpeg installation is required for the browser preview encoder when the bundled executable is available. Test with a short authorized MP4; the processed download should be usable even if preview conversion fails. Select Faces & number plates in Images for surveillance photos. The Windows camera reader tries DirectShow then Media Foundation on one owner thread; if acquisition fails, close other apps accessing the camera, enable desktop camera access in Windows settings, try device 0/1/2, and optionally test `PARDA_LEGACY_CAMERA=1` as a diagnostic only. Confirm physical camera release and actual browser playback on the second laptop.
