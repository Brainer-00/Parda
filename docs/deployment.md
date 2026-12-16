# Local deployment

Status: planned; 16 December 2026.

Parda's demonstration release runs in a local browser using a Python/Gradio process bound to localhost. No public service, account, or cloud inference is required. GitHub distributes source code and documented setup instructions; it does not host the runtime. Dependencies and model weights may need an initial internet connection.

Keep the interface in `web/` and reuse the core in `parda/`. Provide a reproducible setup and launch procedure after implementation. Test the complete process from a fresh clone on a second laptop, including camera permissions, model availability, image export and short video playback. Verify offline operation after setup, and disable public sharing and unnecessary telemetry.

Use short-lived local temporary files; test cleanup, input validation and failure behavior. Do not log recognized personal values. Export video without audio and show the limitations of face-only and low-rate document modes.

Hosted processing and browser-only inference are deferred. Earlier hosting research is superseded by this local-only release decision.


Initial local camera tab: install the pinned requirements, run python -m web.app, open http://127.0.0.1:7860. Uses a native camera on the same machine and in-memory processed previews; no raw webcam upload through Gradio. One local operator/tab only. No public sharing; analytics disabled. Stop camera or Ctrl+C to release and clear session. Browser/OS lifecycle and package resolution still require native testing; full interface and second-laptop verification remain pending.
