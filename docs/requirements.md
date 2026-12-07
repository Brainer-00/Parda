# Requirements

Status: proposed. IDs identify requirements for implementation and testing.

| ID | Requirement | Priority / acceptance |
| --- | --- | --- |
| F01 | Load a JPG/PNG; output a separate raster image. | Must; input unchanged. |
| F02 | Process a short supported MP4 and export a playable redacted file. | Must; verify playback, frame dimensions and audio absent by default. |
| F03 | Acquire frames from the built-in camera and display processed output. | Must; stop releases camera; errors do not display raw frames. |
| F04 | Detect faces, plates and identity cards as regions. | Must; evaluate per category on held-out examples. |
| F05 | Detect OCR text regions and classify Pakistani phone/CNIC patterns, email and configured student ID formats. | Must; test split tokens, punctuation, invalid numbers and look-alikes. |
| F06 | Recognize supported labelled English name and address fields. | Should; document layouts and failures. |
| F07 | Choose conceal or retain for each category, independently; start with a protective preset. | Must; changes apply to subsequent output, not previous exports. |
| F08 | Mask enabled detections automatically using opaque fill by default; optional blur/pixelation for less sensitive use. | Must; no manual region selection needed for ordinary operation. |
| F09 | Preview processed media and correct individual missed or excessive masks before file export. | Should; raw source restricted to local review and not shared by default. |
| F10 | Record non-content summaries of policy version, overrides, categories/counts and errors. | Must; no OCR values, raw frames or source paths. |
| F11 | Stop output or show a placeholder on a known pipeline failure; no raw-frame fallback. | Must; inject detector errors and verify behavior. |
| F12 | Offer optional external protected feed/virtual camera. | Could; only after stability tests. |

## Quality and operational requirements

- Run locally after models are installed; no required cloud inference, telemetry or upload to third-party services.
- Default to opaque masking for sensitive text. Re-encode output rather than draw an editable overlay; remove source metadata where supported and test it.
- Make effective policy and retained categories visible before export or live sharing. A warning is required when intentionally retaining sensitive categories; use one explicit confirmation when changing live disclosure settings, not a per-frame prompt.
- Respect mandatory whole-card masking in strict mode. In custom mode, selective card redaction can be chosen; it must not be described as guaranteed protection.
- Target a responsive local interface; initial benchmark at 640×480. Measure latency and output FPS rather than promising 30 FPS.
- Use fictional records, avoid real identifiers in training and logs, and distinguish planned features from implemented ones.

## Definition of done

A requirement is complete only after a reproducible test or demonstration has been recorded. Tests must include detection misses, false positives, policy override behavior, and processing failure. A functioning preview alone is not evidence of safe external livestreaming.
