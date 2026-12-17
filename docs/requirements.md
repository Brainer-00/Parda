# Requirements

IDs identify original requirements; the final status and evidence are in project-status.md.

| ID | Requirement | Priority / acceptance |
| --- | --- | --- |
| F01 | Load a JPG/PNG; output a separate raster image. | Must; input unchanged. |
| F02 | Process a short supported MP4 and export a playable redacted file. | Initial native CFR export passed built-in frame/FPS checks; visual playback and independent audio verification pending. |
| F03 | Acquire frames from the built-in camera and display processed output. | Must; stop releases camera; errors do not display raw frames. |
| F04 | Detect faces and evaluate a pretrained vehicle plate detector. | Initial native face and Pakistani plate fixtures passed separately; moving/held-out evaluation pending. Dedicated whole-card detection is deferred. |
| F05 | Detect OCR text regions and classify Pakistani phone/CNIC patterns, email and configured student ID formats. | Must; test split tokens, punctuation, invalid numbers and look-alikes. |
| F06 | Recognize supported labelled English name, guardian, registration, address and emergency contact fields, including nearby split OCR boxes. | Should; document layouts and failures. |
| F07 | Choose conceal or retain for each category, independently; start with a protective preset. | Must; changes apply to subsequent output, not previous exports. |
| F08 | Mask enabled detections automatically using opaque fill by default; optional blur/pixelation for less sensitive use. | Must; no manual region selection needed for ordinary operation. |
| F09 | Preview processed media and correct individual missed or excessive masks before file export. | Should; raw source restricted to local review and not shared by default. |
| F10 | Record non-content summaries of policy version, overrides, categories/counts and errors. | Must; no OCR values, raw frames or source paths. |
| F11 | Stop output or show a placeholder on a known pipeline failure; no raw-frame fallback. | Must; inject detector errors and verify behavior. |
| F12 | Offer optional external protected feed/virtual camera. | Deferred. |
| F13 | Preserve supported field labels and conceal sensitive values. | Fictional split-layout native OCR and pixel coverage verified at two resolutions; other layouts and real-world conditions pending. Withhold or mask the whole line if uncertain. |
| F14 | Offer consent-based local session face allowlisting. | Experimental still-image session implemented; native comparison, false acceptance/rejection and live camera verification pending. |
| F16 | Cancel processing on reset or changed source/settings; preserve work on navigation; confirm before replacing an active task. | Must; cancel between native inference calls, discard partial files, prevent stale result publication and allow a new job. |
| F15 | Train a small ANN for self-assessment and apply risk-based governance. | Must; use actual annotated redaction outcomes and held-out evaluation. |

## Quality and operational requirements

- Run locally after models are installed; no required cloud inference, telemetry or upload to third-party services.
- Default to opaque masking for sensitive text. Re-encode output rather than draw an editable overlay; remove source metadata where supported and test it.
- Make effective policy and retained categories visible before export or live sharing. A warning is required when intentionally retaining sensitive categories; use one explicit confirmation when changing live disclosure settings, not a per-frame prompt.
- Strict whole-card mode is deferred. Selective field redaction must not be described as guaranteed protection. An allowed face remains visible only when a validated session match and the active policy permit it; uncertain matches are concealed.
- Target a responsive local interface; initial benchmark at 640×480. Measure latency and output FPS rather than promising 30 FPS.
- Use fictional records, avoid real identifiers in training and logs, and distinguish planned features from implemented ones.

## Definition of done

A requirement is complete only after a reproducible test or demonstration has been recorded. Tests must include detection misses, false positives, policy override behavior, and processing failure. A functioning preview alone is not evidence of safe external livestreaming.

Workspace integration acceptance: still Images provides a separate faces/plates mode and explicit zero-selection/withhold feedback (F01/F04/F09). Video derives a browser-compatible H.264 preview from the verified download and retains that download on preview failure (F02/F11). Both camera modes must return a protected first frame, keep native capture actions on one reader thread, report unavailable devices without displaying raw frames, and continue across navigation until explicitly stopped or replaced (F03/F11/F14). Mock-device and real Gradio event serialization tests are not a substitute for Windows camera or browser-render validation.

Public sample acceptance: the four generated document fixtures must match their saved PNGs exactly and have all annotated sensitive-value glyphs concealed while preserving label pixels in native OCR tests. Both authorized 8-second video clips must fully decode at their documented frame specification; detector accuracy on them remains a manual/native-model check.
