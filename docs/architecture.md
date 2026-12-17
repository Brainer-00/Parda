# Architecture and implementation notes

Status: modular local implementation; current regression evidence and historical experiments are recorded in project-status.md.

```mermaid
flowchart TD
    A[Image / video / camera] --> B[Local media adapter]
    B --> C[Visual object detection]
    B --> D[Neural OCR]
    D --> E[PII pattern and context rules]
    C --> F[Common region representation]
    E --> F
    F --> G[Policy engine]
    G --> H[Raster redaction]
    H --> I[Protected preview or export]
    G --> J[Non-content audit summary]
    H -. processing failure .-> K[Stop or placeholder]
```

## Components

| Component | Initial candidate | Responsibility |
| --- | --- | --- |
| Media adapter | OpenCV; FFmpeg if needed | Decode, capture, normalize frames, encode output |
| Face detection | OpenCV YuNet ONNX | Face bounding boxes; no recognition |
| Object detector | Open-LPR YOLOX-tiny ONNX | Pretrained plate boxes; no recognition; initial still-image verification passed |
| OCR | RapidOCR with ONNX Runtime | Text, coordinates and recognition confidence |
| PII rules | Python regex and label context | Normalize and classify structured identifiers and supported English label/value fields, including bounded spatial association |
| Policy engine | Python and validated JSON | Resolve category actions, overrides, mask modes and strict precedence |
| Interface | Gradio, local only | Policy controls, processed preview, export and summary |
| Audit | In-memory session summary (planned) | Minimal non-content counts and reasons; no persistent database |

Keep detectors separate from policy and masking. Each finding should have a category, bounding polygon or box, confidence, detector source and frame index. Text values may be used transiently to classify regions but must not be persisted. Normalize coordinates to the original frame and add conservative margins; when token-to-box mapping is ambiguous, mask the entire line. The OCR adapter attempts a character-aligned, pixel-gap checked value boundary for supported single-line labels. The mask extends to the line end and does not expand left into the preserved label. Separate recognized labels use nearby aligned value boxes. A selected unresolved label withholds still-image export; when assessment is off and some detections were masked, the UI shows a watermarked incomplete local review. Sampled camera review reports unresolved labels and masks other detections.

## Policy resolution

Public and custom policies start with all seven implemented categories concealed. Retention requires an explicit confirmed custom override. Strict whole-card behavior is not implemented yet.

Strict whole-card masking takes precedence over field-level retention. In a custom selective-card policy, a card detection can trigger OCR and field masking rather than blanket masking. A field-specific retain rule does not automatically reveal other fields. An enabled overlapping mask wins over a retained region. Warn when selective masking cannot confidently resolve the card; use whole-card masking or a withheld output for known processing uncertainty. Undetected objects remain possible.

## Live processing

Start with synchronous frame processing at reduced resolution and no raw-frame fallback. Prioritize text scanning in a dedicated document mode. A buffered or withheld frame is preferable to sending an unprocessed frame. Periodic OCR or tracking is an optimization only after tests show how new text and moving objects are handled. A camera preview is not a system-wide privacy filter; optional virtual camera integration is a separate milestone.

## Training and optimization

Use a GPU-enabled training environment where available, permitted synthetic card images and a suitably licensed plate dataset. Split by source/template before augmentation to reduce leakage. Export weights to a CPU-friendly format after comparing native and ONNX inference. Benchmark the baseline on representative CPU hardware before adding OpenVINO or multiple models. Use fictional cards that are clearly labelled as samples, not scans of real IDs.

## Source layout

`parda/` contains the reusable neural detectors, OCR/PII rules, association, mask, governance, media and ANN modules. `training/` contains the original collector/notebook, `models/` the model manifest and own ANN, `config/` the implemented policy. The local Gradio UI, tests and fictional generators are in `support/web/`, `support/tests/` and `support/fixtures/` respectively. CLI entrypoints remain in the core package so existing experiment commands still work.

## Recorded surveillance video

The media adapter decodes a bounded CFR MP4 and calls the public face/plate pipeline independently for every frame. No OCR or learned document assessment. Optional short-gap motion propagation supplements fresh detections. A zero-detection result maps to a black placeholder; exceptions cancel export. Video-only MP4 encoding and a second decode pass check frame count, dimensions and nominal FPS before publishing a separate file without overwrite. Audio is not copied; independent track and metadata checks remain pending. Timing for VFR sources is unsupported. This is separate from the seven-category document policy engine.

## Workspace integration
Images explicitly select the document pipeline or the existing surveillance still pipeline. The normal document policy and learned risk domain remain unchanged. Images publish the processed PNG independently of the private comparison component. The video workspace keeps the verified silent CFR export and creates a temporary browser-compatible H.264 derivative using a separate local FFmpeg process; the derivative is verified again, and failed preview conversion does not erase the export. The capture reader owns native device open/configuration/read/release on a single thread and retries Windows backends during startup only. The inference worker retains one protected JPEG, with a first-frame start response and independent local multipart streaming; the timer updates status only. Enrollment changes invalidate the previous stream. Navigation preserves the worker; failure clears protected preview state. Fast all-text mode bypasses recognition and masks all located text boxes, including labels.

One shared task coordinator serializes inference tasks. Navigation only changes visibility. Starting a second task requires explicit confirmation identifying the currently running section/stage; server-side task IDs prevent stale confirmation. Source replacement, settings, Cancel and Reset signal request-scoped cancellation in the affected section. Cancellation is checked before/after frame inference, throughout verification, before publication and during preview encoding. No raw fallback or partial export. Replacement waits for previous native inference and cleanup; UI updates from invalidated jobs are suppressed. Existing completed exports are retained.
