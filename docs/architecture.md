# Architecture and implementation notes

Status: combined face and structured OCR redaction verified on the original fictional fixture. Expanded labelled identity fields were verified on a fictional fixture. Value-only geometry is implemented provisionally, pending native OCR verification.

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
| PII rules | Python regex and label context | Normalize and classify structured identifiers and supported same-line English name, student ID and address fields |
| Policy engine | Python and validated JSON | Resolve category actions, overrides, mask modes and strict precedence |
| Interface | Gradio, local only | Policy controls, processed preview, export and summary |
| Audit | In-memory session summary (planned) | Minimal non-content counts and reasons; no persistent database |

Keep detectors separate from policy and masking. Each finding should have a category, bounding polygon or box, confidence, detector source and frame index. Text values may be used transiently to classify regions but must not be persisted. Normalize coordinates to the original frame and add conservative margins; when token-to-box mapping is ambiguous, mask the entire line. The OCR adapter attempts a character-aligned, pixel-gap checked value boundary for supported single-line labels. The mask extends to the line end and does not expand left into the preserved label. A recognized label without a localized value stops processing.

## Policy resolution

Public and custom policies start with all seven implemented categories concealed. Retention requires an explicit confirmed custom override. Strict whole-card behavior is not implemented yet.

Strict whole-card masking takes precedence over field-level retention. In a custom selective-card policy, a card detection can trigger OCR and field masking rather than blanket masking. A field-specific retain rule does not automatically reveal other fields. An enabled overlapping mask wins over a retained region. Warn when selective masking cannot confidently resolve the card; use whole-card masking or a withheld output for known processing uncertainty. Undetected objects remain possible.

## Live processing

Start with synchronous frame processing at reduced resolution and no raw-frame fallback. Prioritize text scanning in a dedicated document mode. A buffered or withheld frame is preferable to sending an unprocessed frame. Periodic OCR or tracking is an optimization only after tests show how new text and moving objects are handled. A camera preview is not a system-wide privacy filter; optional virtual camera integration is a separate milestone.

## Training and optimization

Use a GPU-enabled training environment where available, permitted synthetic card images and a suitably licensed plate dataset. Split by source/template before augmentation to reduce leakage. Export weights to a CPU-friendly format after comparing native and ONNX inference. Benchmark the baseline on representative CPU hardware before adding OpenVINO or multiple models. Use fictional cards that are clearly labelled as samples, not scans of real IDs.

## Initial and proposed source layout

`parda/` (face detector, OCR, PII, raster masking, combined pipeline, policy and CLI; future media, audit and UI modules), `training/` (notebooks and generator), `tests/` (unit/integration), `models/` (model manifests and permitted weights), `sample_media/` (synthetic assets), `docs/` (design and measured results). Face detection, OCR, structured PII rules, raster masking, a reusable combined image pipeline and partial policy resolution are implemented. Other components remain planned.

## Recorded surveillance video

The media adapter decodes a bounded CFR MP4 and calls the public face/plate pipeline independently for every frame. No OCR, learned document assessment or stale tracking masks. A zero-detection result maps to a black placeholder; exceptions cancel export. Video-only MP4 encoding and a second decode pass check frame count, dimensions and nominal FPS before publishing a separate file without overwrite. Audio is not copied; independent track and metadata checks remain pending. Timing for VFR sources is unsupported. This is separate from the seven-category document policy engine.

## Workspace integration
Images explicitly select the document pipeline or the existing surveillance still pipeline. The normal document policy and learned risk domain remain unchanged. Images publish the processed PNG independently of the private comparison component. The video workspace keeps the verified silent CFR export and creates a temporary browser-compatible H.264 derivative using a separate local FFmpeg process; the derivative is verified again, and failed preview conversion does not erase the export. The capture reader owns native device open/configuration/read/release on a single thread and retries Windows backends during startup only. The inference worker retains one protected result, with a first-frame start response and subsequent timer polling. Navigation and enrollment changes serialize worker lifecycle; failure clears protected preview state.
