# Architecture decisions

This is a lightweight decision log. Proposed choices are subject to implementation evidence.

## D001 — Local-first inference (accepted design constraint)

Process media on the operator's device by default. This minimizes unnecessary transmission and permits offline use after setup. It constrains model size and requires CPU benchmarks. Cloud training on permitted data is separate from runtime inference.

## D002 — Detection independent of disclosure (accepted)

Detectors identify candidate regions; a separate policy engine resolves conceal or retain actions. Custom category retention is explicit. Strict whole-card masking and enabled overlapping masks take precedence. This allows different legitimate disclosure purposes without retraining detectors.

## D003 — Opaque raster masking and no raw fallback (accepted)

Use opaque masks by default for sensitive content, re-encode exports, and stop or withhold output on known processing failures. Review is still required because detectors can miss regions.

## D004 — Lightweight face detector and neural OCR (proposed)

Evaluate YuNet and RapidOCR/ONNX on representative CPU hardware before locking dependencies. Structured text recognition uses local pattern and context rules. Address/name support is limited to validated formats.

## D005 — Train a small object detector (proposed)

Fine-tune a detector for cards and plates using permitted data and synthetic identity documents. Verify licensing and dataset provenance before selection. Evaluate on held-out sources and compare against the starting baseline.

## D006 — Static image workflow first (accepted)

Validate coordinate mapping, classification, masking and local performance before extending the pipeline to video and live frames. A virtual camera and advanced multilingual OCR remain optional.

## D007 — Face-only feasibility environment (provisional)

Start with Python 3.12 and one OpenCV headless wheel. Use the dynamic-input YuNet model documented for OpenCV 5.x; retain the model outside Git and record its checksum. Validate native inference on representative hardware before expanding the dependency set. The first CLI withholds output for zero detections and is not a general anonymizer. OCR and user-facing policy behavior will be added after this test.

## D008 — Separate OCR feasibility check (provisional)

Use RapidOCR's local ONNX Runtime backend and classify recognized lines with structured patterns. Mask the full bounding rectangle of a matched line, with a small margin; precise field-level masking and multi-line reconstruction are later improvements. Keep recognized values out of logs. Test on a generated fictional document before combining face and text detectors.

## D009 — Combined image pipeline and explicit disclosure (provisional implementation)

Run face detection and OCR independently on the original image, resolve category actions once, then apply opaque masks. Public mode conceals all implemented categories; custom retention requires explicit confirmation. Overlapping selected masks win, so retention does not guarantee visibility. Strict whole-card mode is rejected until card detection exists. Report only category counts and latency. The observed OCR latency of 2,011 ms on one synthetic sample motivates separate live document processing rather than promising real-time OCR.

## D010 — Label-assisted recognition (provisional)

The combined sample missed a phone number although it was recognized in the separate text fixture. Add anchored sensitive-field labels as conservative cues independent of exact value formatting; normalize common Unicode dashes. This trades potential excess masking for improved coverage of recognized labelled lines. It does not solve omitted OCR regions, label/value separation or general OCR failures. Verify against the original combined fixture before extending scope.


### Targeted OCR recovery
A low-confidence misrecognition in the mixed fixture was correctly recognized when the text portion was cropped. Use a selective native-resolution line retry without orientation classification for unclassified lines below 0.95 confidence rather than reprocessing the whole image. This bounds additional work and preserves detector coordinates. The threshold is provisional and should be evaluated; orientation failure is a hypothesis, not a confirmed cause. This is rule-based recovery, not the planned trained self-assessment ANN.

## D011 — Labelled identity fields and explicit custom defaults

The native-resolution retry recovered the phone line on the original combined fixture under both public and custom policies. Extend the same OCR classifier to supported same-line English name, student ID and address labels. Avoid broad person or address claims until evaluated. Both public and custom start with all implemented categories concealed; a custom retention override must be requested and confirmed explicitly. Keep the original synthetic regression fixture unchanged and add a separate identity fixture.

## D012 — Conservative value-only geometry (provisional)
Use native RapidOCR 3.10.1 character boxes rather than proportional string lengths. The boxes are estimated from recognition steps, so require matching characters, confidence, horizontal geometry and a plain-background pixel gap. Preserve the leading supported label only when these checks pass; mask the entire suffix with no left expansion into the label. Otherwise mask the full line. Recovered OCR lines retain original full-line coordinates; recognized labels without localized values withhold output. Separate/multiline fields and difficult backgrounds are not validated. See [RapidOCR parameter documentation](https://rapidai.github.io/RapidOCRDocs/main/en/install_usage/rapidocr/parameters/) and [versioned source](https://github.com/RapidAI/RapidOCR/tree/v3.10.1/python/rapidocr/cal_rec_boxes). No new dependency or personal data.

## D013 — Recorded surveillance export (provisional)
Use pretrained YuNet and Open-LPR YOLOX-tiny on each frame of a short CFR MP4. Keep the document ANN out of this domain. Zero detections produce black frames rather than unprocessed output or dropped time; known errors stop publication. Encode video-only MP4 locally, validate the provisional file by decoding, then publish via a no-overwrite same-directory hard link. Bound frame count, nominal duration and resolution. This trades utility for conservative handling of known uncertainty. Native playback/audio and performance still require verification.

## D014 — Explicit local-review video continuity
The initial 923-frame surveillance run produced 377 black placeholders, and playback was visibly disruptive. Keep the conservative default but offer an explicitly selected local-review draft: when both detectors complete successfully with zero findings, preserve the source frame, mark every draft frame and count empty-review frames. This is not a protected release or a fallback for errors. Unknown actions, inconsistent results and exceptions abort publication. Review and correct missed redactions before any disclosure. Temporal smoothing and tracking remain unimplemented.

## D015 — Bounded experimental temporal masking
Use optional short-gap local template matching for recorded surveillance, not identities or presenter authorization. Preserve current detections and supplement only short successful motion estimates. Reject ambiguous/low-quality matches and reset on large scene changes. Eight-frame maximum gap is a heuristic. No stale-coordinate fallback, no replacement of full per-frame detection. Native video quality remains pending.


The v4 review showed propagation of oversized false detections. Limit propagation eligibility to 1% frame area (minimum 1024 square pixels), and each dimension to 25% of the frame. This bounds tracking only; never reject fresh detections based on this rule. Close legitimate objects may lose propagation; output remains provisional.

## D016 — Separate browser preview from verified output and camera ownership
Accept a valid first native frame before considering capture ready; keep native open, property configuration, read and release on one reader thread to avoid cross-thread driver calls. On Windows try DirectShow then Media Foundation. No backend switch after streaming begins; failed acquisition stops and reports an actionable error. A start event can show the first protected sample before subsequent timer updates. Image workspace explicitly selects document or still surveillance policy, preserving ANN scope and zero-result withholding. Publish independently usable redacted image/video files before optional private comparison or playback conversion. Use a pinned local FFmpeg wrapper wheel to encode H.264 preview only from a verified processed MP4; never overwrite the export or read the original upload during playback conversion. Native hardware/browser tests remain necessary.

## D019 — Spatial field association and cancellable workspace

Recognized labels may be colon-delimited, abbreviated or separated from values by layout. Associate nearby right/aligned-below OCR boxes, stop at competing labels, and join bounded value-row fragments; unresolved selected labels still withhold still-image exports. Keep the historical ANN weights/report unchanged and abstain on expanded layout outcomes rather than claiming new calibration. The request-scoped cancellation token is checked between frames, during verification and preview encoding; immediate UI events signal it regardless of inference queue state. Native calls are not forcibly interrupted. Preserve previously completed exports.

Group UI, tests and fictional fixtures in support/ so the presentation centers on parda/, models/, training/ and config/. Share exclusive PNG creation and image decoding across CLIs and the UI, use the same JSON policy resolver, and remove only unsupported configuration entries and unused icon selectors. Keep original experiment evidence and CLI entrypoints.

## D020 — Navigation-independent inference and protected live streaming

Separate navigation from the inference lifecycle. The shared task coordinator requires confirmation of the current task ID before replacement and waits for cooperative cleanup. Keep one latest protected JPEG per camera session and serve it via a localhost multipart stream; invalidate streams on stop or enrollment changes. A slow client never queues old frames. The explicit faster all-text mode skips recognition; it deliberately masks labels and cannot promise full field coverage. Preserve the strict still-image export gate and show only a watermarked local review of incomplete masks when ANN assessment is off. The model graph reads and validates the actual historical report and bundled weights rather than presenting fabricated accuracy.

## D021 — Public samples and focused cleanup

Provide reproducible fictional, fully populated student front/back, CNIC-style and biodata fixtures, plus two compact authorized video excerpts for reproducible manual testing. Keep OCR annotations as generator output rather than publishing private documents. Remove the obsolete consuming preview accessor and unify the camera frame limit. Filter YOLOX candidates before the Python geometry loop, preserving candidate ordering, thresholds and all overlapping valid boxes. Do not alter detector calibration, trained artifacts or disclosure policies.
