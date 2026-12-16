# Project status

Updated: 16 December 2026

## M1 — image feasibility

Initial local verification passed:
- Dependency reconciliation: no broken requirements.
- Face-only sample: YuNet detected and masked the visible face; PNG export was successful. Missing input was rejected. Face latency and weight checksum are not yet recorded.
- OCR-only fictional sample: CNIC, phone and email each detected once; all three lines visibly masked. The heading, department and purpose remained visible.
- OCR inference latency: 2,011.0 ms, excluding model initialization (one sample, not a benchmark).
- Unit tests: 11 passed in 0.19 s, as reported from the local Windows environment.

These are feasibility observations, not estimates of general detection accuracy.

## M2 — combined policy and media processing (in progress)

The combined image CLI, reusable pipeline and public/custom policy resolution are implemented. Seven additional synthetic tests cover combined masking, retention, overlapping masks, explicit confirmation and failure propagation. The expanded suite passed locally: 18 tests in 0.52 s. Combined inference detected one face, one CNIC and one email in each run, but missed the phone number under both public and custom policies. The public output therefore failed the expected coverage criterion. The visible phone in the custom output is not evidence of successful retention in actual inference. No exact cause is established yet.

Measured combined-sample inference (single observations, excluding initialization):
- Public: face 267.1 ms; OCR 3,084.2 ms.
- Custom: face 51.1 ms; OCR 2,199.4 ms.
- OpenCV emitted a graph-engine target warning but completed inference.

A corrective change adds conservative field-label recognition even if OCR corrupts the value, and normalizes common Unicode dashes. Seven regression tests are added. Retest: 25 unit tests passed in 0.25 s, but the public combined sample still missed the phone number. Face, CNIC and email were detected and masked; face inference was 54.1 ms and OCR 2,885.2 ms. The public sample therefore still fails the expected coverage criterion. The subsequent diagnostic is recorded below. Label-assisted recognition alone is insufficient for this fixture.

Next:
1. Review exported CCTV playback and audio; verify experimental presenter comparison and retain the ANN withholding-branch check.
2. Expand value-geometry validation beyond the initial fixtures; retain conservative fallback.
3. Evaluate pretrained plate detection and consent-based session face comparison; integrate bounded short-video and processed camera modes.
4. Build the local Gradio interface and session-only audit summary; verify setup and all supported modes on a second laptop. See the revised development and local deployment plans.

Pretrained plate detection passed an initial native still-image check; session face comparison remains proposed. Dedicated whole-card detection, custom object-detector training, strict whole-card policy, persistent audit history and hosted deployment are deferred. Value-only masking has passed initial native fixture checks with partial label preservation; broader validation is pending. The MLP is trained, evaluated and locally verified on the proceed branch; withholding demonstration, video verification, live media and UI are pending. Licensing and model provenance still require review. No privacy guarantee is established.

### OCR diagnostic and targeted recovery
The synthetic combined input produced an incorrect phone-line transcription with confidence 0.871; the text-only crop recognized the same phone field with confidence 1.0. The line was detected, so the observed regression is in transcription rather than a missing OCR box or a policy override. Incorrect orientation is plausible but not established. Implemented a provisional retry for unclassified lines below 0.95 confidence: crop the original line region and rerun recognition without the direction classifier, preserving original coordinates. Added three unit tests. Local retest passed: 28 tests in 0.34 s. Both profiles detected all four supported categories; public masked all four, while custom retained phone and masked the other three. Screenshots confirmed the expected results. Public inference: face 53.4 ms, OCR 2,160.8 ms. Custom inference: face 53.4 ms, OCR 2,933.6 ms. The original fixture regression is resolved. A retry can still fail, and the cutoff is a heuristic, not a calibrated privacy guarantee. No broader accuracy claim is made.

### Labelled identity fields
Implemented same-line English labels for personal names, student/registration/roll IDs and addresses. Public and custom profiles now support seven categories including face; custom starts with all categories concealed and permits confirmed explicit retention. Added a separate fictional identity fixture and 13 tests. Local verification passed: 41 tests in 0.26 s. Public mode detected and masked all six text fields; custom detected all six, retained name and student ID, and masked the other four. The images matched the expected policy. Public face/OCR latency: 48.1/2,194.1 ms; custom: 40.6/2,116.4 ms. These are single sample observations. Arbitrary unlabelled names and addresses, multiline fields and OCR omissions remain unsupported. No new dependencies.

### Value-only redaction (initial local verification)
RapidOCR 3.10.1 exposes original-image character boxes with return_word_box and return_single_char_box. Parda now checks character alignment, confidence, horizontal geometry and a plain-background pixel gap near the supported field label. A selected value mask starts at that gap and covers the rest of the line; left margin is suppressed only for that mask. Full-line masks remain for uncertainty, mixed categories and recovered lines. A recognized sensitive label without a localized value stops processing. Counts are non-content diagnostics, not proof of coverage. Added synthetic pixel and fallback tests. No dependency change. Local verification at commit 0015986: 65 tests passed in 0.87 s; pip check reported no broken requirements. Public identity: all six values visibly concealed, four labels preserved (name, student ID, address, email), two full-line fallbacks (CNIC, phone); face/OCR 275.7/2113.2 ms. Custom identity: name and student ID retained, four other values masked, two value-only and two fallback masks; face/OCR 175.5/2133.2 ms. Combined public: face, CNIC, phone and email concealed; one value-only (CNIC), two full-line fallbacks (phone/email), face/OCR 44.3/2718.5 ms. Original phone regression remained resolved. These are visual fixture checks, not pixel-coverage or general accuracy results. F13 is partially verified; difficult geometry remains conservative.

### Learned document self-assessment (collection and training code)
Added runtime OCR diagnostics, shared eight-feature extraction, actual-pipeline synthetic outcome collection and a Colab MLP notebook. Template-level split, opaque glyph coverage labels, withheld-outcome tracking, validation-only operating threshold, rule-baseline comparison and JSON export are implemented. Training and evaluation are now reported below. Scope is fictional text-only public-policy documents; portraits, custom policies and other modes are not validated. See [training instructions](../training/README.md). Local verification at 91f4071: 75 tests passed in 1.59 s. The collector completed all 96 attempted samples from 24 templates. No withheld samples were reported.

| Split | Complete annotated coverage | Incomplete coverage | Total |
| --- | ---: | ---: | ---: |
| Train | 48 | 8 | 56 |
| Validation | 18 | 2 | 20 |
| Test | 18 | 2 | 20 |
| Total | 84 | 12 | 96 |

The observed complete-coverage fraction is 87.5% for this synthetic collection, not ANN accuracy. One clear training example had minimum OCR confidence 0.97796 but worst-field coverage 0; its blurred variant had confidence 0.76569 and coverage 1. This motivates learning from outcomes rather than confidence alone. The notebook now weights classes using training counts only, reports ANN, rule and their conservative OR combination, and exports validation parity probes for runtime inference. Only two failures are present in each held-out split; one missed failure changes failure recall by 50 percentage points. Treat this as a small feasibility experiment, not a reliable population estimate. See the training results and experimental integration below.

### First trained ANN and held-out results
The Colab CPU run at c65926b used 289 trainable parameters, class weights 0.5833333 and 3.5, and 16 observed epochs with early stopping/restoration. The loss graph shows decreasing weighted training loss and increasing validation loss; best observed validation loss appears at the first epoch. Validation-selected threshold: 0.3347865641117096. Reported confusion counts:

| Split / method | TN | FP | FN | TP | Failure recall | Proceed coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation ANN | 2 | 16 | 0 | 2 | 100% | 10% |
| Validation rule | 14 | 4 | 2 | 0 | 0% | 80% |
| Validation combined | 1 | 17 | 0 | 2 | 100% | 5% |
| Test ANN | 3 | 15 | 0 | 2 | 100% | 15% |
| Test rule | 16 | 2 | 1 | 1 | 50% | 85% |
| Test combined | 3 | 15 | 0 | 2 | 100% | 15% |

The ANN catches both observed test failures but withholds 15 of 18 fully covered test samples. The combined policy does not increase proceed coverage. With only two positive test outcomes and evidence of overfitting, this is a feasibility result, not reliable generalization or calibrated risk. The threshold was not tuned on test data. JSON export succeeded in Colab; both artifacts were received and independently checked.

Added NumPy dense inference with schema/shape/finite-value validation and TensorFlow parity probes, plus an opt-in experimental CLI governance gate. It withholds if either the ANN or rule flags risk, or if outside the evaluated public text-only domain (custom policy or detected face). A missing/invalid model stops processing. A numerical tolerance around the threshold favors withholding. The legacy image CLI remains available without ANN and explicitly reports that fact; the final application must clearly enforce its mode-specific governance. Local unit verification at 32f2520: 90 tests passed in 2.95 s. The uploaded trained artifact reproduced all five TensorFlow reference scores in independent NumPy execution, maximum absolute difference 4.32e-8 (tolerance 1e-5). Report confirms TensorFlow 2.21.0, 16 epochs and first-epoch validation minimum. The initial Windows CLI attempt failed closed because the JSON file was absent. Both reviewed synthetic-only JSON artifacts are now bundled; Windows native parity passed at 7acfee5. Identity public fixture: score 0.263200, threshold 0.334787, rule false, proceed_with_review; all six selected, four value-only and two fallback masks; face/OCR 59.6/2000.1 ms. Image saved. Actual withholding branch remains to be demonstrated. No new runtime dependency.

### Surveillance still-image feasibility
Added an independent public face/plate pipeline and still-image CLI using the existing CPU ONNX Runtime. Selected open-lpr YOLOX-tiny 640 candidate, explicitly Apache-2.0 model card; Open Image Models YOLOv9 candidate not adopted because separate weight terms were not established. Model downloads are local, not bundled; upstream training-data rights/provenance remain a limitation for distribution review. Plate coordinates are decoded from the upstream export contract; overlapping candidates are retained for conservative masking, so counts are not unique plates. No OCR or document ANN in surveillance. Zero total detections withhold, exceptions propagate; a successful partial detection does not guarantee complete coverage. Ten tests added. Actual weights, local accuracy, Pakistani plate coverage and latency have not been verified. Video remains pending.

### Plate native input-contract correction
At ffd4b0a the Windows suite passed all 100 tests (4.11 s), and the downloaded plate ONNX matched the pinned manifest SHA-256 E5350BB2152EB44FA129B2438D1E39BBBF3C27ACCFE51CD893CE6E17D028D0B9. The CLI stopped with ValueError and did not export. Direct diagnostic inference on a 715x429 authorized test image established dynamic NCHW input metadata (batch, 3, height, width), float32, with actual output (1, 8400, 6) at the prepared 640px resolution and nine decoded candidates. The original constructor rejected symbolic spatial dimensions even though the model accepts the supplied tensor. Corrected input validation to allow compatible dynamic axes while retaining rank, type, fixed-dimension and runtime output checks. Eight additional regression cases cover compatible and incompatible metadata. Masking and confidence thresholds are unchanged. Native CLI retest and visual coverage are pending; nine candidates do not establish nine distinct plates. No source photo or plate text stored in Git.

### Native surveillance still-image verification and video implementation
At f655c70 all 108 tests passed in 1.88 s. The authorized 715x429 test photograph produced zero faces and nine plate candidates, face/plate inference 31.4/116.9 ms, proceed_with_review and a saved PNG. Visual inspection showed the visible Pakistani plate concealed. This is a single fixture observation, not detection recall or a video FPS benchmark. Candidate counts are not unique plates. No original photo is committed.

Added bounded constant-frame-rate MP4 export using existing OpenCV and the public surveillance pipeline. Every decoded frame is processed; zero-detection frames are black placeholders, and known errors cancel publication and clean provisional files. New video-only encoding does not copy audio. Output is decoded to verify count, dimensions and nominal FPS before same-directory no-overwrite publication. Limits: 60 seconds, 1800 frames, 60 FPS, up to 1920x1080 pixels and even dimensions. Variable frame rate, exact source timestamps and independent audio/metadata inspection remain unverified; use CFR inputs. Nine regression cases added, including real synthetic MP4 encode/decode, both masks, placeholders and failure cleanup. Native video run, audio inspection and local tests pending. No new dependencies.

### First native recorded surveillance export
At 6d5beb7 the Intel ParkingVideo.mp4 sample (https://github.com/open-edge-platform/edge-ai-resources/blob/main/videos/ParkingVideo.mp4) completed local export: 923 frames, 377 black placeholders (40.8%), 25 cumulative face detections, 3185 cumulative plate candidates, 1920x1080 at 30 FPS, nominal 30.77 seconds, 244.64 seconds processing and 3.77 FPS throughput. The built-in re-decode validation completed; user playback review, independent audio-track inspection and 117-test suite results not yet reported. Detection counts are not unique identities or vehicles. The high placeholder fraction limits utility; conservative zero-detection behavior remains unchanged. No footage bundled; permissions for redistribution not verified.

### Presenter feasibility implementation
Added transient YuNet landmark access, OpenCV SFace comparison and a single explicitly consented in-memory reference. Enrollment requires exactly one high-confidence fully visible face; low-quality, unmatched, failed or ambiguous comparisons are concealed. Zero detections yield black; clear removes session authorization. Provisional cosine cutoff .55, minimum face size 80 pixels, detector confidence .9; not validated for false acceptance/rejection, demographic performance or spoofing. A match is only a candidate, not identity authentication or proof of consent. Still-image CLI and 11 regression cases added. SFace native inference and tests pending. No biometric references saved or committed. Live camera remains pending.

### CCTV playback review and continuity correction
The operator reported abrupt cuts and blackouts after viewing the first CCTV export. The attached original ParkingVideo.mp4 was independently decoded: 923 frames, 1920x1080, 30 FPS, nominal 30.766667 seconds, AAC audio present, zero fully black frames (all pixel channels below 16). The original was not committed. The 377 black placeholders reported by the exporter account for 40.8% of output frames. Actual processed video was not attached for independent visual inspection.

Added an explicit local-review draft option to retain frames only after both detectors successfully return no findings. All frames are marked as unverified; detected regions remain masked, all frames are processed, audio is not copied and known failures or inconsistent withholding results abort publication. Strict default behavior remains unchanged. This addresses governance-induced blackouts, not missed detections or temporal tracking. Four additional regression cases cover draft visibility, actual failure and invalid withholding. Native retest and independent output audio inspection remain pending.

### Continuous CCTV review: detection quality
The submitted review copy was independently inspected against the original. FFprobe confirms 923 frames at 1920x1080, 30 FPS, video stream only (no audio). Sampled frames around 10 and 16 seconds show incomplete plate coverage during turns; around 27.3–27.5 seconds masks appear over wheel areas. A black mask alone cannot identify the detector responsible. These are visual observations, not a per-frame recall measurement. Added optional full-frame plus four overlapping crop plate inference for large images (same 640 input, no new dependencies), retaining original candidates; no confidence threshold or default governance change. Added a local diagnostic CLI to compare baseline and detailed detector-specific overlays at chosen timestamps; these images contain raw visual content and are not release outputs. Three regression cases added for coordinate mapping, small images and failure propagation. Native detailed inference, wheel attribution, tracking and false-positive correction remain unverified/pending. Original and processed media not committed.

### Pakistani road footage baseline
The P-LPCD HD1 review copy (source: https://github.com/mhdatheek136/P-LPCD/tree/main/test_videos; repository declares CC BY-NC 4.0; cite https://doi.org/10.5281/zenodo.17182320 for academic use) was inspected locally: 825 decoded-frame metadata count, 1920x1080, nominal 29.97 FPS, approximately 27.53 seconds. Sampled output images show a nearby pickup plate masked near 7.5 and 22.5 seconds but visible near 17.5 and 20 seconds. Several motorcycle plates remain visible, including near 17.5 and 22.5 seconds; distant plates also remain visible. Some head/profile areas are masked, but most riders face away from the camera, so this is not an adequate standalone face-recall test. No exact recall, detector attribution or cause was measured from the output alone. Existing optional detailed plate scans should be compared with baseline at these timestamps before further model/threshold changes. Temporal consistency and front-facing face validation remain open. No source or output video, identities or plate strings committed.

### Pakistani baseline versus detailed probe
Four pairs of local diagnostic screenshots (frames 225, 524, 599 and 674) show pickup plate detections in two of four baseline samples and four of four detailed samples. At frame 599, detailed inference also adds a large false plate box on the patterned wall (visible score 0.27). Visible motorcycle plates remain undetected in these samples. YuNet orange boxes include apparent non-face detections on rider clothing and a motorcycle rear-light region (0.63 and 0.71 respectively), as well as a plausible side-profile detection at frame 599 (0.85). At frame 674 a plausible side-profile candidate scores 0.66, so a blanket threshold increase could trade false positives for misses. This is a small qualitative diagnostic, not a recall estimate. Tighter motorcycle-region inference is the next diagnostic to distinguish scale from model domain limitations; no threshold or pipeline change yet. No images or identifier strings committed.
