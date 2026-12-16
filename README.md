<p align="center"><img src="docs/assets/parda-brand.svg" alt="Parda — Privacy before publication" width="820"></p>

# Parda

Local visual redaction for photographs, recorded video and live camera feeds.

Parda is a local-first tool under development for policy-driven visual redaction. It is intended for people preparing visual material for an audience: for example, a university media team publishing a registration tutorial, or a content creator demonstrating paperwork on camera. The objective is to conceal personal information without removing the useful parts of the material.

**Status:** Local image, recorded video, live document, presenter and model workspaces are implemented. Earlier Windows runs verified fictional document coverage, presenter matching and surveillance review; the last confirmed complete Windows suite was 153 tests. Current Linux source regression with pinned dependencies passes 196 tests, including simulated camera and real Gradio event/file serialization. Latest Windows camera and browser rendering require native verification. The synthetic document ANN is trained and bundled (2/2 held-out failures caught but 15% proceed coverage); it is experimental, not a general risk guarantee. Value-only geometry, live OCR coverage and moving plate/face detection remain limited. No production anonymization claim. See [project status](docs/project-status.md) for historical experiments and remaining tests.

## Run the initial face-redaction check

From the repository root in an active Python 3.12 environment:

```powershell
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force models, local, outputs
Invoke-WebRequest -Uri "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx" -OutFile "models/face_detection_yunet_2026may.onnx"
$env:OPENCV_FORCE_DNN_ENGINE = "4"
python -m pytest -q
python -m parda local/test.jpg outputs/test-redacted.png
```

Place an authorized test photograph containing a face in `local/test.jpg`. Review the output locally. The original is not overwritten; output is a new PNG. A zero-face result withholds export in this feasibility check. The model is not bundled. See [model setup](models/README.md). Only faces are covered at this stage; do not rely on the output for actual disclosure protection.

Use only one OpenCV wheel in the environment. If both GUI and headless wheels were installed previously, uninstall both and reinstall the headless version before running the tests.

## Run the initial text-redaction check

```powershell
python -m pip install -r requirements.txt
python scripts/make_text_sample.py
python -m pytest -q
python -m parda.text_demo local/text-test.png outputs/text-redacted.png
```

RapidOCR may download its models during first initialization. Use the synthetic sample for setup. This check attempts value-only masking on supported single-line labelled fields, using native OCR character boxes and a conservative pixel-gap check. Uncertain boundaries and unlabelled identifiers receive full-line masking. A recognized label without a localized value stops output. Labelled English names, student IDs and addresses are also verified on a fictional sample. The text-only check does not handle split OCR lines, arbitrary names and addresses, faces or category overrides. Inspect the exported image locally for missed regions; do not treat it as a privacy guarantee.

## Combined image and disclosure controls

```powershell
python scripts/make_combined_sample.py
python -m pytest -q
python -m parda.image_demo local/combined-test.png outputs/combined-public.png
python -m parda.image_demo local/combined-test.png outputs/combined-custom.png --profile custom --retain phone --confirm-retain
```

The first command uses the two existing local sample images. Public mode masks all seven implemented categories (face, CNIC, phone, email, labelled name, student ID and address); custom starts with all concealed and permits explicit, confirmed retention of selected categories. A retained category can still be covered by another selected overlapping mask. Detected and selected counts are printed without recognized values. A zero-selected-detection result withholds export in this CLI. Strict whole-card mode is deferred. Review both outputs locally. The initial combined phone regression was resolved using confidence-triggered OCR recovery; see [project status](docs/project-status.md) for the measured results.

## Labelled identity fields

```powershell
python scripts/make_identity_sample.py
python -m pytest -q
python -m parda.image_demo local/identity-test.png outputs/identity-public.png
python -m parda.image_demo local/identity-test.png outputs/identity-custom.png --profile custom --retain name --retain student_id --confirm-retain
```

The new fictional text-only fixture checks six sensitive text categories without replacing the original combined regression image. Names, student IDs and addresses are recognized through supported English labels on the same OCR line. General entity recognition, split labels and values, multi-line addresses and unsupported layouts are not covered. CLI counts distinguish selected value-only regions and uncertain-boundary full-line fallbacks; review both labels and all value pixels. Inspect both outputs; the six fields passed the initial local sample check.

## Proposed scope

- Images: detect and mask selected sensitive regions, then export a new image.
- Recorded video: process frames and export a redacted copy without audio by default.
- Live camera: show processed frames from a laptop camera. A separate protected audience feed is a later integration; other applications are not intercepted automatically.
- Detection: faces, phone numbers, CNIC numbers, email addresses, and selected student identifiers. Pretrained plate detection and a consent-based local session face allowlist are planned. Dedicated whole-card detection is future work. English-language name and address recognition will initially be limited to supported labels and formats.
- Controls: choose categories to conceal, change masking style, and apply a named or custom disclosure policy. Preserve non-sensitive field labels when value boundaries can be localized reliably; the provisional implementation uses full-line fallback when geometry is uncertain. Review the processed output before export. Advanced region-level editing is deferred.

Detection is automatic for enabled categories. A user may intentionally keep a field visible, but changing a setting is not evidence of authorization to disclose someone else's information. Uncertain detections and unsupported formats remain a privacy risk.

## Documentation

| File | Purpose |
| --- | --- |
| [Project brief](docs/project-brief.md) | Problem, users, scope and success criteria |
| [Requirements](docs/requirements.md) | Functional and quality requirements |
| [Architecture](docs/architecture.md) | Proposed components, data flow and decisions |
| [Privacy notice](PRIVACY.md) | Planned handling of media and logs |
| [Governance](docs/governance.md) | Disclosure rules, accountability, policy references |
| [Evaluation plan](docs/evaluation.md) | Experiments, metrics and test cases |
| [Development plan](docs/development-plan.md) | Implementation milestones and release criteria |
| [Deployment](docs/deployment.md) | Planned local browser setup and privacy boundaries |
| [Security](SECURITY.md) | Reporting failures without sharing private data |
| [Third-party resources](THIRD_PARTY.md) | Candidate dependencies and licensing checks |
| [Project status](docs/project-status.md) | Current progress and next milestone |
| [Decisions](docs/decisions.md) | Architecture decisions and rationale |
| [Contributing](CONTRIBUTING.md) | Development and review conventions |
| [Example policy](config/policies.json) | Policy data; only public/custom and seven categories are implemented |

## Development target

The initial target is CPU-based inference on consumer hardware, with a compatible camera for live input. Training may use a separate GPU-enabled environment and permitted data. Minimum hardware requirements and throughput targets will be established through reproducible benchmarks. The initial face-only implementation targets Python 3.12 and OpenCV 5.1. Neural OCR is integrated; a small self-assessment MLP has been trained in Colab; its experimental NumPy integration requires local verification.

## Safety and release boundaries

Use synthetic, visibly marked identity documents and authorized sample media for development and public demonstrations. Do not commit original personal documents, captured faces without permission, raw OCR output or local logs. Cite reused code, models and datasets, and report measured results and known limitations.

Parda is a research prototype, not a certified anonymization service or a substitute for a publication review. Licensing for the integrated project will be selected after dependency and model checks.

## Train document self-assessment

See [training instructions](training/README.md) to collect numeric outcomes from actual local redaction and train the small MLP in Colab. No personal media is required. The optional experimental governance gate is implemented for fictional text-only public documents; the bundled artifact passed independent NumPy reference-score checks; Windows CLI verification remains pending. It is not a validated privacy guarantee.

The reviewed synthetic-only trained weights are bundled at `models/document_risk.json`. From a fresh clone or updated repository, run:

```powershell
python -m parda.image_demo local/identity-test.png outputs/identity-risk-v1.png --risk-model models/document_risk.json
```

The experimental gate withholds export if the ANN or rule flags risk. It rejects custom policies and detected portraits rather than claiming an evaluated score outside its domain. No output file is expected for a withheld result. The original CLI without this option remains an ungoverned feasibility check, not a privacy guarantee.

## Surveillance still-image test

Follow [plate model setup](models/README.md#plate-detector-experimental), then put an authorized vehicle photo in `local/plate-test.jpg` and run:

```powershell
python -m parda.surveillance_demo local/plate-test.jpg outputs/plate-public-v1.png
```

Public mode masks detected faces and plate candidates, not text. No plate characters are recognized; no ANN score is claimed. Plate candidate counts can include overlapping boxes. Review the image for every visible plate and face; no output when neither detector finds anything or on known error. Short-video surveillance integration is implemented; see below.

## Short CCTV video test

Use a short authorized constant-frame-rate MP4, preferably 5–10 seconds at 640x480 or 720p. With both detectors installed:

```powershell
python -m parda.video_demo local/cctv-test.mp4 outputs/cctv-public-v1.mp4
```

Every decoded frame runs face and plate detection; no document OCR or ANN. By default zero-detection frames become black placeholders, preserving nominal CFR duration. Known errors stop export. Video-only MP4 encoding does not copy audio; output is decoded before publication to check frame count, dimensions and FPS. Review the entire video and verify audio absence separately. Limits: 60 seconds, 1800 frames, 60 FPS, at most 1920x1080 pixels, even dimensions. Variable-frame-rate timing is not supported. Same-directory hard-link publication requires a compatible filesystem (e.g. NTFS). No new dependency.

## Presenter session feasibility

See [SFace model setup](models/README.md#presenter-comparison-experimental). Use a local consenting presenter's clear reference photo and a separate authorized test photo:

```powershell
python -m parda.presenter_demo local/presenter.jpg local/presenter-test.jpg outputs/presenter-v1.png --confirm-consent
```

Only one eligible confident match may remain visible; all other detected faces are masked. Ambiguous matches and comparison errors conceal faces. No persistent enrollment or biometric database. No document OCR or ANN in this mode. Review every output; this is not identity authentication and native comparison is not yet verified.

### Smooth local-review CCTV draft

The first 923-frame run withheld 377 frames, causing visible blackouts. For authorized test footage only, generate a clearly marked local review copy:

```powershell
python -m parda.video_demo local/cctv-test.mp4 outputs/cctv-review-v2.mp4 --review-copy
```

Both detectors still run on every frame. Successfully scanned zero-detection frames remain visible, all detected regions are masked, and every output frame bears a local-review warning. The draft may expose missed faces or plates, including in zero-detection frames. Do not publish it without checking and correcting missed redactions. Real processing errors still abort export; the default strict placeholder behavior is unchanged. Temporal detection flicker is not yet solved.

### Investigate missed plates and false detections

Optional `--detail-plates` scans the whole frame plus four overlapping crops for large images. It preserves all baseline boxes, so it can improve small-plate recall but cannot remove baseline false positives and is slower. For a local unverified review draft:

```powershell
python -m parda.video_demo local/cctv-test.mp4 outputs/cctv-detail-v3.mp4 --review-copy --detail-plates
```

Before a full rerun, compare detector-specific overlays at representative timestamps:

```powershell
python -m parda.video_probe local/cctv-test.mp4 --seconds 10 16 27.3 27.5 --output-dir local/video-probe-v1
```

Orange boxes are YuNet faces, cyan boxes are YOLOX plate candidates. Both baseline and detailed overlays contain original unredacted visual content; keep them local. This is a diagnostic only. Do not filter square boxes globally: legitimate plates can be square or foreshortened. Temporal tracking, false-positive rejection and native detailed-mode evaluation remain pending.

### Experimental RT-DETR plate comparison

After downloading the alternative model to models/plate_rtdetr.onnx (see model setup), compare the same source frames:

```powershell
python -m parda.video_probe local/pakistan-cctv.mp4 --seconds 7.5 17.5 20 22.5 --rtdetr --output-dir local/rtdetr-probe-v1
```

Outputs are unredacted local diagnostics. The provisional .08 threshold can be changed with --rtdetr-threshold; scores are not calibrated. If full-scene diagnostics are acceptable, use --rtdetr with video_demo for a local review draft. YOLOX remains default. --detail-plates also works with the alternative but increases inference cost. Review missed plates and faces; no tracking or face improvements claimed.

### Experimental temporal mask stabilization

For local video review, use:

```powershell
python -m parda.video_demo local/pakistan-cctv.mp4 outputs/pakistan-stable-v4.mp4 --review-copy --rtdetr --stabilize
```

Both detectors still run on every frame. Short-gap motion matching may preserve masks for up to eight consecutive missed frames. Ambiguous or low-quality matches are discarded; fresh boxes are always retained. This does not guarantee continuous coverage, and can propagate false positives or drift. No persistent tracking data. Inspect the full output locally. The default pipeline is unchanged; the option requires no new package or model.


Tracking now excludes oversized regions from propagation (area above 1% of frame, subject to a 1024-square-pixel minimum allowance, or either dimension above 25% of the frame). Fresh detections still receive masks. This limits prolonged false masks in wide scenes but may reduce continuity for close objects. It does not correct fresh false positives or guarantee redaction.

## Browser workspace

```powershell
python -m pip install -r requirements.txt
python -m web.app
```

Open http://127.0.0.1:7860. Five workspaces: Images, Video, Live camera, Presenter, Model.

- **Images:** choose Documents & portraits for labelled fields and faces, or Faces & number plates for surveillance photos. The latter reuses the existing RT-DETR (default) or YOLOX plate detector without OCR or ANN. The result panel displays the redacted PNG separately; optional private before/after comparison is below it. When no selected region is detected or governance withholds, the reason is shown above the empty result and no export is created. ANN opt-in remains restricted to fictional text-only public documents.
- **Video:** bounded MP4 export with RT-DETR (default) or YOLOX and optional stabilization and continuous review. The original verified processed download is published first. A separate H.264 browser preview is generated from that file using the FFmpeg executable provided by imageio-ffmpeg, then checked for frame count, dimensions and FPS. If preview encoding fails, the download remains available to open locally. No audio is copied; the source file is not used by the preview encoder.
- **Live camera / Presenter:** sampled document review and explicit local self-enrollment. Changing pages stops capture and clears enrollment. Document switches apply on Start. On Windows the default reader tries DirectShow, then Media Foundation, and performs open, configure, read and release on its own thread. Start checks whether a valid capture is available, then displays the first protected result as soon as inference completes. Failure shows a camera-specific message instead of raw media. If unavailable, close other camera applications, check Windows privacy permissions for desktop apps, and try another device index.
- **Model:** charts actual retained synthetic training data, not simulated accuracy.

Exports live under outputs/workspace; Gradio may cache local uploads and previews. Do not share originals or unverified results. The browser preview dependency is installed through the same requirements file; no new model or remote inference is required. Native Windows and browser-render checks remain pending.

Camera preview uses a latest-frame reader and independent inference worker. Browser polling targets up to 12.5 updates/second; displayed processed FPS depends on inference, capture and browser overhead. No unprocessed interim frames or skipped redaction steps. For native camera driver compatibility, set `$env:PARDA_LEGACY_CAMERA = "1"` before launch to bypass the capture reader; unset with `Remove-Item Env:PARDA_LEGACY_CAMERA -ErrorAction SilentlyContinue` to restore the default. Native driver stalls can delay release; no 30 FPS guarantee.
