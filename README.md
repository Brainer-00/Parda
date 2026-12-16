<p align="center"><img src="docs/assets/parda-brand.svg" alt="Parda — Privacy before publication" width="820"></p>

# Parda

Local, policy-driven visual privacy redaction for images, recorded video and camera previews. Parda combines pretrained neural detectors, neural OCR, sensitive-field rules, opaque masking and an experimental trained ANN that assesses document-redaction risk. It runs on the operator's computer, not a hosted inference service.

**Academic prototype, not a certified anonymizer.** Review every output. The system can miss details, and a successful scan does not establish that the content is safe.

## Run locally

From the repository root with Python 3.12 and an active virtual environment:

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python -m support.web.app
```

Open http://127.0.0.1:7860. Download the required external ONNX models once, following [model setup and checksums](models/README.md). Existing local weights and the virtual environment can be reused after pulling updates. Use one OpenCV wheel (headless), one local browser tab, and no public sharing. The trained document ANN is already bundled.

| Workspace | Processing |
| --- | --- |
| Images · Documents & portraits | Faces, CNIC, names (including guardian fields), student/registration IDs, phone, email, supported address and emergency-contact fields. Category toggles, separate result, private comparison, PNG export. |
| Images · Faces & number plates | YuNet and RT-DETR or YOLOX; no document OCR or ANN. |
| Video | Face/plate inference on every frame; optional temporal stabilization and local review copies. Verified silent MP4 download and separate H.264 browser preview. Cancel, Reset, changing upload or settings cancels an in-flight job. |
| Live camera | Local processed document samples; same field association and policy as still images. Start applies selected settings. |
| Presenter | Explicit session-only self-enrollment; mask other detected faces. Experimental matching, not authentication. |
| Model | Actual first ANN's training loss and held-out evaluation. |

Use short authorized CFR videos (preferably 5–10 seconds, 640×480 or 720p). Limits: 60 seconds, 1800 frames, 60 FPS, even dimensions, at most 1920×1080 pixels, 150 MB browser upload. Processing speed depends on the CPU and model. Cancellation is cooperative: the current native inference must return before its worker exits. No incomplete output is published; completed downloads are not deleted by Reset.

## What the neural network project does

```mermaid
flowchart LR
    A[Local image or frame] --> B[Neural face/plate detection]
    A --> C[Neural OCR]
    C --> D[Field classification and spatial association]
    B --> E[Region candidates]
    D --> E
    E --> F[Governance policy]
    F --> G[Opaque raster mask]
    G --> H[Review / export]
    G --> I[Optional document ANN + rule]
    I --> H
```

Document OCR recognizes supported English labels and associates nearby value boxes either beside or below them. It preserves recognized field labels when it can safely localize values; mixed or uncertain same-line matches use opaque full-line masking. An unresolved selected label withholds still-image output; camera review reports unresolved labels and masks other findings. Emergency-contact name and phone fragments can overlap, so one selected mask may conceal both. This is bounded layout association, not general named-entity recognition or multilingual OCR.

The independent governance layer uses `config/policies.json`: default **public** conceals all seven document categories; **custom** permits deliberate retention. Surveillance applies a separate face/plate policy. Known failures stop output rather than substitute raw content.

### Trained self-assessment

An 8 → 16 → 8 → 1 MLP (289 parameters) was trained in Colab on 96 annotated synthetic text-document outcomes and runs locally with NumPy. The historical 20-sample test set contained two incomplete redactions: the ANN caught both, but permitted only 3/20 outputs. The combined rule + ANN matched that outcome. This is an experimental conservative gate, not general accuracy. It is restricted to fictional text-only public documents, with expanded layout detections, custom policies, and detected portraits withheld as outside its evaluated domain. Weights and historical report are unchanged.

See [training](training/README.md), [evaluation](docs/evaluation.md), and [recorded results](docs/project-status.md).

## Source organization

| Directory | Contents |
| --- | --- |
| `parda/` | Core implementation: neural detectors, OCR/PII classification, field geometry, policy, masking, image/video/live pipelines, presenter matching, ANN inference. CLI demo modules remain available. |
| `training/` | Synthetic outcome collection and Colab ANN training notebook. |
| `models/` | Bundled ANN weights/report and setup manifest for external weights. |
| `config/` | Executable document governance policy. |
| `support/` | Local browser interface, tests and fictional demo generators. |
| `docs/` | Architecture, design decisions, recorded experiments, requirements, evaluation and deployment. |

### Presentation fixtures

Generate fictional rather than real identification documents:

```powershell
python -m support.fixtures.make_identity_sample
python -m support.fixtures.make_split_card
```

Upload `local/identity-test.png` and `local/split-card.png` in Documents & portraits. Keep the optional risk assessment off for the split-layout test. Review the processed result and check that value pixels are hidden and field labels remain readable where geometry allows. Use an authorized short MP4 for surveillance and a consenting participant in presenter mode.

Other CLI experiments, video probes, camera troubleshooting and cleanup instructions are in [deployment](docs/deployment.md). See [privacy](PRIVACY.md), [governance](docs/governance.md), [architecture](docs/architecture.md) and [third-party provenance](THIRD_PARTY.md).

## Verification and limitations

Latest Linux pinned-dependency regression suite: **217 passed**, including native RapidOCR on fictional split-layout images at two resolutions, annotated value/label pixel checks, cancellation and replacement, real MP4/H.264 encode/decode, simulated camera lifecycle and real Gradio event serialization. Native Windows camera/browser and real-media regression remain to be checked. Earlier user demonstrations are recorded in [project status](docs/project-status.md).

Small, blurred, rotated, handwritten, unsupported or Urdu-script values may remain visible. Date of birth, blood group, signatures and whole-card detection are outside the selected seven categories. Plate and face detection can miss objects, mistake background objects, or flicker; temporal stabilization is not a guarantee. A review copy may preserve successfully scanned empty frames, and a local camera preview does not protect other applications. Exports, original upload caches and diagnostic files are local but must still be safeguarded. Do not commit private media.
