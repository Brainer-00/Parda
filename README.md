<p align="center"><img src="docs/assets/parda-brand.svg" alt="Parda — Privacy before publication" width="820"></p>

# Parda

A local, policy-driven visual privacy system for documents, photographs, video and camera previews. It combines pretrained neural detectors, neural OCR, field-aware opaque masking and an experimental trained neural network for document-redaction risk assessment.

**Academic prototype — review all results before sharing.** Parda does not certify anonymity, and missed detections are possible.

## Preview

![Actual native OCR output on a fictional split-layout identity document: original and redacted](docs/assets/document-redaction.png)

*Fictional example processed by the native OCR pipeline. Supported field labels remain visible where localization permits; selected values are masked. No real identity data is used.*

![Training and validation loss from the bundled ANN training report](docs/assets/ann-training.svg)

*Actual recorded training and validation loss, not a simulated performance graph.*

## Workspaces

| Mode | Function |
| --- | --- |
| Images | Document fields and portraits, or faces and number plates. Independent result, comparison and PNG download. An incomplete result may appear as a watermarked local preview; its download is withheld. |
| Video | Face and plate masking per frame, optional stabilization, verified silent MP4 and separate H.264 playback preview. |
| Live camera | Field-selective document preview, or faster all-text masking that also conceals labels. |
| Presenter | Explicit, temporary self-enrollment; other detected faces are masked. |
| Model | Real ANN loss history, model parameters and held-out evaluation, loaded from bundled artifacts. |

Navigate freely while a task runs. The sidebar identifies the active section and processing stage. Starting another task requires confirmation; the old worker must finish cancelling before the new one starts. Resetting or editing the active workspace's input/settings cancels its work. Camera preview uses a bounded latest-frame pipeline and protected JPEG streaming, without queueing stale frames.

## Setup (Windows, PowerShell)

Install [Python 3.12](https://www.python.org/downloads/) and [Git](https://git-scm.com/downloads). From your projects directory:

```powershell
git clone https://github.com/Brainer-00/Parda.git
cd Parda
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force models, local, outputs
```

Download the face detector, presenter embedding model and default plate detector:

```powershell
Invoke-WebRequest "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx" -OutFile "models/face_detection_yunet_2026may.onnx"
Invoke-WebRequest "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx" -OutFile "models/face_recognition_sface_2021dec.onnx"
Invoke-WebRequest "https://huggingface.co/Topurrra/rtdetr-license-plate-detection-onnx/resolve/aecb24a78e31cea03f59b83156d55dde84f20d94/plate_rtdetr.onnx" -OutFile "models/plate_rtdetr.onnx"
Get-FileHash models/*.onnx -Algorithm SHA256
```

See [model setup](models/README.md) for checksums, upstream provenance and the optional YOLOX plate detector. The ANN weights are bundled. Existing installations can reuse their downloaded models and virtual environment. Internet is needed for the initial downloads; the app runs on localhost.

```powershell
$env:OPENCV_FORCE_DNN_ENGINE = "4"
python -m pytest -q
python -m support.web.app
```

Open **http://127.0.0.1:7860** in one local browser tab. Stop the camera/task and press Ctrl+C in the terminal when finished. See [troubleshooting and CLI demos](docs/deployment.md) if needed.

## Quick demo — ready-to-use test media

All samples are included in [`sample_media/`](sample_media/README.md) so no private ID or extra download is needed.

| Documents & portraits | Video |
| --- | --- |
| [Student card front](sample_media/documents/student-card-front.png) | [Parking CCTV](sample_media/video/parking-cctv.mp4) |
| [Student card back](sample_media/documents/student-card-back.png) | [Pakistan traffic](sample_media/video/pakistan-traffic.mp4) |
| [CNIC-style fictional card](sample_media/documents/identity-card.png) | Both: 8 s, silent, 960×540, 15 FPS |
| [Jane Doe biodata form](sample_media/documents/jane-doe-biodata.png) | Use RT-DETR or YOLOX |

- For documents, enable all categories and leave risk assessment off for these expanded layouts.
- For video, switch to Model during processing, then return to Video for the completed result.
- For camera modes, try detailed and fast all-text options; enroll a consenting presenter only.

The four document samples use entirely fictional identities and clearly invalid ID numbers. The videos are authorized testing excerpts; no original private document scans or audio are included. See the [sample guide](sample_media/README.md) for expected results and provenance.

## Neural networks and governance

YuNet detects faces; SFace compares presenter embeddings; RT-DETR (or YOLOX) detects plates; RapidOCR detects and recognizes text. Field geometry associates supported English labels with values. The independent [governance policy](config/policies.json) controls which regions are concealed; default public policy selects all seven categories. Opaque masks replace detected pixels rather than merely blurring them.

The project's trained 8 → 16 → 8 → 1 MLP has 289 parameters and was trained in Colab on 96 annotated fictional text-document outcomes. On the historical 20-sample test set, the ANN caught both incomplete masks but falsely withheld 15 of 18 successful masks; only 3/20 were permitted. Its conservative gate is experimental and restricted to the evaluated fictional text-only public-policy domain. The Model workspace displays the historical report, not live accuracy.

[Training notebook and instructions](training/README.md) · [Evaluation](docs/evaluation.md) · [Governance](docs/governance.md) · [Architecture](docs/architecture.md)

## Repository

| Path | Contents |
| --- | --- |
| `parda/` | Core inference, policies, OCR, masking, media and ANN |
| `support/web/` | Local Gradio workspace |
| `support/tests/` | Regression tests |
| `support/fixtures/` | Fictional demo generators |
| `sample_media/` | Fictional documents, authorized short surveillance clips and test instructions |
| `training/`, `models/` | ANN training, artifacts and external-model setup |
| `docs/`, `config/` | Documentation and executable governance policy |

## Verification and limitations

**238 regression tests passed.** See [release verification and recorded experiments](docs/project-status.md). The tests cover actual native RapidOCR on fictional cards, PNG and MP4/H.264 processing, camera lifecycle with simulated capture, Gradio event serialization, task conflict handling and ANN report validation. Physical Windows webcam speed, browser rendering and real-media recall require the operator's final hardware check.

Detailed OCR is CPU-intensive; fast all-text mode trades field selection and label preservation for speed. Neither mode guarantees real-time FPS. Small, blurred, rotated, handwritten, unsupported or Urdu-script fields may be missed. Date of birth, blood group and signatures are outside the seven supported categories. A review preview may contain missed sensitive details. Keep personal originals, partial previews and outputs local; only the expressly authorized public test clips and fictional documents belong in the repository.

[Privacy notice](PRIVACY.md) · [Security](SECURITY.md) · [Third-party provenance](THIRD_PARTY.md)
