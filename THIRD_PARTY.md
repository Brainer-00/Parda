# Third-party resources and licensing checklist

The following are candidates, not bundled dependencies. Before adoption record the exact version, source, license, weights license, dataset terms, and any redistribution or attribution obligations. Do not assume a repository license covers its data or model artifacts.

| Resource | Intended use | Source |
| --- | --- | --- |
| OpenCV YuNet | Lightweight face detector | https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet |
| RapidOCR | Neural OCR and text coordinates | https://github.com/RapidAI/RapidOCR |
| ONNX Runtime | CPU inference | https://github.com/microsoft/onnxruntime |
| Ultralytics | Candidate training implementation | https://github.com/ultralytics/ultralytics |
| ALPR-Pakistan | Candidate plate detection resource; verify permissions before reuse | https://github.com/Fahad-H36/ALPR-Pakistan |
| Presidio | Optional inspiration for PII recognizers | https://github.com/microsoft/presidio |
| Gradio | Local interface | https://github.com/gradio-app/gradio |

Ultralytics has AGPL and commercial licensing options; if selected, review obligations for the intended distribution and choose a compatible project license. No final repository license is selected at this stage. No external source code, model weights, or datasets are included in this starter.

## Initial implementation

The face-only CLI uses OpenCV and NumPy; pytest is used for synthetic unit tests. Candidate package versions are recorded in requirements.txt and pending full verification. YuNet's 2026 May dynamic-input ONNX artifact is downloaded separately from OpenCV Zoo, whose YuNet directory uses the MIT license (see models/README.md). No external weights or sample face photographs are redistributed in the repository.

RapidOCR and ONNX Runtime are added for the OCR feasibility check; model assets are fetched by the dependency during setup rather than redistributed. Confirm exact model provenance and terms before packaging a release. The sample generator creates synthetic text locally.

## Plate feasibility candidate

- Code reference: https://github.com/faisalthaheem/open-lpr (Apache-2.0). Model card: https://huggingface.co/faisalthaheem/open-lpr-models (Apache-2.0 stated for weights). Use only the detector `plate_yolox_tiny_640.onnx`, pinned upstream revision `detector-2026.10.1`; no recognition model. Source contract: `lpr_app/pipeline/stages/detect.py` (RGB float32 raw 0–255, centered 640 letterbox, decoded center/size and confidence output). Parda implements its own adapter. Dataset provenance and underlying rights require further review; do not redistribute external weights or training images. Local performance not yet verified.
- Open Image Models YOLOv9-tiny was considered; its code is MIT but separate plate-weight terms were not established in this review. Not adopted.

Presenter candidate: OpenCV Zoo SFace, https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface (directory explicitly Apache-2.0 including model files). Uses the float32 December 2021 ONNX model downloaded locally and checked against its Git LFS SHA-256. Training data provenance and native compatibility remain under review; no external weights or biometric examples redistributed.

Alternative plate candidate: https://huggingface.co/Topurrra/rtdetr-license-plate-detection-onnx, revision aecb24a78e31cea03f59b83156d55dde84f20d94, model card declares Apache-2.0. Local experimental use only until source weights/training-data provenance and distribution obligations are reviewed. No external weights redistributed.

## Browser-compatible video preview

`imageio-ffmpeg==0.6.0` (https://github.com/imageio/imageio-ffmpeg, BSD-2-Clause for the Python wrapper; https://pypi.org/project/imageio-ffmpeg/0.6.0/) supplies a platform-specific FFmpeg executable when installed from a wheel. The tested Linux x86-64 wheel includes FFmpeg 7.0.2 with GPL-enabled libx264; its executable reports GPL v3 or later. Windows binary/license details should be checked with `imageio_ffmpeg.get_ffmpeg_exe()` and `ffmpeg -L` on the actual installation. Parda invokes the executable as a separate local process, does not commit or redistribute its binary, and encodes only the already processed video. Review applicable FFmpeg and H.264 obligations before distributing a packaged release. No new external weights or data.

## Public test media

The four documents in `sample_media/documents/` are project-generated fictional fixtures. The two clips in `sample_media/video/` are short, silent excerpts supplied by the maintainer, who confirmed permission to include them with visible plates for public testing. The clips' original source/license was not independently established; inclusion does not assert broader redistribution rights. See [sample provenance](sample_media/README.md).
