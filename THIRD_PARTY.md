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
