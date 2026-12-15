# Project status

Updated: 16 December 2026

## Current stage: M1 — image feasibility (in progress)

The repository contains the first face-only CLI, separate YuNet detector and opaque raster masking module, three synthetic masking tests, dependency manifest and model setup instructions. Python 3.12, OpenCV 5.1 and CPU ONNX Runtime imports were verified in a Windows development environment before code integration. Two OpenCV wheel variants were installed; the environment must be cleaned to use only the headless variant. The tests and neural model have not yet been run against this implementation.

## Next verification

1. Reconcile OpenCV installations and run `python -m pytest -q`.
2. Download the dynamic-input YuNet ONNX model from OpenCV Zoo; record its SHA-256.
3. Run the CLI on an authorized face photograph. Check the opaque mask visually and record detection latency and any missed faces.
4. Integrate neural OCR with synthetic structured text and measure latency separately.
5. Implement and test sensitive text classification and policy-controlled masking.

M1 remains incomplete until the model runs and results are documented. No OCR, video, camera, policy engine, trained custom detector or self-assessment ANN is implemented. A self-assessment model remains a later extension after the baseline is functional.

## Open decisions

- OCR version and CPU inference performance.
- Detector training implementation, dataset permissions and project license.
- Exact supported text formats and quality thresholds.
- Private security reporting route before distribution of a runnable release.
