# Project status

Updated: 16 December 2026

## Current stage: M1 — image feasibility (in progress)

The face-only CLI, YuNet detector and opaque raster masking module passed an initial local image check. Three automated masking tests passed in 0.30 seconds; dependency reconciliation returned no broken requirements. A missing input file was rejected without an export. An authorized sample face photograph was subsequently masked and exported; visual inspection confirmed the face was covered in this sample. No inference latency or general accuracy results have been recorded.

The next implementation adds RapidOCR, structured PII recognizers (CNIC, Pakistani mobile numbers, email), a separate text-only CLI, a fictional sample generator and eight additional tests. The code is committed but the OCR runtime and new tests have not yet been verified locally.

## Next verification

1. Run the expanded unit tests and generate the fictional text image.
2. Initialize RapidOCR, run the text-only CLI and inspect output. Record per-category counts, OCR latency and missed fields.
3. Record YuNet model checksum and inference latency separately.
4. Combine detection modes, implement category-specific policies and verify masking precedence.

M1 remains in progress. Names, addresses, student IDs, video, camera support, custom detection and self-assessment remain pending. No privacy guarantee is established by the single successful sample.

## Open decisions

- OCR version and CPU inference performance.
- Detector training implementation, dataset permissions and project license.
- Exact supported text formats and quality thresholds.
- Private security reporting route before distribution of a runnable release.
