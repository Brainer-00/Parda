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

A corrective change adds conservative field-label recognition even if OCR corrupts the value, and normalizes common Unicode dashes. Seven regression tests are added. Retest: 25 unit tests passed in 0.25 s, but the public combined sample still missed the phone number. Face, CNIC and email were detected and masked; face inference was 54.1 ms and OCR 2,885.2 ms. The public sample therefore still fails the expected coverage criterion. The underlying OCR output has not yet been inspected. Label-assisted recognition alone is insufficient for this fixture.

Next:
1. Inspect the neural OCR lines and confidence scores on the combined synthetic fixture and its text-only crop. Do not log OCR values from real media.
2. Identify whether the miss comes from detection, transcription, split lines, or classification; implement the smallest general corrective change and add a regression check.
3. Verify the phone is detected in both policy runs, selected for masking only in public, and visually concealed in public. Use new output paths.
4. Add labelled name, student ID and address recognition, then extend media processing. Full OCR at the observed latency is unsuitable for continuous high-frame-rate scanning.

Card/plate detection, strict whole-card policy, persistent audit history, UI, custom neural training and neural self-assessment remain pending. Model and project licensing still require release review. No privacy guarantee is established.

### OCR diagnostic and targeted recovery
The synthetic combined input produced an incorrect phone-line transcription with confidence 0.871; the text-only crop recognized the same phone field with confidence 1.0. The line was detected, so the observed regression is in transcription rather than a missing OCR box or a policy override. Incorrect orientation is plausible but not established. Implemented a provisional retry for unclassified lines below 0.95 confidence: crop the original line region and rerun recognition without the direction classifier, preserving original coordinates. Added three unit tests. Pending local verification on the combined fixture; expected suite count is 28. A retry can still fail, and the cutoff is a heuristic, not a calibrated privacy guarantee. No broader accuracy claim is made.
