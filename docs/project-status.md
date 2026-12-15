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

The combined image CLI, reusable pipeline and public/custom policy resolution are implemented. Seven additional synthetic tests cover combined masking, retention, overlapping masks, explicit confirmation and failure propagation. The combined inference and new tests are pending verification.

Next:
1. Generate the combined fixture from the two existing local sample files.
2. Run the expanded suite (18 tests expected), then compare public and confirmed custom outputs; verify that retaining phone does not affect face, CNIC or email masking.
3. Record measured per-model latency and visual checks; add labelled name, student ID and address recognition.
4. Extend the same pipeline to video and local live preview. Full OCR at the observed latency is unsuitable for continuous high-frame-rate scanning; evaluate safer lower-rate document mode before optimization.

Card/plate detection, strict whole-card policy, persistent audit history, UI, custom neural training and neural self-assessment remain pending. Model and project licensing still require release review. No privacy guarantee is established.
