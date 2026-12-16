# Development plan

## Local demonstration release (current scope)

The required technical elements are neural detection, a trained self-assessment ANN, and policy-driven governance. Keep the verified image pipeline and seven supported categories. Deliver short-video processing, a processed camera preview, and one local browser interface. The demonstration targets document privacy, surveillance redaction and a session-based presenter allowlist. No hosting or database is required.

| Step | Exit criterion |
| --- | --- |
| Image baseline | Initial fixtures and 41 tests passed. |
| Media | Short audio-free redacted video; camera face mode and low-rate document preview. |
| Document values | Provisional character geometry and conservative fallback implemented. Verify native OCR, annotated value coverage and label preservation before collecting ANN training outcomes. |
| Pretrained additions | Evaluate a lightweight plate detector for surveillance mode and local SFace comparison for a consent-based session allowlist. Initial native feasibility passed; held-out performance remains unverified. |
| Self-assessment | Small MLP trained on real redaction outcomes from annotated synthetic examples; held-out evaluation against a rule baseline. |
| Governance | Public/custom categories, confirmed overrides, risk-driven proceed/withhold decision, and session summary. |
| Web interface | Local Gradio interface for images, video and camera; preview, policy controls, risk explanations and download. |
| Demo release | Test on a second laptop, document setup, model provenance, measured results, and limitations. |

Process each exported frame in full-category video mode. A reduced-frame-rate output is acceptable if clearly labelled and duration is preserved. Never substitute unprocessed frames or reuse stale text masks on changed frames. Keep fast face-only and low-rate full-category camera modes visibly distinct.

Train the risk-estimation MLP in a reproducible Colab notebook. Extract runtime features and labels from actual redaction coverage on annotated fictional examples. Split by source/template, compare with confidence rules, report misses and false-safe decisions, and do not claim calibration without evidence. No additional object detector training is required for this release. Validate the risk model for the document mode first; use clearly labelled rule-based monitoring in other modes unless the ANN has been evaluated there.

Keep Python inference in `parda/`, interface files, tests and synthetic fixtures under `support/`, and training material in `training/`. Reuse existing modules; avoid new infrastructure. Preserve model setup and licensing checks.

Deferred: dedicated whole-card detector, custom object-detector training, strict whole-card mode, advanced manual region editing, persistent audit database, virtual camera, cloud hosting, accounts, and arbitrary multilingual entity recognition. These are future work, not implemented features. The local demo remains a research prototype with possible missed detections.

Record actual results and update relevant documentation with each milestone. Keep personal development details out of the public repository.
