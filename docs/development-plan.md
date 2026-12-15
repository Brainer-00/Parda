# Development plan

The release targets three technical elements: neural detection, learned self-assessment of disclosure risk, and policy-driven governance. Image, recorded video, live camera and a web interface are required. The hosted demonstration must have a verified HTTPS link in the README. Hosted and local processing have different privacy boundaries.

| Milestone | Exit criterion |
| --- | --- |
| M0: foundations | Requirements, policy examples and license checklist. Complete. |
| M1: image feasibility | Local face and OCR inference, opaque image export, measured latency. Initial fixtures passed. |
| M2: policy and media | Verified category overrides, short audio-free video output, processed live preview. Image controls passed; media pending. |
| M3: custom neural models | Card/plate detector and small disclosure-risk MLP trained on permitted data; reproducible notebooks, held-out results and local inference. Pending. |
| M4: web and governance | Local browser UI for image/video/camera, review and manual masks, risk-based decisions, audit summaries, failure tests and responsive controls. Pending. |
| M5: release | Reproducible local setup, license review, CI, hosted HTTPS demo, documented privacy boundaries, measured evaluation and verified link. Pending. |

## Immediate sequence

Implement recorded video before camera. Process every exported frame in the full-category mode; do not reuse stale text masks on newly captured frames. Start with bounded short clips and visible progress. For full-category live mode, process fresh frames at a measured lower rate, withhold failed frames, and never fall back to raw output.

Add the browser interface in `web/` after the media adapters work; keep model and policy logic in `parda/`, tests and synthetic fixtures in `tests/`, training notebooks in `training/`, and deployment configuration in `deploy/`. Move fixture generators only with their callers and documentation. Preserve the working Python baseline.

Train and evaluate the card/plate detector and the self-assessment MLP before release. The MLP predicts incomplete required redaction from runtime-available features; labels come from actual pipeline outcomes against annotated regions. Compare to a confidence-rule baseline and measure false-safe decisions. Integrate conservative masking or withheld output via the governance engine. A rule-based OCR retry alone is not the learned model.

See [deployment](deployment.md) for hosting options. No release is complete until the required modes, safety boundaries and model results are tested. The scope does not imply universal detection or production-grade anonymization.

## Contribution workstreams

- Product: requirements, workflows and disclosure controls.
- Models: dataset provenance, training, held-out evaluation and failure analysis.
- Engineering: media, browser interface, deployment and reproducible setup.
- Governance: policy rules, risk actions, privacy notices and audit evidence.

Record actual contributions, measured results and review decisions. Keep personal development details out of the public repository.
