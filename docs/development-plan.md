# Development plan

## Milestones

| Milestone | Exit criterion | Indicative hands-on effort |
| --- | --- | ---: |
| M0: foundations | Repository, reviewed requirements, policy example, license checklist | 1–2 h |
| M1: image feasibility | YuNet + neural OCR on local laptop, one synthetic card, opaque image export, measured latency | 3–5 h |
| M2: policy and media | Category overrides, tests, short video output, processed live preview | 5–8 h |
| M3: course model | Permitted dataset, custom detector training notebook, held-out evaluation, local inference | 5–10 h |
| M4: integration | Review workflow, audit summaries, UI, failure tests and results | 5–8 h |
| M5: release | Reproducible setup, attribution, demo assets, review and presentation | 2–4 h |

These are planning estimates, not a commitment. Total 21–37 hours excluding unattended training, downloads or extensive debugging. Dataset and live OCR performance are the main uncertainties. If they become blockers, deliver a reliable image workflow and a lower-rate protected camera preview before adding advanced integration.

## First implementation task

Run a small local Python feasibility script with the laptop camera and a clearly fictional card. Measure face inference and OCR latency separately, verify coordinates and opaque masking, and confirm the process works without uploading frames. Use the findings to choose Python/package versions and whether optimization is necessary. Avoid building the final dashboard until the core pipeline is proven.

## Four-person presentation workstreams

- Problem and product scenario: requirements, demo story and user controls.
- Neural networks: dataset, model architecture, training, evaluation and failure examples.
- Engineering: media pipeline, UI, local performance and reproducible setup.
- Governance: policy presets, privacy notice, risk register and audit evidence.

These are proposed presentation workstreams, not assigned development contributions. Record actual work and review participation accurately; every presenter should be able to explain the relevant implementation and limitations.
