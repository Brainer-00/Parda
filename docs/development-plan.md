# Development plan

## Milestones

| Milestone | Exit criterion | Indicative hands-on effort |
| --- | --- | ---: |
| M0: foundations | Repository, reviewed requirements, policy example, license checklist | 1–2 h |
| M1: image feasibility | YuNet + neural OCR on a consumer CPU, one synthetic card, opaque image export, measured latency | 3–5 h |
| M2: policy and media | Category overrides, tests, short video output, processed live preview | 5–8 h |
| M3: custom detector | Permitted dataset, custom detector training notebook, held-out evaluation, local inference | 5–10 h |
| M4: integration | Review workflow, audit summaries, UI, failure tests and results | 5–8 h |
| M5: release | Reproducible setup, attribution, sample assets, documentation and release review | 2–4 h |

These are planning estimates, not a commitment. Total 21–37 hours excluding unattended training, downloads or extensive debugging. Dataset and live OCR performance are the main uncertainties. If they become blockers, deliver a reliable image workflow and a lower-rate protected camera preview before adding advanced integration.

## First implementation task

Run a small local Python feasibility script with a compatible local camera and a clearly fictional card. Measure face inference and OCR latency separately, verify coordinates and opaque masking, and confirm the process works without uploading frames. Use the findings to choose Python/package versions and whether optimization is necessary. Avoid building the final dashboard until the core pipeline is proven.

## Contribution workstreams

- Product: requirements, workflows and disclosure controls.
- Models: dataset provenance, architecture, training, evaluation and failure analysis.
- Engineering: media pipeline, interface, local performance and reproducible setup.
- Governance: policy presets, privacy notice, risk register and audit evidence.

Contributors should record actual changes and review decisions. Workstreams are not assigned roles.
