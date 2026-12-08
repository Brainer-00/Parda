# Parda

Local visual redaction for photographs, recorded video and live camera feeds.

Parda is a local-first tool under development for policy-driven visual redaction. It is intended for people preparing visual material for an audience: for example, a university media team publishing a registration tutorial, or a content creator demonstrating paperwork on camera. The objective is to conceal personal information without removing the useful parts of the material.

**Status:** Planning / pre-implementation. No working application, trained weights or measured results are included in this initial repository.

## Proposed scope

- Images: detect and mask selected sensitive regions, then export a new image.
- Recorded video: process frames and export a redacted copy without audio by default.
- Live camera: show processed frames from a laptop camera. A separate protected audience feed is a later integration; other applications are not intercepted automatically.
- Detection: faces, identity cards, vehicle plates, phone numbers, CNIC numbers, email addresses, and selected student identifiers. English-language name and address recognition will initially be limited to supported labels and formats.
- Controls: choose categories to conceal, change masking style, and apply a named or custom disclosure policy. The image/video review screen should also permit local region-level corrections before export.

Detection is automatic for enabled categories. A user may intentionally keep a field visible, but changing a setting is not evidence of authorization to disclose someone else's information. Uncertain detections and unsupported formats remain a privacy risk.

## Documentation

| File | Purpose |
| --- | --- |
| [Project brief](docs/project-brief.md) | Problem, users, scope and success criteria |
| [Requirements](docs/requirements.md) | Functional and quality requirements |
| [Architecture](docs/architecture.md) | Proposed components, data flow and decisions |
| [Privacy notice](PRIVACY.md) | Planned handling of media and logs |
| [Governance](docs/governance.md) | Disclosure rules, accountability, policy references |
| [Evaluation plan](docs/evaluation.md) | Experiments, metrics and test cases |
| [Development plan](docs/development-plan.md) | Implementation milestones and release criteria |
| [Security](SECURITY.md) | Reporting failures without sharing private data |
| [Third-party resources](THIRD_PARTY.md) | Candidate dependencies and licensing checks |
| [Project status](docs/project-status.md) | Current progress and next milestone |
| [Decisions](docs/decisions.md) | Architecture decisions and rationale |
| [Contributing](CONTRIBUTING.md) | Development and review conventions |
| [Example policy](config/policies.json) | Proposed policy data, not executable logic |

## Development target

The initial target is CPU-based inference on consumer hardware, with a compatible camera for live input. Training may use a separate GPU-enabled environment and permitted data. Minimum hardware requirements and throughput targets will be established through reproducible benchmarks. Python, OpenCV, YuNet, a lightweight OCR model and a small fine-tuned detector are candidates, not installed dependencies.

## Safety and release boundaries

Use synthetic, visibly marked identity documents and authorized sample media for development and public demonstrations. Do not commit original personal documents, captured faces without permission, raw OCR output or local logs. Cite reused code, models and datasets, and report measured results and known limitations.

Parda is a research prototype, not a certified anonymization service or a substitute for a publication review. Licensing for the integrated project will be selected after dependency and model checks.
