# Repository guide

Read README.md, docs/project-status.md, docs/requirements.md, docs/architecture.md and docs/decisions.md before making changes.

## Implementation conventions

- Keep the media adapters, detectors, policy resolution and masking independent. Prefer small, typed Python interfaces and straightforward tests over new infrastructure.
- Keep inference local and CPU-friendly. Benchmark candidate dependencies before adopting them; do not invent performance results.
- Default to opaque masking of selected sensitive fields. Respect explicit category retention in custom mode, strict whole-card precedence, and overlapping enabled masks.
- Never send raw frames as a fallback. Known processing failures must stop output or show a safe placeholder. Successful detection does not guarantee complete redaction.
- Do not persist private OCR strings, raw private frames, source paths or credentials in logs, fixtures or commits. Use fictional documents; the explicitly authorized public video excerpts documented in sample_media/README.md are the only real-media exception.
- Check third-party code, weight and dataset terms before adding dependencies or artifacts.
- Update requirements, decisions, privacy notice and project status when behavior changes. Distinguish planned from tested functionality.
- Keep changes focused; run relevant tests and report what was not verified. Do not claim production readiness or legal compliance.
