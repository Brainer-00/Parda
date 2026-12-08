# Project status

Updated: 8 December 2026

## Current stage: M0 — foundations

The public repository contains project requirements, architecture, privacy and governance drafts, example policy data and evaluation plans. No application code, working model integration, trained weights or measured results are available yet. The project license remains undecided.

## Next milestone: M1 — image feasibility

1. Establish a reproducible Python environment and verify candidate model/dependency licenses.
2. Load YuNet and a lightweight neural OCR engine locally.
3. Process a synthetic image containing a face and fictional structured text.
4. Map detected regions to original coordinates and render an opaque raster mask.
5. Record separate detector latency, output correctness, misses and environment details without saving sensitive input or recognized values.

M1 is complete only when a reproducible test, dependency versions and actual results are documented. A camera benchmark may follow once static image processing works. No dashboard or external streaming integration is required for this milestone.

## Open decisions

- OCR package/version and CPU inference performance.
- Detector training implementation, dataset permissions and project license.
- Exact supported text formats and quality thresholds, based on experiments.
- Private security reporting route before distribution of a runnable release.
