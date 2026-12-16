# Evaluation plan

Status: protocol with initial fixture observations recorded in [project status](project-status.md); no general accuracy results.

## Data and splits

Use synthetic visibly labelled cards and personal information, plus licensed or authorized face/plate samples. Separate training, validation and test images by source, subject or template before augmentation. Hold out unfamiliar card templates, lighting conditions, angles and distances. Record sample counts, provenance and usage terms. Do not use real CNICs in the training data or public report.

## Metrics

| Metric | Definition |
| --- | --- |
| Precision | Correct detections / all predicted sensitive detections |
| Recall | Correct detections / all annotated sensitive regions |
| mAP | Standard detector mean average precision with IoU thresholds stated |
| Missed-sensitive-region rate | Annotated regions selected for protection that are not adequately covered / selected annotated regions |
| Redaction coverage | Fraction of each selected annotated region covered by opaque masks (report threshold and distribution) |
| Label preservation | Supported annotated labels left readable / labels eligible for value-only masking; record fallback count separately |
| Excessive redaction | Fraction of annotated retain regions unintentionally masked, with qualitative examples |
| Live throughput and latency | Processed FPS and median/p95 frame-to-output delay at stated camera resolution and hardware |
| Video processing time | Wall-clock time / input video duration; include encoding |

Detection confidence is not a calibrated privacy guarantee. For a small test set report counts as well as percentages. Results for intentionally retained categories are tracked separately.

## Test matrix

| Case | Expected outcome |
| --- | --- |
| Synthetic student card with name, ID, phone and department | Default masks personal fields; department retained when not covered by another mask |
| Same card, custom policy retains ID only | ID visible; name and phone still masked; override logged without values |
| Uncertain value boundary / split label | Full-line fallback or output withheld; verify all annotated value pixels and label readability |
| Phone/CNIC text with spaces, hyphens and split OCR tokens | Supported formats detected; ambiguous cases recorded |
| Unsupported or ambiguous address, handwriting, Urdu | Document misses; no general-language guarantee |
| Moving face/card or newly appearing text | Measure exposure and delay on protected frames |
| Detector exception or missing weights | Stop output or safe placeholder, never raw fallback |
| No sensitive objects | Measure unnecessary masks |
| Video export and image export | Playability, no recoverable original layer, metadata inspection, audio absent by default |
| Logs and cancellation | No raw values or frames in application-managed history; temporary-file cleanup checked |

## Experiments

1. Establish face and OCR baseline using representative test samples on representative CPU hardware.
2. Evaluate pretrained plate detection and train only the self-assessment MLP on actual annotated document pipeline outcomes; compare against a confidence-rule baseline on a held-out split.
3. Compare privacy and utility under public and custom policies.
4. Compare local performance at different inference resolutions; record CPU, RAM, model format and input resolution.

## Results template

Populate a separate `results.md` after testing. Include dataset counts, split protocol, model versions, threshold choices, per-category precision/recall, redaction metrics, latency, examples of failures and limitations. Do not invent scores or treat a successful demonstration as validation.

## Document risk dataset (implemented collection protocol)
See [training instructions](../training/README.md). Each independently seeded base layout and all its variants stay in a single split. The default attempts 96 synthetic text-only outcomes; no count, class balance or accuracy is asserted before collection. A positive label denotes incomplete coverage of at least one required transformed glyph mask. Known withheld cases are reported separately. Compare the learned MLP against the confidence/retry/empty-result rule; choose the threshold on validation only, report held-out failure recall, false-safe rate, precision and proceed coverage. Neither this domain nor the glyph cutoff establishes portrait or full-document anonymization.

### First observed dataset
At commit 91f4071 the collector produced 96 processed outcomes from 24 base templates (84 covered, 12 incomplete; no withheld). See [project status](project-status.md) for split counts and the high-confidence failure example. This is provisional redaction coverage, not ANN accuracy. Balance only the training loss; report ANN, rule and their OR decision on the unchanged validation and test distributions. Two positive test outcomes are insufficient for a strong reliability claim.

### First trained ANN result
The validation-only threshold was 0.3347865641117096. On 20 held-out test outcomes, the ANN caught 2/2 failures with 15 false holds and 3 correctly allowed outputs. The rule caught 1/2 failures with 2 false holds and 16 correctly allowed outputs. The OR combination matched the ANN on this test set. The test false-safe rates were 0/2, 1/2 and 0/2 respectively. Training and validation loss diverged and the validation minimum appeared at the first epoch. The model is experimental; no threshold adjustment using test results. See [project status](project-status.md) for the full counts. Actual artifact parity has not yet been verified.
