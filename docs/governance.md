# Governance and responsible use

Version 0.1 · Proposed project rules · 8 December 2026

## Purpose and accountability

Parda is intended to minimize unnecessary disclosure in visual communication. The operator determines the intended audience and must have authority to process and disclose the material. The system recommends and enforces the selected technical masking rules; it does not establish consent or legal grounds. A designated reviewer should approve material intended for public or official release after checking the redacted output.

## Disclosure policy

| Category | Public (default) | Custom authorized use | Strict |
| --- | --- | --- | --- |
| Faces | Conceal | Operator chooses | Conceal |
| Plates | Conceal | Operator chooses | Conceal |
| Cards | Selective fields; withhold still image if unresolved | Selective categories; whole card deferred | Whole card |
| Name / student ID | Conceal | Independently choose | Conceal |
| CNIC / phone / email | Conceal | Independently choose | Conceal |
| Supported address fields | Conceal | Independently choose | Conceal |
| Non-sensitive instructions / branding | Retain | Retain | Retain unless covered by a mask |

Strict whole-card mode is deferred. Plate support is implemented in separate public surveillance mode only; custom plate retention is not implemented. These are project-designed presets, not official Pakistani government policies. Default categories are protected, but a custom policy allows deliberate disclosure, such as retaining an authorized student's ID while masking phone and address. Show the effective policy, warn about overrides, and record the category and policy change without recording the sensitive value. Strict mode cannot be weakened without switching to a different policy. Manual review may correct an unnecessary mask or add a missing region; it must not silently bypass the effective policy.

## Risk register

| Risk | Control | Residual risk / evidence |
| --- | --- | --- |
| Missed sensitive object | Conservative thresholds, margins, review, varied test samples | Unknown false negatives; report recall and missed-region rate |
| Brief exposure in live feed | Process before display; withhold failed frames; avoid raw fallback | A successful detector call can still miss an object; test moving/new objects |
| Excessive redaction | Category controls and local review | Utility loss; measure false redaction |
| Incorrect value boundary | Character alignment and pixel-gap checks; full-line fallback; unresolved label stops output | Character boxes are estimates; measure value coverage and label preservation before release |
| Unintended retention | No raw storage or logs by default; temporary cleanup | OS/cache/crash artifacts; inspect directories and metadata |
| Misuse of override | Explicit policy selection and warning, category-level audit | Operator may still misuse output; authority remains external |
| Unlicensed training data | Verify provenance and terms before use; synthetic cards | Dataset rights may limit distribution |
| Misleading results | Record experiment conditions, failures and actual contributions | Prototype is not certified or production-ready |

## Pakistan policy context

References checked on 8 December 2026. This is a research alignment exercise, not a legal assessment or claim of compliance.

- **National Artificial Intelligence Policy 2025:** approved in July 2025 and identified as the operative national framework by the Ministry of Planning. Parda's evaluation, documented limitations and oversight reflect responsible deployment goals. [Ministry of Planning overview](https://www.pc.gov.pk/web/blog/getblog/18).
- **Islamabad AI Declaration:** adopted on 9 February 2026; an AI governance declaration rather than a standalone law. Local processing, documented accountability and meaningful human control are relevant design responses. [Pakistan Digital Authority announcement](https://www.pda.gov.pk/press-details.php?id=islamabad-ai-declaration).
- **National Data Governance Policy 2026:** the PDA described it as proposed on 30 June 2026 and reported consultations had concluded and the text had moved to its final stage on 5 August. No enactment or final effective text was verified for this document. Data minimization, restricted sharing and transparency motivate the project's defaults. [June announcement](https://www.pda.gov.pk/press-details.php?id=data-governance-policy); [August update](https://pda.gov.pk/press-details.php?id=pda-dgp-consultation).

## Review and release

Before a public demonstration: use synthetic or authorized samples, test output for missed regions, remove audio from exported videos, verify metadata and check that audit records contain no values. Before distributing a runnable release: review licenses, publish measured model limitations, verify privacy claims against implementation, and have a contributor review the repository for personal information. On discovery of exposure, stop sharing, notify the maintainer privately, remove controllable copies and document remediation without reproducing the sensitive content.

## Experimental learned document assessment
The optional image CLI gate combines the learned ANN score and confidence/empty-result rule. Either flag withholds export; a missing or invalid requested model stops processing. An allowed result is provisional and still requires review. The initial ANN was evaluated only on fictional text-only public-policy documents, with 2/2 observed test failures caught and 3/20 outputs permitted. Custom policies and detected portraits are outside this experimental gate's domain. The model cannot guarantee the absence of undetected portraits or other sensitive content. Other modes must use explicitly labelled rules until evaluated. The legacy CLI without the gate is a feasibility check, not governed release output. Local numerical parity and the interface are implemented. The gate additionally withholds split/expanded OCR layouts as outside the historical evaluated feature domain.

Recorded surveillance uses rule-based monitoring only. Every decoded frame is processed; zero detections produce black placeholders. Known processing errors abort export. A partial detection may still miss a face or plate; review all frames before release. No claim is made that the learned document ANN covers surveillance.

Presenter feasibility uses a single explicitly authorized session reference and provisional cosine/quality checks. Multiple eligible matches, nonmatches, comparison failures and uncertain detected faces are concealed. Clearing enrollment removes authorization. Missed faces and false matches remain risks; no identity authentication or spoof resistance is claimed. The document ANN does not apply.

Recorded surveillance now has a separate explicitly selected local-review draft option. Successful zero-detection frames may remain visible only in that option; all draft frames carry a review warning. Empty findings are not evidence of safety. Known failures still abort publication and default black placeholders remain unchanged. Do not release the draft without checking and correcting misses.
