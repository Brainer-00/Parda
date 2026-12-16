# Document self-assessment

Run from the repository root in the existing environment with model downloads complete:

```powershell
$env:OPENCV_FORCE_DNN_ENGINE = "4"
python -m training.collect
```

The default generates 24 independently seeded synthetic base layouts with four variants each (96 attempted outcomes). The base-template split is fixed before inference. No source images or OCR strings are written. Only `local/risk_dataset.csv` is saved; it is ignored by Git. Increase `--templates` and choose a new `--output` path if a split lacks both classes. The synthetic layouts are deliberately limited to supported English text fields, not real ID scans or portraits.

The label is 1 if any required value's annotated glyph footprint is not completely covered by the actual selected opaque mask, otherwise 0. The collector checks the actual raster output. Transformed glyph masks use a cutoff of 32/255; faint blur traces, unsupported layouts, portraits and other categories are not evaluated by this criterion. Known unresolved-label exceptions are counted as withheld, not mislabeled as safe or unsafe provisional output. Other exceptions stop collection.

The shared eight-feature schema is `document-text-v1`. Empty OCR has zero confidence, height and line count; no findings is not evidence of safety. Initial OCR confidence is recorded even for unclassified lines; retries count attempts. All normalization is fit on training only. The rule baseline holds low-confidence, retried or empty results.

Open [document_risk.ipynb](document_risk.ipynb) in Colab, upload only the generated numeric CSV, and execute the cells. The notebook trains 8→16→8→1 (289 parameters), compares the rule baseline on validation/test, chooses the threshold on validation only, and exports candidate JSON weights and a non-content evaluation report. Do not upload actual documents. The exported artifact is not a runtime model yet; NumPy inference, parity checks and governance integration remain pending. Report the results even if the ANN performs worse than the rule.

## First verified collection

At commit 91f4071, 75 local tests passed and all 96 samples were processed: train 48 covered/8 incomplete, validation 18/2, test 18/2. No withheld cases. Use this CSV for the first feasibility run; the small minority counts make held-out recall unstable. The notebook balances training classes only, additionally reports the conservative ANN-or-rule action, and exports validation-only parity probes. Do not tune using the test results. No trained weights or performance claim yet.
