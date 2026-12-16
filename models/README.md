# Model setup

Download the YuNet dynamic-input model for OpenCV 5.x from the official OpenCV Zoo:
https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx

Save it as `models/face_detection_yunet_2026may.onnx`. The model file is ignored by Git. Download the actual binary, not the Git LFS pointer. The OpenCV Zoo YuNet directory is MIT-licensed: https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE. The source is a mutable upstream branch; record the downloaded file SHA-256 when reporting results. No weights are distributed by Parda.

OpenCV Zoo documents the dynamic input model for the OpenCV 5.x ONNX Runtime engine. If needed set OPENCV_FORCE_DNN_ENGINE=4 before importing OpenCV. Model compatibility and actual inference are pending local verification.

Reference: Wu, W., Peng, H., and Yu, S. (2023). YuNet: A tiny millisecond-level face detector. Machine Intelligence Research, 20(5), 656–665.

## Bundled document risk ANN

The project's own first experimental MLP was trained on 96 fictional text-only document outcomes (no real identifiers or media). The 289 learned parameters, numeric validation probes and aggregate evaluation report are bundled as `document_risk.json` and `document_risk_report.json`. TensorFlow 2.21.0 training; NumPy runtime. No additional weight download is needed for this model. The evaluated domain is synthetic text-only public policy; high false-hold rates and the tiny held-out sample limit conclusions. See [training instructions](../training/README.md) and [project status](../docs/project-status.md).

Original artifact SHA-256:
- document_risk.json: `d9a38c7caeb6f42bbc7f04da449b660d1d5dc78d9a16225520ddbf50015287bc`
- document_risk_report.json: `dceb2efa07c83ff186bb1b2ff62d3fbedb843014371976dbf30a01b7844ccc97`

Independent NumPy parity max absolute error: 4.32e-8 across five exported probes. This verifies numerical consistency, not privacy accuracy. Project licensing remains under review.

## Plate detector (experimental)

Download only the detector and the upstream manifest from the pinned model revision. Verify the SHA-256 against the manifest before inference. From PowerShell:

```powershell
$base = "https://huggingface.co/faisalthaheem/open-lpr-models/resolve/detector-2026.10.1"
Invoke-WebRequest "$base/manifest.json" -OutFile "local/plate-manifest.json"
Invoke-WebRequest "$base/onnx/plate_yolox_tiny_640.onnx" -OutFile "models/plate_yolox_tiny_640.onnx"
$expected = (Get-Content local/plate-manifest.json -Raw | ConvertFrom-Json).artifacts.'plate_yolox_tiny_640.onnx'.sha256
$actual = (Get-FileHash models/plate_yolox_tiny_640.onnx -Algorithm SHA256).Hash
if (-not $expected -or $actual -ne $expected) { Remove-Item models/plate_yolox_tiny_640.onnx; throw "Plate model checksum mismatch" }
Write-Host "Plate model SHA-256: $actual"
```

Model card declares Apache-2.0; see THIRD_PARTY.md for remaining provenance review. No external weights are committed. The native model contract and Pakistani-plate performance still require local verification.

Windows download verification: SHA-256 `e5350bb2152eb44fa129b2438d1e39bbbf3c27accfe51cd893ce6e17d028d0b9` matched the pinned manifest. Native diagnostic confirmed symbolic batch/spatial input dimensions and (1, 8400, 6) output at the adapter's fixed 640px inference size. Full CLI retest remains pending.

## Presenter comparison (experimental)

OpenCV Zoo SFace (MobileFaceNet, Apache-2.0 model directory): https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface. Download locally, verify the upstream Git LFS SHA-256; do not commit the weights.

```powershell
Invoke-WebRequest "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx" -OutFile "models/face_recognition_sface_2021dec.onnx"
Get-FileHash models/face_recognition_sface_2021dec.onnx -Algorithm SHA256
```

Expected SHA-256: `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79`. Native OpenCV 5.x compatibility remains pending. Upstream training data provenance requires review before release.

## Alternative RT-DETR plate model (experimental)

Model card: https://huggingface.co/Topurrra/rtdetr-license-plate-detection-onnx (Apache-2.0 declared, training data provenance requires review). The fixed RGB float32 640x640 model outputs logits and normalized center-size boxes. Download separately as models/plate_rtdetr.onnx from the pinned revision aecb24a78e31cea03f59b83156d55dde84f20d94. Existing standalone download can be reused for feasibility; record SHA-256 and verify pinned artifact before release. No new dependency; model not bundled. .08 is provisional and not calibrated.
