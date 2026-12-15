# Model setup

Download the YuNet dynamic-input model for OpenCV 5.x from the official OpenCV Zoo:
https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx

Save it as `models/face_detection_yunet_2026may.onnx`. The model file is ignored by Git. Download the actual binary, not the Git LFS pointer. The OpenCV Zoo YuNet directory is MIT-licensed: https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE. The source is a mutable upstream branch; record the downloaded file SHA-256 when reporting results. No weights are distributed by Parda.

OpenCV Zoo documents the dynamic input model for the OpenCV 5.x ONNX Runtime engine. If needed set OPENCV_FORCE_DNN_ENGINE=4 before importing OpenCV. Model compatibility and actual inference are pending local verification.

Reference: Wu, W., Peng, H., and Yu, S. (2023). YuNet: A tiny millisecond-level face detector. Machine Intelligence Research, 20(5), 656–665.
