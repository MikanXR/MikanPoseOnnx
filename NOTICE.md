# Notice

The ONNX models published in this repository's releases are converted from the pose landmarker models of [MediaPipe](https://github.com/google-ai-edge/mediapipe), Copyright The MediaPipe Authors, released by Google under the Apache License 2.0. The license text is in `LICENSE` beside this file and in every release.

Each release carries the models of one task file:

- `pose-landmarker-full-onnx-1`: `pose_landmarker_full.task` (float16), its `pose_detector.tflite` and `pose_landmarks_detector.tflite`

The conversion changes the models' form, not their weights: the detector's sparse constants are stored dense, both models take NCHW input, and the landmark model's outputs are joined into one tensor with the segmentation mask dropped. The conversion script, `tools/convert_pose_models.py`, is in this repository.
