# Notice

The ONNX models published in this repository's releases are converted from the pose landmarker and face landmarker models of [MediaPipe](https://github.com/google-ai-edge/mediapipe), Copyright The MediaPipe Authors, released by Google under the Apache License 2.0. The license text is in `LICENSE` beside this file and in every release.

Each release carries the models of one task file:

- `pose-landmarker-full-onnx-1`: `pose_landmarker_full.task` (float16), its `pose_detector.tflite` and `pose_landmarks_detector.tflite`
- `face-landmarker-onnx-1`: `face_landmarker.task` (float16, version 1), its `face_landmarks_detector.tflite` and `face_blendshapes.tflite`

The conversion changes the models' form, not their weights. For the pose models: the detector's sparse constants are stored dense, both models take NCHW input, and the landmark model's outputs are joined into one tensor with the segmentation mask dropped. The face models keep the inputs and outputs of their originals. The conversion scripts, `tools/convert_pose_models.py` and `tools/convert_face_models.py`, are in this repository.
