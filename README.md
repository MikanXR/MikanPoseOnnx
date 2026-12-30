# MikanPoseOnnx

Publishes the models of the [MediaPipe pose landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) and the [MediaPipe face landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) converted to ONNX as GitHub release assets, so MikanTrack, the MikanXR body tracker, can fetch them ready to run through ONNX Runtime on the desktop and in a browser.

One release per task file, named by the tag MikanTrack's setup scripts point at:

| Release | Task file |
|---|---|
| `pose-landmarker-full-onnx-1` | `pose_landmarker_full.task` (float16) |
| `face-landmarker-onnx-1` | `face_landmarker.task` (float16, version 1) |

## What a pose release contains

- `pose_detection.onnx`: the task's person detector. Input `input_1` is `[1,3,224,224]` NCHW RGB in `[-1,1]`. Outputs `Identity` `[1,2254,12]` (box and four keypoints per anchor, in input pixels) and `Identity_1` `[1,2254,1]` (score logits).
- `pose_landmark_<size>.onnx`: the task's landmark model. Input `input_1` is `[1,3,256,256]` NCHW RGB in `[0,1]`. It has one output, `pose` `[1,160057]`, the model's tensors joined in the order below.
- `LICENSE` and `NOTICE.md`

| Offset | Floats | Content |
|---|---|---|
| 0 | 195 | 39 landmarks of x, y, z, visibility logit, presence logit, in crop pixels |
| 195 | 1 | the pose flag, a probability |
| 196 | 117 | 39 world landmarks of x, y, z, in meters about the hip center |
| 313 | 159744 | the heatmap, 64 x 64 x 39 logits, row major with the landmark last |

The segmentation mask is dropped. The outputs are joined because a browser pays a readback for each output it fetches.

The models hold no graph logic. The crop each one reads, the anchors, the heatmap refinement and the landmark filters are the caller's, as in MediaPipe's own graphs. Two details of the crop decide whether the landmarks match MediaPipe's:

- The detector's input is the square about the frame's center with black past the frame.
- The landmark model's crop repeats the frame's edge pixels past the frame.

## What the face release contains

- `mediapipe_face_landmarks.onnx`: the task's landmark model. Input `input_12` is `[N,256,256,3]` NHWC RGB in `[0,1]`. Outputs `Identity` `[N,1,1,1434]` (478 points of x, y, z in input pixels), `Identity_1` `[N,1,1,1]` (the face flag, a logit) and `Identity_2` `[N,1]`.
- `mediapipe_face_blendshapes.onnx`: the task's blendshape model. Input `serving_default_input_points:0` is `[1,146,2]`, the x and y in image pixels of 146 of the mesh's points, in the order MediaPipe's blendshape graph picks them. The output `StatefulPartitionedCall:0` is `[52]`: a neutral class, then 51 scores under ARKit's blendshape names.
- `LICENSE` and `NOTICE.md`

The task's face detector is not converted. The caller makes the landmark model's crop, as MediaPipe's graph does from its detector or from the last frame's landmarks.

## How the models are made

`tools/convert_pose_models.py` reads a task file, or downloads one from Google's model storage, and writes both models:

```
uv run tools/convert_pose_models.py --size full --out release/pose-landmarker-full-onnx-1
```

- The detector's 38 `DENSIFY` operators are evaluated once and stored as dense constants, since tf2onnx cannot read them.
- Both models are converted with tf2onnx at opset 17 with NCHW inputs.
- The landmark model's outputs are joined into one tensor.
- Each model is run beside its TFLite original on a random input, and the largest difference is printed. The conversion fails above 0.01.

`tools/convert_face_models.py` does the same for the face landmarker task, with tf2onnx at opset 17 and the inputs and outputs of the TFLite originals kept:

```
uv run tools/convert_face_models.py --out release/face-landmarker-onnx-1
```

The weights are unchanged. Run through ONNX Runtime with MediaPipe's graph logic around them, the converted models place the landmarks within 0.02 px and 0.01 cm of MediaPipe's own image mode at the median.

Publishing is by hand with `gh release create <tag> <folder>/*`. A changed conversion is a new tag, never a replaced asset.

## License

The models are converted from Google's MediaPipe pose landmarker and face landmarker models, released under the Apache License 2.0, which is the `LICENSE` here and in every release. See [NOTICE.md](NOTICE.md).
