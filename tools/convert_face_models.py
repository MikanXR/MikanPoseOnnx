# /// script
# requires-python = ">=3.10,<3.12"
# dependencies = [
#     "tensorflow==2.15.*",
#     "tf2onnx==1.16.1",
#     "numpy<2",
#     "onnx",
#     "onnxruntime",
# ]
# ///
"""Convert the MediaPipe face landmarker task into the two ONNX models a release of this repository holds.

    uv run tools/convert_face_models.py [--task <face_landmarker.task>] [--out models]

Without --task the task file is downloaded from Google's model storage. It writes:

    <out>/mediapipe_face_landmarks.onnx    the landmark model, input [N,256,256,3]
    <out>/mediapipe_face_blendshapes.onnx  the blendshape model, input [1,146,2]

The task's face detector is not converted. Both models keep the inputs and outputs of
their TFLite originals.

Each model is run beside its TFLite original on a random input and the largest difference
is printed.
"""
import argparse
import io
import os
import sys
import tempfile
import urllib.request
import zipfile

import numpy as np

TASK_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
OPSET = 17
# Name in the task, name written, the probe's range
MODELS = [
    ("face_landmarks_detector.tflite", "mediapipe_face_landmarks.onnx", (0.0, 1.0)),
    ("face_blendshapes.tflite", "mediapipe_face_blendshapes.onnx", (0.0, 256.0)),
]


def read_task(path):
    if path:
        data = open(path, "rb").read()
    else:
        print(f"downloading {TASK_URL}")
        data = urllib.request.urlopen(TASK_URL).read()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return [archive.read(name) for name, _, _ in MODELS]


def to_onnx(tflite_bytes, work_dir, name):
    import tf2onnx

    tflite_path = os.path.join(work_dir, name)
    with open(tflite_path, "wb") as f:
        f.write(tflite_bytes)
    model, _ = tf2onnx.convert.from_tflite(tflite_path, opset=OPSET)
    return model


def run_tflite(tflite_bytes, make_probe):
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    details = interpreter.get_input_details()[0]
    probe = make_probe([int(size) for size in details["shape"]])
    interpreter.set_tensor(details["index"], probe)
    interpreter.invoke()
    outputs = interpreter.get_output_details()
    return probe, [(d["name"], interpreter.get_tensor(d["index"])) for d in outputs]


def run_onnx(path, probe):
    import onnxruntime as ort

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    outputs = session.run(None, {session.get_inputs()[0].name: probe})
    return {o.name: value for o, value in zip(session.get_outputs(), outputs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", help="a face_landmarker.task file. Downloaded when absent.")
    parser.add_argument("--out", default="models")
    args = parser.parse_args()

    import onnx

    tflite_models = read_task(args.task)
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)
    failed = False
    with tempfile.TemporaryDirectory() as work_dir:
        for tflite_bytes, (task_name, onnx_name, (low, high)) in zip(tflite_models, MODELS):
            onnx_path = os.path.join(args.out, onnx_name)
            onnx.save(to_onnx(tflite_bytes, work_dir, task_name), onnx_path)

            probe, expected = run_tflite(tflite_bytes, lambda shape: rng.uniform(low, high, shape).astype(np.float32))
            actual = run_onnx(onnx_path, probe)
            for name, value in expected:
                if name not in actual:
                    print(f"{onnx_path} has no output named {name}")
                    failed = True
                    continue
                difference = float(np.abs(value.reshape(-1) - actual[name].reshape(-1)).max())
                print(f"{onnx_path} {name} {list(value.shape)}: largest difference {difference:.6f}")
                failed = failed or difference > 1e-2

    if failed:
        print("a converted model does not match its TFLite original")
        return 1
    print("converted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
