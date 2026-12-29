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
"""Convert a MediaPipe pose landmarker task into the two ONNX models a release of this repository holds.

    uv run tools/convert_pose_models.py [--task <pose_landmarker_*.task>] [--size full] [--out models]

Without --task the task file of the given size is downloaded from Google's model storage.
It writes:

    <out>/pose_detection.onnx        the task's own detector, input [1,3,224,224]
    <out>/pose_landmark_<size>.onnx  the landmark model, input [1,3,256,256], one output

The detector ships with DENSIFY operators that tf2onnx cannot read. Each one's output is a
constant, so it is evaluated once and stored dense before the conversion.

The landmark model's outputs are joined into one tensor, since a browser pays a readback
for each output it fetches. The segmentation mask is dropped. The layout, in floats:

    0       195     39 landmarks of (x, y, z, visibility logit, presence logit), crop pixels
    195     1       the pose flag, a probability
    196     117     39 world landmarks of (x, y, z), meters about the hip center
    313     159744  the heatmap, 64 x 64 x 39 logits, row major with the landmark last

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

TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_{size}/float16/latest/pose_landmarker_{size}.task"
)
OPSET = 17
# The landmark model's outputs in the order they are joined: name, floats
LANDMARK_OUTPUTS = [("Identity", 195), ("Identity_1", 1), ("Identity_4", 117), ("Identity_3", 64 * 64 * 39)]


def read_task(path, size):
    if path:
        data = open(path, "rb").read()
    else:
        url = TASK_URL.format(size=size)
        print(f"downloading {url}")
        data = urllib.request.urlopen(url).read()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return archive.read("pose_detector.tflite"), archive.read("pose_landmarks_detector.tflite")


def densify(tflite_bytes):
    """Replace every DENSIFY operator with the dense constant it produces."""
    import flatbuffers
    import tensorflow as tf
    from tensorflow.lite.python import schema_py_generated as schema

    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(tflite_bytes, 0))
    interpreter = tf.lite.Interpreter(model_content=tflite_bytes, experimental_preserve_all_tensors=True)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    interpreter.set_tensor(input_details["index"], np.zeros(input_details["shape"], dtype=np.float32))
    interpreter.invoke()

    densify_codes = {
        index
        for index, code in enumerate(model.operatorCodes)
        if max(code.builtinCode, code.deprecatedBuiltinCode) == schema.BuiltinOperator.DENSIFY
    }
    graph = model.subgraphs[0]
    kept = []
    replaced = 0
    for operator in graph.operators:
        if operator.opcodeIndex not in densify_codes:
            kept.append(operator)
            continue
        dense = interpreter.get_tensor(operator.outputs[0])
        buffer = schema.BufferT()
        buffer.data = np.frombuffer(dense.tobytes(), dtype=np.uint8)
        model.buffers.append(buffer)
        output_tensor = graph.tensors[operator.outputs[0]]
        output_tensor.buffer = len(model.buffers) - 1
        output_tensor.sparsity = None
        # The sparse source is left without a reader. Its sparsity table is what the
        # converter fails on, so it goes too.
        input_tensor = graph.tensors[operator.inputs[0]]
        input_tensor.sparsity = None
        input_tensor.buffer = 0
        replaced += 1
    graph.operators = kept

    builder = flatbuffers.Builder(len(tflite_bytes) * 2)
    builder.Finish(model.Pack(builder), b"TFL3")
    print(f"detector: {replaced} DENSIFY operators stored dense")
    return bytes(builder.Output())


def to_onnx(tflite_bytes, work_dir, name):
    import tf2onnx

    tflite_path = os.path.join(work_dir, name + ".tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite_bytes)
    model, _ = tf2onnx.convert.from_tflite(tflite_path, opset=OPSET, inputs_as_nchw=["input_1"])
    return model


def join_landmark_outputs(model):
    import onnx
    from onnx import TensorProto, helper

    graph = model.graph
    names = {output.name for output in graph.output}
    for name, _ in LANDMARK_OUTPUTS:
        if name not in names:
            raise RuntimeError(f"the landmark model has no output named {name}")
    graph.initializer.append(helper.make_tensor("pose_flat_shape", TensorProto.INT64, [2], [1, -1]))
    flat_names = []
    for name, _ in LANDMARK_OUTPUTS:
        flat = name + "_flat"
        graph.node.append(helper.make_node("Reshape", [name, "pose_flat_shape"], [flat], name=flat))
        flat_names.append(flat)
    graph.node.append(helper.make_node("Concat", flat_names, ["pose"], axis=1, name="pose_concat"))
    total = sum(count for _, count in LANDMARK_OUTPUTS)
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info("pose", TensorProto.FLOAT, [1, total]))
    onnx.checker.check_model(model)
    return model


def run_tflite(tflite_bytes, nhwc):
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], nhwc)
    interpreter.invoke()
    return {d["name"]: interpreter.get_tensor(d["index"]) for d in interpreter.get_output_details()}


def run_onnx(path, nchw):
    import onnxruntime as ort

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    outputs = session.run(None, {session.get_inputs()[0].name: nchw})
    return {o.name: value for o, value in zip(session.get_outputs(), outputs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", help="a pose_landmarker_*.task file. Downloaded when absent.")
    parser.add_argument("--size", default="full", choices=["lite", "full", "heavy"])
    parser.add_argument("--out", default="models")
    args = parser.parse_args()

    import onnx

    detector_tflite, landmark_tflite = read_task(args.task, args.size)
    os.makedirs(args.out, exist_ok=True)
    detector_path = os.path.join(args.out, "pose_detection.onnx")
    landmark_path = os.path.join(args.out, f"pose_landmark_{args.size}.onnx")

    with tempfile.TemporaryDirectory() as work_dir:
        onnx.save(to_onnx(densify(detector_tflite), work_dir, "pose_detector"), detector_path)
        onnx.save(join_landmark_outputs(to_onnx(landmark_tflite, work_dir, "pose_landmarks")), landmark_path)

    rng = np.random.default_rng(0)
    failed = False

    probe = rng.uniform(-1.0, 1.0, (1, 224, 224, 3)).astype(np.float32)
    expected = run_tflite(detector_tflite, probe)
    actual = run_onnx(detector_path, np.ascontiguousarray(probe.transpose(0, 3, 1, 2)))
    for name, value in expected.items():
        difference = float(np.abs(value - actual[name]).max())
        print(f"{detector_path} {name} {list(value.shape)}: largest difference {difference:.6f}")
        failed = failed or difference > 1e-2

    probe = rng.uniform(0.0, 1.0, (1, 256, 256, 3)).astype(np.float32)
    expected = run_tflite(landmark_tflite, probe)
    joined = run_onnx(landmark_path, np.ascontiguousarray(probe.transpose(0, 3, 1, 2)))["pose"].reshape(-1)
    offset = 0
    for name, count in LANDMARK_OUTPUTS:
        difference = float(np.abs(expected[name].reshape(-1) - joined[offset : offset + count]).max())
        print(f"{landmark_path} {name} at {offset}, {count} floats: largest difference {difference:.6f}")
        failed = failed or difference > 1e-2
        offset += count

    if failed:
        print("a converted model does not match its TFLite original")
        return 1
    print("converted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
