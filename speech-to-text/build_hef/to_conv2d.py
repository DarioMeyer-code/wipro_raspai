"""Rewrites the 1D QuartzNet ONNX model into an equivalent 2D model for the Hailo parser.

The DFC 5.1.0 parser reads a 3D input [N, C, T] with the time axis as channels
("Kernel features: 64 Input features: 1000"). This script
  1. changes the input from [N, C, T] to [N, C, 1, T] (an "image" of height 1),
  2. turns every Conv1d into a Conv2d with kernel [1, k] (weights [O, I/g, k] -> [O, I/g, 1, k]),
  3. removes Transpose and LogSoftmax after the last Conv (done on the CPU of the Pi),
  4. checks with ONNX Runtime that the new model computes the same result as the original.

Usage (inside the DFC container):
    python3 to_conv2d.py quartznet_de_10s.onnx quartznet_de_10s_2d.onnx
"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference


def dims_of(value_info):
    return [d.dim_value for d in value_info.type.tensor_type.shape.dim]


def convert(src, dst):
    model = onnx.load(src)
    g = model.graph
    inits = {i.name: i for i in g.initializer}

    n, c, t = dims_of(g.input[0])
    t_out = dims_of(g.output[0])[1]
    if 0 in (n, c, t, t_out):
        sys.exit("input/output must have fixed sizes, run step 3a first")

    # 1. input [N, C, T] -> [N, C, 1, T]
    shape = g.input[0].type.tensor_type.shape
    del shape.dim[:]
    for v in (n, c, 1, t):
        shape.dim.add().dim_value = v

    # 2. Conv1d -> Conv2d with height 1
    convs = [node for node in g.node if node.op_type == "Conv"]
    for node in convs:
        if node.input[1] not in inits:
            sys.exit(f"weights of {node.name} are not an initializer, not handled")
        w = inits[node.input[1]]
        arr = numpy_helper.to_array(w)
        if arr.ndim == 3:
            w.CopyFrom(numpy_helper.from_array(arr[:, :, None, :], w.name))
        attrs = []
        for a in node.attribute:
            v = helper.get_attribute_value(a)
            if a.name in ("kernel_shape", "strides", "dilations"):
                v = [1] + list(v)
            elif a.name == "pads":  # 1D [begin, end] -> 2D [h_begin, w_begin, h_end, w_end]
                v = [0, v[0], 0, v[1]]
            attrs.append(helper.make_attribute(a.name, v))
        del node.attribute[:]
        node.attribute.extend(attrs)

    # 3. cut after the last Conv
    last = convs[-1]
    nodes = list(g.node)
    removed = nodes[nodes.index(last) + 1:]
    for node in removed:
        g.node.remove(node)
    out_channels = numpy_helper.to_array(inits[last.input[1]]).shape[0]
    del g.output[:]
    g.output.append(helper.make_tensor_value_info(
        last.output[0], TensorProto.FLOAT, [n, out_channels, 1, t_out]))
    del g.value_info[:]  # old 3D shapes, recomputed below

    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    print(f"converted {len(convs)} Conv layers, removed after last Conv: "
          f"{[x.op_type for x in removed]}")
    print(f"input  {g.input[0].name}: {[n, c, 1, t]}")
    print(f"output {last.output[0]}: {[n, out_channels, 1, t_out]}")
    return g.input[0].name


def check(src, dst, input_name):
    import onnxruntime as ort
    _, c, t = [d.dim_value for d in onnx.load(src).graph.input[0].type.tensor_type.shape.dim]
    x = np.random.default_rng(0).standard_normal((1, c, t)).astype(np.float32)
    ref = ort.InferenceSession(src).run(None, {input_name: x})[0][0]            # [T', V] log-probs
    new = ort.InferenceSession(dst).run(None, {input_name: x[:, :, None, :]})[0]  # [1, V, 1, T']
    logits = new[0, :, 0, :].T
    logp = logits - logits.max(axis=1, keepdims=True)
    logp -= np.log(np.exp(logp).sum(axis=1, keepdims=True))                    # LogSoftmax on CPU
    print(f"max abs difference to original: {np.abs(logp - ref).max():.2e}")
    print(f"same best character per time step: {(logp.argmax(1) == ref.argmax(1)).mean() * 100:.1f} %")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    name = convert(sys.argv[1], sys.argv[2])
    check(sys.argv[1], sys.argv[2], name)
