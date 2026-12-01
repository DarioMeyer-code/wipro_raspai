#!/usr/bin/env python3
"""Small test models to find out which layer makes the DFC 5.1.0 compiler crash.

Blocks 13 to 15 of QuartzNet (512 channels, depthwise kernel 75) crash the compiler
even alone (T-STT-02), while blocks with kernel 63 and the output stage with
kernel 87 (dilation 2) compile. These models contain single layers or one
sub-block with the same shapes as in QuartzNet (input 512 x 1 x 500), random weights.

Usage (inside the DFC container):
    python3 make_mini_tests.py            # writes mini/*.onnx
"""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OUT = Path("mini")
WIDTH = 500
rng = np.random.default_rng(0)


def build(name, layers, channels=512):
    """layers: list of ('dw', kernel, dilation) or ('pw',) or ('relu',)."""
    nodes, inits, x = [], [], "input"
    for i, layer in enumerate(layers):
        y = f"t{i}"
        if layer[0] == "dw":
            k, d = layer[1], layer[2]
            pad = (k - 1) * d // 2
            w = (rng.standard_normal((channels, 1, 1, k)) * 0.05).astype(np.float32)
            inits += [numpy_helper.from_array(w, f"w{i}"),
                      numpy_helper.from_array(np.zeros(channels, np.float32), f"b{i}")]
            nodes.append(helper.make_node("Conv", [x, f"w{i}", f"b{i}"], [y], name=f"dw{i}",
                                          kernel_shape=[1, k], group=channels, dilations=[1, d],
                                          pads=[0, pad, 0, pad], strides=[1, 1]))
        elif layer[0] == "pw":
            w = (rng.standard_normal((channels, channels, 1, 1)) * 0.05).astype(np.float32)
            inits += [numpy_helper.from_array(w, f"w{i}"),
                      numpy_helper.from_array(np.zeros(channels, np.float32), f"b{i}")]
            nodes.append(helper.make_node("Conv", [x, f"w{i}", f"b{i}"], [y], name=f"pw{i}",
                                          kernel_shape=[1, 1], pads=[0, 0, 0, 0], strides=[1, 1]))
        else:
            nodes.append(helper.make_node("Relu", [x], [y], name=f"relu{i}"))
        x = y
    graph = helper.make_graph(
        nodes, name,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, channels, 1, WIDTH])],
        [helper.make_tensor_value_info(x, TensorProto.FLOAT, [1, channels, 1, WIDTH])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model)
    onnx.save(model, OUT / f"{name}.onnx")


TESTS = {
    # one depthwise layer, 512 channels
    "dw_k63":        [("dw", 63, 1)],               # kernel of blocks 10-12 (compiled)
    "dw_k75":        [("dw", 75, 1)],               # kernel of blocks 13-15 (crash)
    "dw_k87_dil2":   [("dw", 87, 2)],               # kernel of the output stage (compiled)
    # one sub-block as in QuartzNet: depthwise, pointwise, ReLU
    "sub_k63":       [("dw", 63, 1), ("pw",), ("relu",)],
    "sub_k75":       [("dw", 75, 1), ("pw",), ("relu",)],
    # kernels between 63 and 75, to find a limit if dw_k75 fails
    "dw_k67":        [("dw", 67, 1)],
    "dw_k71":        [("dw", 71, 1)],
}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, layers in TESTS.items():
        build(name, layers)
        print(f"mini/{name}.onnx: {layers}")
