"""Prints the inputs/outputs of an ONNX model and traces every output
back to its last Conv layer. The Conv nodes found are the candidates
for --end-node-names in `hailo parser`.

Usage (inside the container):  python inspect_onnx.py nanodet.onnx
"""
import sys
from collections import Counter

import onnx
from onnx import shape_inference

path = sys.argv[1]
model = shape_inference.infer_shapes(onnx.load(path))
g = model.graph


def dims(vi):
    return [d.dim_value or d.dim_param or "?" for d in vi.type.tensor_type.shape.dim]


shapes = {vi.name: dims(vi) for vi in list(g.value_info) + list(g.input) + list(g.output)}
producer = {out: node for node in g.node for out in node.output}
inits = {i.name for i in g.initializer}

print("=== Opset:", [(o.domain or "ai.onnx", o.version) for o in model.opset_import])
print("\n=== Inputs")
for i in g.input:
    if i.name not in inits:
        print(f"  {i.name}: {dims(i)}")

print("\n=== Outputs")
for o in g.output:
    print(f"  {o.name}: {dims(o)}")

print("\n=== Operators (count)")
for op, n in sorted(Counter(n.op_type for n in g.node).items()):
    print(f"  {op:20s} {n}")

print("\n=== Path output -> last Conv")
for o in g.output:
    chain, name = [], o.name
    while name in producer:
        node = producer[name]
        chain.append(f"{node.op_type}[{node.name}] -> {shapes.get(node.output[0], '?')}")
        if node.op_type == "Conv":
            break
        # follow the first input that is not a weight
        name = next((x for x in node.input if x not in inits), None)
    print(f"\n  {o.name}")
    for step in chain:
        print(f"    <- {step}")
