"""Count FULLY_CONNECTED ops in a TFLite model by weight type.

Separates ops whose weight input is a constant stored in the file
(trained weights) from ops whose second input is computed at runtime
(e.g. attention Q*K^T or attention*V). The Hailo DFC TFLite parser maps
every FULLY_CONNECTED to a `dense` layer and expects constant weights.

Usage (inside the DFC container):
    python check_fc.py distilgpt2_64.tflite
"""
import sys

from tensorflow.lite.python import schema_py_generated as schema

FULLY_CONNECTED = 9  # TFLite BuiltinOperator code

buf = open(sys.argv[1], "rb").read()
model = schema.Model.GetRootAsModel(buf, 0)
graph = model.Subgraphs(0)

const, dynamic = [], []
for i in range(graph.OperatorsLength()):
    op = graph.Operators(i)
    oc = model.OperatorCodes(op.OpcodeIndex())
    if max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode()) != FULLY_CONNECTED:
        continue
    w = graph.Tensors(op.InputsAsNumpy()[1])  # second input = weights
    has_data = model.Buffers(w.Buffer()).DataLength() > 0
    entry = (i, w.Name().decode(), list(w.ShapeAsNumpy()))
    (const if has_data else dynamic).append(entry)

print(f"FULLY_CONNECTED with constant weights:  {len(const)}")
print(f"FULLY_CONNECTED with computed input:    {len(dynamic)}")
print("Examples constant:", const[:3])
print("Examples computed:", dynamic[:3])
