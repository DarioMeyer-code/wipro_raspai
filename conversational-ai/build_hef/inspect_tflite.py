"""Print inputs, outputs and operator counts of a TFLite model.

Usage (inside the DFC container):
    python inspect_tflite.py distilgpt2_64.tflite
"""
import collections
import sys

import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as schema

path = sys.argv[1]

interp = tf.lite.Interpreter(path)
print("=== Inputs")
for d in interp.get_input_details():
    print(d["name"], d["shape"], d["dtype"].__name__)
print("=== Outputs")
for d in interp.get_output_details():
    print(d["name"], d["shape"], d["dtype"].__name__)

# Operator counts, read directly from the flatbuffer
names = {v: k for k, v in vars(schema.BuiltinOperator).items() if not k.startswith("_")}
model = schema.Model.GetRootAsModel(open(path, "rb").read(), 0)
graph = model.Subgraphs(0)
counts = collections.Counter()
for i in range(graph.OperatorsLength()):
    oc = model.OperatorCodes(graph.Operators(i).OpcodeIndex())
    counts[names.get(max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode()), "?")] += 1
print("=== Operators")
for name, n in counts.most_common():
    print(f"{n:5d} {name}")
