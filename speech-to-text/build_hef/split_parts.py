#!/usr/bin/env python3
"""Cuts the 10 s 2D QuartzNet into parts and writes calibration data for each part.

Why: the Dataflow Compiler cannot partition the whole model (T-STT-02), but a part
of three blocks compiles. Each part becomes its own .hef; on the Pi they run one
after another.

What it does:
  1. cuts quartznet_de_10s_2d.onnx after the ReLU that follows the residual Add
     of the given blocks (default 3 6 9 12 -> 5 parts) and saves parts/partN.onnx,
  2. cuts German speech (WAV, 16 kHz mono) into 10 s windows, runs the whole model
     on the CPU and stores the input of every part as calibration data
     parts/calib_partN.npy in the layout the Hailo parser expects (N, 1, width, channels),
  3. checks that the parts in a row give the same result as the whole model.

Usage (inside the DFC container, folder /work/quartznet_de):
    python3 split_parts.py --calib-dir calib_wav --test test_de.wav
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, utils

from quartznet_cpu import ctc_greedy, load_vocab, read_wav, windows_10s


def cut_tensors(model, blocks):
    """Name of the ReLU output after the residual Add of each block (1-based)."""
    adds = [n for n in model.graph.node if n.op_type == "Add"]
    consumers = {}
    for n in model.graph.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    names = []
    for b in blocks:
        add = adds[b - 1]
        relus = [n for n in consumers.get(add.output[0], []) if n.op_type == "Relu"]
        names.append(relus[0].output[0] if relus else add.output[0])
    return names


def to_hailo_layout(x):
    """ONNX [N, C, 1, W] -> Hailo NHWC [N, 1, W, C]."""
    return np.ascontiguousarray(x.transpose(0, 2, 3, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="quartznet_de_10s_2d.onnx")
    ap.add_argument("--blocks", type=int, nargs="+", default=[3, 6, 9, 12])
    ap.add_argument("--calib-dir", default="calib_wav")
    ap.add_argument("--per-file-max", type=int, default=150,
                    help="max windows per WAV file, so one long recording does not dominate")
    ap.add_argument("--out", default="parts")
    ap.add_argument("--test", default="test_de.wav")
    ap.add_argument("--vocab", default="vocab.txt")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    model = onnx.load(args.model)
    g = model.graph
    inp, final = g.input[0].name, g.output[0].name
    cuts = cut_tensors(model, args.blocks)
    bounds = [inp] + cuts + [final]

    # 1. cut
    parts = []
    for k in range(len(bounds) - 1):
        path = out / f"part{k + 1}.onnx"
        utils.extract_model(args.model, str(path), [bounds[k]], [bounds[k + 1]])
        n_conv = sum(1 for n in onnx.load(str(path)).graph.node if n.op_type == "Conv")
        parts.append(path)
        print(f"part{k + 1}: {bounds[k]} -> {bounds[k + 1]}  ({n_conv} Conv)")

    # whole model with the cut tensors as extra outputs
    vi = {v.name: v for v in g.value_info}
    for name in cuts:
        g.output.append(vi[name] if name in vi else helper.make_empty_tensor_value_info(name))
    full = ort.InferenceSession(model.SerializeToString())
    out_names = [o.name for o in full.get_outputs()]  # final first, then the cuts

    # 2. calibration data
    rng = np.random.default_rng(0)
    windows = []
    for wav in sorted(Path(args.calib_dir).glob("*.wav")):
        w = windows_10s(read_wav(wav))
        if len(w) > args.per_file_max:
            w = w[rng.choice(len(w), args.per_file_max, replace=False)]
        windows.append(w)
        print(f"{wav.name}: {len(w)} windows")
    windows = np.concatenate(windows)
    print(f"calibration windows in total: {len(windows)}")

    calib = [[] for _ in parts]
    for win in windows:
        x = win[None, :, None, :]
        res = dict(zip(out_names, full.run(None, {inp: x})))
        calib[0].append(x)
        for k, name in enumerate(cuts, start=1):
            calib[k].append(res[name])
    for k, arrs in enumerate(calib, start=1):
        arr = to_hailo_layout(np.concatenate(arrs)).astype(np.float32)
        np.save(out / f"calib_part{k}.npy", arr)
        print(f"calib_part{k}.npy: {arr.shape}, min {arr.min():.3f}, max {arr.max():.3f}")

    # 3. check: parts in a row = whole model
    vocab = load_vocab(args.vocab)
    sessions = [ort.InferenceSession(str(p)) for p in parts]
    texts_full, texts_parts, max_diff = [], [], 0.0
    for win in windows_10s(read_wav(args.test)):
        x = win[None, :, None, :]
        ref = full.run([final], {inp: x})[0]
        y = x
        for s in sessions:
            y = s.run(None, {s.get_inputs()[0].name: y})[0]
        max_diff = max(max_diff, float(np.abs(y - ref).max()))
        texts_full.append(ctc_greedy(ref[0, :, 0, :].T, vocab))
        texts_parts.append(ctc_greedy(y[0, :, 0, :].T, vocab))
    print(f"check with {args.test}: max abs difference parts vs. whole model {max_diff:.2e}")
    print(f"  whole model: {' '.join(texts_full)}")
    print(f"  5 parts    : {' '.join(texts_parts)}")


if __name__ == "__main__":
    main()
