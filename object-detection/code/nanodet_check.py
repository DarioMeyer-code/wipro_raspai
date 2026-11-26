#!/usr/bin/env python3
"""
Check the compiled NanoDet HEF on the Hailo-10H with one or more images.

Default: run the HEF on each image, print the detections and save the image with boxes.
--compare-cpu: also run the original ONNX model (float32) on the CPU with OpenCV DNN, with the same
pre- and post-processing, and print the time per call for both. This shows what quantisation to 8 bit
costs in detections and how much faster the Hailo is. The lines PHASE_*_START/END contain Unix times
for Netdata queries (CPU load, temperature).

Pre- and post-processing: postprocessing.py (based on nanodet.py of the OpenCV Zoo).
ONNX for --compare-cpu: object_detection_nanodet_2022nov.onnx from
https://huggingface.co/opencv/object_detection_nanodet (download command in README.md).

Usage:   ./venv/bin/python nanodet_check.py IMAGE [IMAGE ...] [--thr 0.35] [--resize letterbox|stretch]
         ./venv/bin/python nanodet_check.py IMAGE [IMAGE ...] --compare-cpu [--runs 100]
Default paths: models/nanodet.hef and models/nanodet.onnx (change with --hef / --onnx).
Output:  images with boxes in results/nanodet/
"""
import argparse
import math
import os
import statistics
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(BASE_DIR, "logs"), exist_ok=True)
os.environ.setdefault("HAILORT_LOGGER_PATH", os.path.join(BASE_DIR, "logs"))   # before importing Hailo

import cv2
import numpy as np
from picamera2.devices import Hailo

from postprocessing import COCO, nanodet_decode, nanodet_preprocess

HEF = os.path.join(BASE_DIR, "models", "nanodet.hef")
ONNX = os.path.join(BASE_DIR, "models", "nanodet.onnx")
OUT_DIR = os.path.join(BASE_DIR, "results", "nanodet")
SIZE = 416
MEAN = np.array([103.53, 116.28, 123.675], np.float32)   # BGR, from nanodet.py (only for the ONNX model)
STD = np.array([57.375, 57.12, 58.395], np.float32)


def stats(ms):
    s = sorted(ms)
    return (f"median {statistics.median(s):6.2f} ms | mean {statistics.mean(s):6.2f} ms | "
            f"p95 {s[math.ceil(0.95 * len(s)) - 1]:6.2f} ms | {1000 / statistics.mean(s):6.1f} frames/s")


def onnx_to_hef_layout(outs):
    """ONNX returns per stride [1,N,80] (after sigmoid) and [1,N,32]. Convert to the HEF layout (H,W,112, logits)
    so that the same nanodet_decode() is used for both. The sigmoid is undone for this (logit)."""
    by_n = {}
    for o in outs:
        o = o[0]
        by_n.setdefault(o.shape[0], {})["cls" if o.shape[1] == 80 else "reg"] = o
    res = {}
    for n, d in by_n.items():
        g = int(round(n ** 0.5))
        p = np.clip(d["cls"], 1e-7, 1 - 1e-7)
        res[f"onnx_{g}"] = np.concatenate([np.log(p / (1 - p)), d["reg"]], 1).reshape(g, g, 112)
    return res


def draw(dets, img, sx, sy, px, py, tag):
    """Map boxes from the 416 input back to the image, draw them and print them."""
    H, W = img.shape[:2]
    lines = []
    for (x1, y1, x2, y2), score, c in sorted(dets, key=lambda d: -d[1]):
        X1, X2 = np.clip([(x1 - px) / sx, (x2 - px) / sx], 0, W)
        Y1, Y2 = np.clip([(y1 - py) / sy, (y2 - py) / sy], 0, H)
        lines.append(f"{COCO[c]} {score:.2f} [{X1:.0f},{Y1:.0f},{X2:.0f},{Y2:.0f}]")
        cv2.rectangle(img, (int(X1), int(Y1)), (int(X2), int(Y2)), (0, 255, 0), 2)
        cv2.putText(img, f"{COCO[c]} {score:.2f}", (int(X1), max(int(Y1) - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    print(f"  [{tag}] {len(dets)} detections: " + (" | ".join(lines) if lines else "-"), flush=True)
    return img


def run_hailo(hef, prep, runs, thr, order):
    times, res = [], {}
    with Hailo(hef) as hailo:   # output FLOAT32: HailoRT dequantises UINT8 to float
        for p, (inp, *_rest) in prep.items():
            x = np.ascontiguousarray(cv2.cvtColor(inp, cv2.COLOR_BGR2RGB) if order == "rgb" else inp)
            for i in range(runs + 2):
                t0 = time.perf_counter(); r = hailo.run(x); t1 = time.perf_counter()
                if i >= 2:
                    times.append((t1 - t0) * 1000)
            res[p] = nanodet_decode({k: np.asarray(v) for k, v in r.items()}, SIZE, thr)
    return times, res


def run_cpu(onnx, prep, runs, thr):
    net = cv2.dnn.readNet(onnx)
    names = net.getUnconnectedOutLayersNames()
    print(f"CPU: OpenCV {cv2.__version__} DNN, threads {cv2.getNumThreads()}", flush=True)
    times, res = [], {}
    for p, (inp, *_rest) in prep.items():
        blob = ((inp.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]
        for i in range(runs + 2):
            t0 = time.perf_counter(); net.setInput(blob); outs = net.forward(names); t1 = time.perf_counter()
            if i >= 2:
                times.append((t1 - t0) * 1000)
        res[p] = nanodet_decode(onnx_to_hef_layout(outs), SIZE, thr)
    return times, res


def main():
    ap = argparse.ArgumentParser(description="Check the NanoDet HEF, optionally against the ONNX model on the CPU")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--hef", default=HEF)
    ap.add_argument("--onnx", default=ONNX)
    ap.add_argument("--thr", type=float, default=0.35, help="score threshold (0.35 as in nanodet.py)")
    ap.add_argument("--resize", choices=["letterbox", "stretch"], default="letterbox")
    ap.add_argument("--order", choices=["bgr", "rgb"], default="bgr", help="channel order sent to the HEF")
    ap.add_argument("--compare-cpu", action="store_true", help="also run the ONNX model on the CPU")
    ap.add_argument("--runs", type=int, default=100, help="timed runs per image with --compare-cpu")
    a = ap.parse_args()
    if a.runs < 1:
        ap.error("--runs must be at least 1")

    missing = [p for p in a.images if cv2.imread(p) is None]
    if missing:
        ap.error("cannot read image(s): " + ", ".join(missing))
    if not os.path.isfile(a.hef):
        ap.error(f"HEF not found: {a.hef}")
    if a.compare_cpu and not os.path.isfile(a.onnx):
        ap.error(f"ONNX model not found: {a.onnx} (download command in README, section Setup)")

    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    prep = {p: nanodet_preprocess(cv2.imread(p), SIZE, a.resize) for p in a.images}
    runs = a.runs if a.compare_cpu else 0

    results = {}
    if a.compare_cpu:
        print(f"PHASE_CPU_START {time.time():.0f}", flush=True)
        cpu_ms, results["cpu_onnx"] = run_cpu(a.onnx, prep, runs, a.thr)
        print(f"PHASE_CPU_END {time.time():.0f}", flush=True)
        print("CPU   (ONNX float32): " + stats(cpu_ms), flush=True)
        time.sleep(5)   # pause between the phases, so they are separate in Netdata
        print(f"PHASE_HAILO_START {time.time():.0f}", flush=True)
    hailo_ms, results["hailo_hef"] = run_hailo(a.hef, prep, runs, a.thr, a.order)
    if a.compare_cpu:
        print(f"PHASE_HAILO_END {time.time():.0f}", flush=True)
        print("Hailo (HEF int8):     " + stats(hailo_ms), flush=True)
        print("(time per call incl. Python and data transfer, without pre- and post-processing)", flush=True)

    print(f"\nDetections (threshold {a.thr:.2f}, resize={a.resize}, order={a.order})", flush=True)
    for p, (inp, sx, sy, px, py) in prep.items():
        stem = os.path.splitext(os.path.basename(p))[0]
        print(f"{stem}:", flush=True)
        for tag, res in results.items():
            img = draw(res[p], cv2.imread(p), sx, sy, px, py, tag)
            cv2.imwrite(os.path.join(OUT_DIR, f"nanodet_{stem}_{tag}_{a.resize}_{stamp}.jpg"), img)
    print("\nImages saved in", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
