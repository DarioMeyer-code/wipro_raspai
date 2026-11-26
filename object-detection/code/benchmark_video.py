#!/usr/bin/env python3
"""
Reproducible model comparison on a test video.

Every frame of the video goes through every selected model, as fast as possible and without the
30 fps limit of the camera, so all models see exactly the same frames. Pre-processing is the same
as in the stream: resize to the model input and BGR -> RGB (NanoDet: letterbox 416, BGR).
Model discovery comes from stream_detection.py, class names and NanoDet post-processing from
postprocessing.py. Models with "nanodet" in the file name (e.g. models/nanodet.hef) are treated as NanoDet.
Supported types: detection, classification, nanodet. Test videos B and C of the guide are installed with
hailo-apps: /usr/local/hailo/resources/videos/example.mp4 and tiling_visdrone_720p.mp4.

Usage:  ./venv/bin/python benchmark_video.py --video testdata/<video>.mp4
        options: --models yolov8m_h10.hef yolov11m_h10.hef  --threshold 0.5  --samples 3
Output (results/):
  benchmark_<video>_<time>_summary.csv   one row per model (with video and date); t_start/t_end (Unix time) for Netdata queries
  benchmark_<video>_<time>_frames.csv    one row per frame and model (raw data)
  frames/<video>_<model>_<nr>.jpg        sample frames with boxes
Stop the stream first: the Hailo and the camera can only be used by one process.
"""
import argparse
import csv
import math
import os
import statistics
import sys
import time
from collections import Counter
from datetime import datetime

# Import stream_detection first: it sets HAILORT_LOGGER_PATH (hailort.log -> logs/)
# before HailoRT is loaded.
from stream_detection import BASE_DIR, cpu_temp, discover_models, load_imagenet_labels

import cv2
import numpy as np
from picamera2.devices import Hailo
from postprocessing import COCO, nanodet_decode, nanodet_preprocess

RESULTS = os.path.join(BASE_DIR, "results")


def video_info(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Cannot read video: {path}")
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return n, fps, w, h


def iter_frames(path):
    """Read frames one by one (900 frames at 1280x720 would need about 2.5 GB in memory)."""
    cap = cv2.VideoCapture(path)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f                                # BGR
    cap.release()


def postprocess(info, result, threshold, imagenet):
    """Convert a result into a list [(label, score, box|None)]."""
    out = []
    if info["type"] == "nanodet":
        dets, (w, h, s, px, py) = result
        for (x1, y1, x2, y2), score, c in dets:
            if score >= threshold:
                box = (max(0.0, (x1 - px) / s / w), max(0.0, (y1 - py) / s / h),
                       min(1.0, (x2 - px) / s / w), min(1.0, (y2 - py) / s / h))
                out.append((COCO[c], float(score), box))
        return out
    if info["type"] == "detection":
        for cls_id, boxes in enumerate(result):
            for y0, x0, y1, x1, score in boxes:
                if score >= threshold:
                    out.append((COCO[cls_id] if cls_id < len(COCO) else f"class {cls_id}",
                                float(score), (x0, y0, x1, y1)))
    else:
        probs = np.asarray(result, dtype=np.float32).flatten()
        for idx in np.argsort(probs)[::-1][:3]:
            out.append((imagenet[idx] if imagenet else f"class {idx}", float(probs[idx]), None))
    return out


def draw(img, dets, title):
    h, w = img.shape[:2]
    for i, (label, score, box) in enumerate(dets):
        if box:
            x0, y0, x1, y1 = box
            p0, p1 = (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h))
            cv2.rectangle(img, p0, p1, (0, 255, 0), 2)
            cv2.putText(img, f"{label} {score:.0%}", (p0[0] + 4, p0[1] + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(img, f"{i + 1}. {label} {score:.0%}", (12, 32 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(img, title, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--models", nargs="*", help="file names; default: all supported models")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--samples", type=int, default=3, help="number of sample frames per model")
    args = ap.parse_args()

    os.makedirs(os.path.join(RESULTS, "frames"), exist_ok=True)
    n_frames, vfps, vw, vh = video_info(args.video)
    vname = os.path.splitext(os.path.basename(args.video))[0]
    print(f"Video: {vname} | about {n_frames} frames | {vfps:.1f} fps | {vw}x{vh}", flush=True)

    models = discover_models()
    for k, v in models.items():
        if "nanodet" in k:
            v["type"] = "nanodet"
    supported = [k for k, v in models.items() if v["type"] in ("detection", "classification", "nanodet")]
    chosen = args.models or supported
    unknown = [m for m in chosen if m not in supported]
    if unknown:
        sys.exit(f"Not usable for the benchmark: {', '.join(unknown)}. Available: {', '.join(supported)}")
    imagenet = load_imagenet_labels()
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    base = os.path.join(RESULTS, f"benchmark_{vname}_{stamp}")
    sample_idx = [int(n_frames * (i + 1) / (args.samples + 1)) for i in range(args.samples)]
    summary = []

    with open(base + "_frames.csv", "w", newline="") as ff:
        fw = csv.writer(ff)
        fw.writerow(["model", "frame", "preprocess_ms", "inference_ms", "n_results", "labels"])
        for name in chosen:
            info = models[name]
            temp_start = cpu_temp()
            t_start = time.time()
            with Hailo(info["path"]) as hailo:
                mh, mw, _ = hailo.get_input_shape()
                hailo.run(np.zeros((mh, mw, 3), np.uint8))          # warm-up, not measured
                inf_times, pre_times, counts, labels_all = [], [], [], Counter()
                t_hailo_total = 0.0
                for i, frame in enumerate(iter_frames(args.video)):
                    t0 = time.time()
                    if info["type"] == "nanodet":
                        inp, s_, _, px_, py_ = nanodet_preprocess(frame, mw, "letterbox")   # stays BGR
                    else:
                        inp = cv2.cvtColor(cv2.resize(frame, (mw, mh), interpolation=cv2.INTER_AREA),
                                           cv2.COLOR_BGR2RGB)
                    t1 = time.time()
                    result = hailo.run(inp)
                    t2 = time.time()
                    if info["type"] == "nanodet":   # post-processing on the CPU, not part of inference_ms
                        raw = nanodet_decode({k: np.asarray(v) for k, v in result.items()}, mw, min(args.threshold, 0.35))
                        result = (raw, (frame.shape[1], frame.shape[0], s_, px_, py_))
                    dets = postprocess(info, result, args.threshold, imagenet)
                    pre_times.append((t1 - t0) * 1000)
                    inf_times.append((t2 - t1) * 1000)
                    t_hailo_total += (t2 - t0)            # pre-processing + inference, without video decoding
                    counts.append(len(dets))
                    labels_all.update(d[0] for d in (dets if info["type"] in ("detection", "nanodet") else dets[:1]))
                    fw.writerow([name, i, round(pre_times[-1], 2), round(inf_times[-1], 2), len(dets),
                                 ";".join(f"{l}:{s:.2f}" for l, s, _ in dets)])
                    if i in sample_idx:
                        img = draw(frame.copy(), dets, f"{name} | frame {i} | {inf_times[-1]:.1f} ms")
                        cv2.imwrite(os.path.join(RESULTS, "frames",
                                                 f"{vname}_{os.path.splitext(name)[0]}_{i:04d}.jpg"), img)
            row = {
                "video": vname, "date": f"{datetime.now():%Y-%m-%d}",
                "model": name, "type": info["type"], "frames": len(inf_times),
                "inference_ms_mean": round(statistics.mean(inf_times), 2),
                "inference_ms_median": round(statistics.median(inf_times), 2),
                "inference_ms_p95": round(sorted(inf_times)[math.ceil(0.95 * len(inf_times)) - 1], 2),   # nearest rank
                "preprocess_ms_mean": round(statistics.mean(pre_times), 2),
                "throughput_fps": round(len(inf_times) / t_hailo_total, 1),
                "results_per_frame": round(statistics.mean(counts), 2),
                "top_labels": "; ".join(f"{l} ({c})" for l, c in labels_all.most_common(5)),
                "temp_start_c": round(temp_start, 1), "temp_end_c": round(cpu_temp(), 1),
                "threshold": args.threshold,
                "t_start": round(t_start), "t_end": round(time.time()),
            }
            summary.append(row)
            print(f"{name:22s} {row['inference_ms_mean']:6.1f} ms (Median {row['inference_ms_median']}, "
                  f"p95 {row['inference_ms_p95']}) | {row['throughput_fps']:6.1f} fps | "
                  f"{row['results_per_frame']} results/frame | {row['top_labels']}", flush=True)

    if not summary:
        sys.exit("No model was measured.")
    with open(base + "_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"\nResults: {base}_summary.csv / _frames.csv, sample frames: results/frames/", flush=True)


if __name__ == "__main__":
    main()
