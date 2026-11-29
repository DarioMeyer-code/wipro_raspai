#!/usr/bin/env python3
"""
Live vision stream in the browser, with model and source selection.

Reads Camera Module 3 (or a test video), runs the selected HEF on the Hailo-10H and sends the
result as an MJPEG stream. The server listens only on the Tailscale IP of the Pi.

Supported model types (detected from the HEF outputs):
  detection       YOLO HEFs with NMS on the chip
  classification  ResNet (1000 ImageNet classes)
  nanodet         NanoDet compiled with the Dataflow Compiler (models/nanodet.hef)
  pose            YOLOv8-pose
  segmentation    YOLOv5-seg
Post-processing for nanodet, pose and segmentation runs on the CPU (postprocessing.py).

Models are found in /usr/share/hailo-models/*_h10.hef and ./models/*.hef. Test videos: ./testdata/*.mp4.
Measurements are written every 2 s to logs/measurements_<date>.csv.

Based on: Picamera2 example mjpeg_server.py and the Hailo class picamera2.devices.Hailo
(https://github.com/raspberrypi/picamera2-examples); idea of an MJPEG stream with FastAPI from
Sam Meech-Ward, "Every Developer Needs a Raspberry Pi" (https://www.youtube.com/watch?v=Vp4glSVPT8o).

Start:  ./venv/bin/python stream_detection.py   ->  http://<pi-hostname>:8000 (Tailscale only)
Stop:   Ctrl+C
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "logs")
SNAP_DIR = os.path.join(BASE_DIR, "snapshots")
os.makedirs(LOG_DIR, exist_ok=True)
os.environ.setdefault("HAILORT_LOGGER_PATH", LOG_DIR)   # write hailort.log to logs/, must be set before importing Hailo

import argparse
import csv
import glob
import subprocess
import threading
import time
from collections import defaultdict
from datetime import datetime

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from hailo_platform import HEF
from libcamera import controls
from picamera2 import Picamera2
from picamera2.devices import Hailo

import postprocessing as pp
from postprocessing import COCO

SYSTEM_MODELS = "/usr/share/hailo-models"
OWN_MODELS = os.path.join(BASE_DIR, "models")
ZOO_MODELS = "/usr/local/hailo/resources/models"
IMAGENET_FILE = os.path.join(BASE_DIR, "labels", "imagenet_classes.txt")
TESTDATA = os.path.join(BASE_DIR, "testdata")
CAMERA = "Camera (live)"



def load_imagenet_labels():
    try:
        with open(IMAGENET_FILE) as f:
            labels = [line.strip() for line in f if line.strip()]
        return labels if len(labels) == 1000 else None
    except OSError:
        return None


def classify_hef(path):
    """Derive the model type from the HEF outputs, without occupying the Hailo."""
    try:
        hef = HEF(path)
        inp = hef.get_input_vstream_infos()[0].shape
        outs = hef.get_output_vstream_infos()
    except Exception as e:
        return {"type": "error", "note": str(e)}
    names = [o.name for o in outs]
    if len(outs) == 1 and "nms" in names[0].lower():
        return {"type": "detection", "input": inp, "note": "Object detection (NMS on the chip)"}
    if len(outs) == 3 and all(o.shape[-1] == 112 for o in outs):
        return {"type": "nanodet", "input": inp,
                "note": "Object detection NanoDet (compiled by us, post-processing on the CPU)"}
    if len(outs) == 1 and int(np.prod(outs[0].shape)) == 1000:
        return {"type": "classification", "input": inp, "note": "Classification (ImageNet, 1000 classes)"}
    if len(outs) == 9 and any(o.shape[-1] == 51 for o in outs):
        return {"type": "pose", "input": inp, "note": "Pose (YOLOv8-pose, 17 keypoints, post-processing on the CPU)"}
    if len(outs) == 4 and any(tuple(o.shape) == (160, 160, 32) for o in outs):
        return {"type": "segmentation", "input": inp,
                "note": "Instance segmentation (YOLOv5-seg, post-processing on the CPU, threshold ~0.25)"}
    kind = "Pose" if "pose" in path else "Segmentation" if "seg" in path else "Unknown"
    return {"type": "unsupported", "input": inp,
            "note": f"{kind}: {len(outs)} raw outputs, post-processing not implemented"}


def model_source(path):
    """bundled: installed with hailo-h10-all; model zoo: link into the hailo-apps resources; own: file in models/."""
    if not path.startswith(OWN_MODELS):
        return "bundled"
    if os.path.islink(path):
        return "model zoo" if os.path.realpath(path).startswith(ZOO_MODELS) else "linked"
    return "own"


def discover_models():
    files = sorted(glob.glob(os.path.join(SYSTEM_MODELS, "*_h10.hef")))
    files += sorted(glob.glob(os.path.join(OWN_MODELS, "*.hef")))
    models = {}
    for p in files:
        info = classify_hef(p)
        info.update({"path": p, "source": model_source(p)})
        models[os.path.basename(p)] = info
    return models


def discover_sources():
    return [CAMERA] + sorted(os.path.basename(p) for p in glob.glob(os.path.join(TESTDATA, "*.mp4")))


def tailscale_ip():
    """Tailscale IPv4 of the Pi. The server listens only there (not in the LAN or on the internet)."""
    try:
        return subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True,
                              check=True).stdout.split()[0]
    except Exception:
        return "127.0.0.1"


def cpu_temp():
    """Temperature of the Raspberry Pi SoC (not of the Hailo-10H)."""
    try:
        return int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000
    except Exception:
        return float("nan")


class Detector:
    """Loop: get frame -> Hailo inference -> draw result -> JPEG for the stream."""

    def __init__(self, models, start_model, threshold, main_size, jpeg_quality):
        self.models = models
        self.threshold = threshold
        self.jpeg_quality = jpeg_quality
        self.main_w, self.main_h = main_size
        self.imagenet = load_imagenet_labels()
        self.frame = None
        self.cond = threading.Condition()
        self.lock = threading.Lock()          # protects model switching
        self.running = True
        self.shutting_down = lambda: False   # set in main() to the server state
        self.hailo, self.model_name, self.model_info = None, None, None
        self.stats = {"fps": 0.0, "inference_ms": 0.0, "detections": [], "temp_c": 0.0}
        self.summary = defaultdict(lambda: {"samples": 0, "fps": 0.0, "inference_ms": 0.0,
                                            "detections": 0.0, "temp_max": 0.0})
        self.csv_path = os.path.join(LOG_DIR, f"measurements_{datetime.now():%Y%m%d}.csv")
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="") as f:
                csv.writer(f).writerow(["timestamp", "source", "model", "type", "fps", "inference_ms",
                                        "temp_c", "n_detections", "threshold"])
        self.load_model(start_model)

        self.src_lock = threading.Lock()      # protects source switching
        self.picam2, self.cap = None, None
        self.source = CAMERA
        self.open_camera()

    def open_camera(self):
        self.picam2 = Picamera2()
        # Camera Module 3: sensor mode 2304x1296 (16:9, full field of view, 30 fps)
        mode = next((m for m in self.picam2.sensor_modes if m["size"] == (2304, 1296)), None)
        cfg = self.picam2.create_video_configuration(
            main={"size": (self.main_w, self.main_h), "format": "RGB888"},   # for OpenCV (BGR in memory)
            lores={"size": (640, 640), "format": "BGR888"},                 # for the Hailo (RGB in memory)
            sensor={"output_size": mode["size"], "bit_depth": mode["bit_depth"]} if mode else None,
            controls={"FrameRate": 30})
        self.picam2.configure(cfg)
        self.picam2.start()
        # Camera Module 3 has autofocus, but Picamera2 does not enable it by default
        if "AfMode" in self.picam2.camera_controls:
            self.picam2.set_controls({"AfMode": controls.AfModeEnum.Continuous})

    def close_camera(self):
        if self.picam2:
            self.picam2.stop()
            self.picam2.close()
            self.picam2 = None

    def set_source(self, name):
        if name not in discover_sources():               # only the camera or a file in testdata/
            raise ValueError(f"Source not found: {name}")
        with self.src_lock:
            if self.cap:
                self.cap.release()
                self.cap = None
            if name == CAMERA:
                if not self.picam2:
                    self.open_camera()
            else:
                self.close_camera()                      # release the camera
                self.cap = cv2.VideoCapture(os.path.join(TESTDATA, name))
                self.video_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
                self.next_t = time.time()
            self.source = name
        print(f"[{datetime.now():%H:%M:%S}] Source: {name}", flush=True)

    def get_frame(self):
        """Return (main_bgr 1280x720, lores_rgb 640x640), for camera and video alike."""
        with self.src_lock:
            if self.picam2:
                (main, lores), _ = self.picam2.capture_arrays(["main", "lores"])
                return main, lores
            ok, frame = self.cap.read()
            if not ok:                                    # end of video -> start again
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"Video cannot be read: {self.source}")
            main = cv2.resize(frame, (self.main_w, self.main_h))
            lores = cv2.cvtColor(cv2.resize(frame, (640, 640), interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_BGR2RGB)
            # play the video at most at its original speed. If the model is slower, every frame is still
            # processed and the video plays more slowly (the camera skips frames instead).
            self.next_t += 1.0 / self.video_fps
            delay = self.next_t - time.time()
            if delay > 0:
                time.sleep(delay)
            else:
                self.next_t = time.time()
            return main, lores

    def load_model(self, name):
        info = self.models.get(name)
        if not info or info["type"] not in ("detection", "classification", "nanodet", "pose", "segmentation"):
            raise ValueError(f"Model not supported: {name}")
        if info["type"] == "classification" and not self.imagenet:
            raise ValueError("ImageNet labels missing (labels/imagenet_classes.txt)")
        t = time.time()
        # Pause inference while switching: loading a model during a running inference
        # on the same Hailo device froze the program.
        with self.lock:
            if self.hailo:
                self.hailo.close()
            self.hailo = Hailo(info["path"])
            self.model_name, self.model_info = name, info
            self.model_h, self.model_w, _ = self.hailo.get_input_shape()
        load_s = round(time.time() - t, 2)
        print(f"[{datetime.now():%H:%M:%S}] Model loaded: {name} ({info['type']}) in {load_s} s",
              flush=True)
        return load_s

    def draw_detection(self, img, result):
        dets = []
        for cls_id, boxes in enumerate(result):
            for y0, x0, y1, x1, score in boxes:           # coordinates normalised to 0..1
                if score < self.threshold:
                    continue
                p0 = (int(x0 * self.main_w), int(y0 * self.main_h))
                p1 = (int(x1 * self.main_w), int(y1 * self.main_h))
                name = COCO[cls_id] if cls_id < len(COCO) else f"class {cls_id}"
                cv2.rectangle(img, p0, p1, (0, 255, 0), 2)
                cv2.putText(img, f"{name} {score:.0%}", (p0[0] + 4, p0[1] + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                dets.append({"label": name, "score": round(float(score), 2)})
        return dets

    def draw_nanodet(self, img, raw, geo):
        """raw = decode() result in the 416 letterbox space; geo = (scale, pad_x, pad_y) maps it back to the main image."""
        s, px, py = geo
        dets = []
        for (x1, y1, x2, y2), score, c in sorted(raw, key=lambda d: -d[1]):
            if score < self.threshold:
                continue
            p0 = (int(max(0, (x1 - px) / s)), int(max(0, (y1 - py) / s)))
            p1 = (int(min(self.main_w, (x2 - px) / s)), int(min(self.main_h, (y2 - py) / s)))
            name = COCO[c]
            cv2.rectangle(img, p0, p1, (0, 255, 0), 2)
            cv2.putText(img, f"{name} {score:.0%}", (p0[0] + 4, p0[1] + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            dets.append({"label": name, "score": round(float(score), 2)})
        return dets

    def draw_classification(self, img, result):
        probs = np.asarray(result, dtype=np.float32).flatten()
        dets = []
        for rank, idx in enumerate(np.argsort(probs)[::-1][:3]):
            score = float(probs[idx])
            label = self.imagenet[idx] if self.imagenet else f"class {idx}"
            cv2.putText(img, f"{rank + 1}. {label} {score:.0%}", (12, 32 + rank * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            dets.append({"label": label, "score": round(score, 2)})
        return dets

    def loop(self):
        n, t0, inf_sum, det_sum = 0, time.time(), 0.0, 0
        while self.running:
            try:
                main, lores = self.get_frame()
                with self.lock:
                    name, info, hailo = self.model_name, self.model_info, self.hailo
                    if info["type"] == "nanodet":                 # BGR main image as letterbox, as in the calibration
                        inp, sc, _, px, py = pp.nanodet_preprocess(main, self.model_w, "letterbox")
                    else:
                        inp = lores
                        if (self.model_w, self.model_h) != (640, 640):
                            inp = cv2.resize(lores, (self.model_w, self.model_h), interpolation=cv2.INTER_AREA)
                    t_inf = time.time()
                    result = hailo.run(inp)
                    inf_ms = (time.time() - t_inf) * 1000
                    if isinstance(result, dict):   # copy: holding the raw buffers makes close() hang when switching models
                        result = {k: np.array(v, copy=True) for k, v in result.items()}
                post_ms = None
                if info["type"] == "nanodet":                     # post-processing on the CPU
                    t_post = time.time()
                    raw = pp.nanodet_decode({k: np.asarray(v) for k, v in result.items()}, self.model_w,
                                         min(self.threshold, 0.35))
                    post_ms = (time.time() - t_post) * 1000

                if (name, self.source) != getattr(self, "_cur_model", None):   # restart the measuring window after a model or source switch
                    self._cur_model = (name, self.source)
                    n, t0, inf_sum, det_sum = 0, time.time(), 0.0, 0

                if info["type"] == "detection":
                    dets = self.draw_detection(main, result)
                elif info["type"] == "nanodet":
                    dets = self.draw_nanodet(main, raw, (sc, px, py))
                elif info["type"] in ("pose", "segmentation"):   # post-processing and drawing on the CPU
                    t_post = time.time()
                    if info["type"] == "pose":
                        dets = pp.pose(result, (self.model_w, self.model_h), main, self.threshold)
                    else:
                        dets = pp.segmentation(result, (self.model_w, self.model_h), main, self.threshold, labels=COCO)
                    post_ms = (time.time() - t_post) * 1000
                else:
                    dets = self.draw_classification(main, result)

                post_txt = f" + Post {post_ms:.0f} ms" if post_ms is not None else ""
                status = (f"{self.stats['fps']:.1f} fps | Hailo {inf_ms:.0f} ms{post_txt} | "
                          f"CPU {self.stats['temp_c']:.0f} C | {name} | {self.source}")
                cv2.putText(main, status, (10, self.main_h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 255), 2)
                ok, jpg = cv2.imencode(".jpg", main, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
                if ok:
                    with self.cond:
                        self.frame = jpg.tobytes()
                        self.cond.notify_all()

                n += 1
                inf_sum += inf_ms
                det_sum += len(dets)
                self.stats.update({"inference_ms": round(inf_ms, 1), "detections": dets})
                if time.time() - t0 >= 2.0:
                    self.record(name, info["type"], n / (time.time() - t0), inf_sum / n, det_sum / n)
                    n, t0, inf_sum, det_sum = 0, time.time(), 0.0, 0
            except Exception as e:                     # keep the stream alive, show the error in the log
                print(f"[{datetime.now():%H:%M:%S}] Error in the inference loop: {e}", flush=True)
                time.sleep(1)

    def record(self, name, mtype, fps, inf_ms, n_det):
        temp = cpu_temp()
        self.stats.update({"fps": round(fps, 1), "temp_c": round(temp, 1)})
        s = self.summary[f"{name} | {self.source}"]   # running mean per model and source
        k = s["samples"] + 1
        s["fps"] += (fps - s["fps"]) / k
        s["inference_ms"] += (inf_ms - s["inference_ms"]) / k
        s["detections"] += (n_det - s["detections"]) / k
        s["temp_max"] = max(s["temp_max"], temp)
        s["samples"] = k
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow([datetime.now().isoformat(timespec="seconds"), self.source, name, mtype,
                                    round(fps, 2), round(inf_ms, 2), round(temp, 1),
                                    round(n_det, 2), self.threshold])
        print(f"[{datetime.now():%H:%M:%S}] {self.source} | {name} | {fps:.1f} fps | Hailo {inf_ms:.1f} ms | "
              f"CPU {temp:.1f} C | {[d['label'] for d in self.stats['detections']]}", flush=True)

    def frames(self):
        # End the stream when the server shuts down; otherwise an open browser blocks Ctrl+C and pkill
        while self.running and not self.shutting_down():
            with self.cond:
                self.cond.wait(timeout=2)
                frame = self.frame
            if frame:
                yield (b"--FRAME\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                       str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n")

    def stop(self):
        self.running = False
        time.sleep(0.3)
        self.close_camera()
        if self.cap:
            self.cap.release()
        if self.hailo:
            self.hailo.close()


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>WIPRO RaspAI – Live</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{font-family:sans-serif;background:#111;color:#eee;margin:16px}
img{max-width:100%;border:1px solid #444}button,select,input{padding:6px 10px;margin:6px 6px 6px 0}
table{border-collapse:collapse;margin-top:10px}td,th{border:1px solid #444;padding:4px 8px;text-align:right}
th{background:#222}td:first-child,th:first-child{text-align:left}.dis{color:#777}#m{color:#8f8}
#s{font-family:monospace;white-space:pre;font-size:12px}</style></head><body>
<h2>WIPRO RaspAI – Vision (Hailo-10H, Camera Module 3)</h2>
<img src="/stream.mjpg"><br>
Source: <select id="source" onchange="setSource(this.value)"></select>
Model: <select id="model" onchange="setModel(this.value)"></select>
Threshold: <input id="th" type="number" min="0.05" max="0.95" step="0.05" style="width:70px"
 onchange="fetch('/threshold?value='+this.value,{method:'POST'})">
<button onclick="snap()">Save snapshot</button><span id="m"></span>
<h3>Comparison since start (mean values)</h3><table id="t"></table>
<details><summary>Raw data /stats</summary><div id="s"></div></details>
<script>
function msg(t){document.getElementById('m').textContent=t}
function snap(){fetch('/snapshot',{method:'POST'}).then(r=>r.json()).then(j=>msg(j.ok?('Saved: '+j.file):('Error: '+j.error)))}
function setSource(n){msg('Switching source ...');fetch('/source?name='+encodeURIComponent(n),{method:'POST'})
 .then(r=>r.json()).then(j=>msg(j.ok?('Source: '+n):('Error: '+j.error)))}
fetch('/sources').then(r=>r.json()).then(j=>{const s=document.getElementById('source');
 for(const k of j.sources){const o=document.createElement('option');o.value=k;o.textContent=k;
 if(k==j.active)o.selected=true;s.appendChild(o)}});
function setModel(n){msg('Loading '+n+' ...');fetch('/model?name='+encodeURIComponent(n),{method:'POST'})
 .then(r=>r.json()).then(j=>msg(j.ok?('Loaded: '+n+' ('+j.load_s+' s)'):('Error: '+j.error)))}
fetch('/models').then(r=>r.json()).then(j=>{const s=document.getElementById('model');
 for(const [k,v] of Object.entries(j.models)){const o=document.createElement('option');o.value=k;
 o.textContent=k+' – '+v.note+' ['+v.source+']';if(!['detection','classification','nanodet','pose','segmentation'].includes(v.type)){
 o.disabled=true;o.className='dis'}if(k==j.active)o.selected=true;s.appendChild(o)}
 document.getElementById('th').value=j.threshold});
setInterval(()=>fetch('/stats').then(r=>r.json()).then(j=>{
 document.getElementById('s').textContent=JSON.stringify(j.current,null,1);
 let h='<tr><th>Model | Source</th><th>Samples (2 s each)</th><th>fps</th><th>Hailo ms</th><th>Results/frame</th><th>max CPU °C</th></tr>';
 for(const [k,v] of Object.entries(j.summary)){h+=`<tr><td>${k}</td><td>${v.samples}</td><td>${v.fps.toFixed(1)}</td>
 <td>${v.inference_ms.toFixed(1)}</td><td>${v.detections.toFixed(2)}</td><td>${v.temp_max.toFixed(1)}</td></tr>`}
 document.getElementById('t').innerHTML=h}),1000)
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description="Hailo vision as a private MJPEG stream with model selection")
    ap.add_argument("--model", default="yolov8m_h10.hef", help="model at start (file name)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--quality", type=int, default=75, help="JPEG quality (bandwidth)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default=None, help="default: Tailscale IP of the Pi (private)")
    args = ap.parse_args()

    models = discover_models()
    for k, v in models.items():
        print(f"  {k:28s} {v['type']:15s} {v['note']}", flush=True)
    det = Detector(models, args.model, args.threshold, (args.width, args.height), args.quality)
    threading.Thread(target=det.loop, daemon=True).start()

    app = FastAPI(title="WIPRO RaspAI Stream")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return PAGE

    @app.get("/stream.mjpg")
    def stream():
        return StreamingResponse(det.frames(), media_type="multipart/x-mixed-replace; boundary=FRAME")

    @app.get("/models")
    def list_models():
        public = {k: {x: v[x] for x in ("type", "note", "source")} for k, v in models.items()}
        return {"models": public, "active": det.model_name, "threshold": det.threshold}

    @app.post("/model")
    def set_model(name: str):
        try:
            return {"ok": True, "load_s": det.load_model(name)}
        except Exception as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=400)

    @app.get("/sources")
    def list_sources():
        return {"sources": discover_sources(), "active": det.source}

    @app.post("/source")
    def set_source(name: str):
        try:
            det.set_source(name)
            return {"ok": True}
        except Exception as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=400)

    @app.post("/threshold")
    def set_threshold(value: float):
        det.threshold = min(max(value, 0.05), 0.95)
        return {"threshold": det.threshold}

    @app.get("/stats")
    def stats():
        cur = dict(det.stats, source=det.source, model=det.model_name, type=det.model_info["type"], threshold=det.threshold)
        return {"current": cur, "summary": dict(det.summary)}

    @app.post("/snapshot")
    def snapshot():
        os.makedirs(SNAP_DIR, exist_ok=True)
        src = "live" if det.source == CAMERA else os.path.splitext(det.source)[0]
        name = f"Stream_{os.path.splitext(det.model_name)[0]}_{src}_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        with det.cond:
            data = det.frame
        if not data:                                     # no frame yet right after the start
            return JSONResponse({"ok": False, "error": "no frame yet"}, status_code=503)
        with open(os.path.join(SNAP_DIR, name), "wb") as f:
            f.write(data)
        return {"ok": True, "file": name}

    host = args.host or tailscale_ip()
    print(f"Stream: http://{host}:{args.port}", flush=True)
    try:
        server = uvicorn.Server(uvicorn.Config(app, host=host, port=args.port, log_level="warning"))
        det.shutting_down = lambda: server.should_exit
        server.run()
    finally:
        det.stop()


if __name__ == "__main__":
    main()
