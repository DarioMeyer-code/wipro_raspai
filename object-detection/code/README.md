# Object detection – own scripts (level 3)

> **TODO: copy the scripts from the Pi into this folder** (`~/Documents/Capabilities/Object_Detection/` on `wiproraspai`), then commit them together with any changes to this README. Do not copy `venv/`, `testdata/*.mp4`, `logs/`, `results/` or `snapshots/` (see `.gitignore`).
>
> ```bash
> # from the laptop, in the repository root
> scp wiprouser@wiproraspai:~/Documents/Capabilities/Object_Detection/{stream_detection.py,record_testvideo.py,benchmark_video.py,start_stream.sh,stop_stream.sh} object-detection/code/
> scp -r wiprouser@wiproraspai:~/Documents/Capabilities/Object_Detection/labels object-detection/code/
> ```

The code was written with AI assistance (Claude) and checked by the team: the COCO class list is identical to the official `coco.txt`, the ImageNet labels were verified with the banana test, and all scripts were run on the target platform.

## Files

| File | Purpose |
|---|---|
| `stream_detection.py` (v3, ~460 lines) | Browser stream with model and source selection, `/stats`, `/snapshot`, CSV measurements |
| `start_stream.sh [seconds]` / `stop_stream.sh` | Start the stream (default 2 h, only if not already running) / stop it and release camera and Hailo |
| `record_testvideo.py` | Record a test video with Camera Module 3, without AI |
| `benchmark_video.py` | Reproducible model comparison on a test video |
| `labels/imagenet_classes.txt` | ImageNet class names for ResNet ([PyTorch Hub](https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt)) |

Earlier versions (`stream_detection_v1.py`, `_v2.py`) do not need to be copied. The git history replaces them from now on.

## Setup (once)

The scripts use the system packages Picamera2, Hailo, OpenCV and NumPy. Only FastAPI and uvicorn are installed, in a venv without sudo:

```bash
cd ~/Documents/Capabilities/Object_Detection
python3 -m venv --system-site-packages venv
./venv/bin/pip install fastapi uvicorn        # tested: fastapi 0.143.0, uvicorn 0.54.0
```

Undo: delete `venv/`.

## Browser stream

```bash
./start_stream.sh            # or: ./venv/bin/python stream_detection.py --model ... --threshold 0.5 --port 8000
./stop_stream.sh
```

Open `http://wiproraspai:8000` (Tailscale only).

| Endpoint | Content |
|---|---|
| `/` | Web page: model and source selection, threshold, snapshot, comparison table per model and source |
| `/stream.mjpg` | MJPEG stream |
| `/stats` | Current values as JSON (fps, Hailo ms, temperature, detections) |
| `/snapshot` | Saves the current frame as JPEG in `snapshots/` |

Options: `--model --threshold --width --height --quality --port --host`.

- Models are found automatically in `/usr/share/hailo-models/*_h10.hef` and `./models/*.hef`. The type is derived from the HEF outputs: an NMS output means detection, 1000 values mean classification, anything else is shown as "not supported".
- Sources: `Camera (live)` or every `testdata/*.mp4`. While a video plays, the camera is released.
- Measurements: every 2 s to `logs/measurements_<date>_v3.csv` (time, model, type, source, fps, inference_ms, temp, n_detections, threshold).
- `hailort.log` is redirected to `logs/` via `HAILORT_LOGGER_PATH`. This variable must be set **before** Hailo is imported.

## Test video and benchmark

Stop the stream first, because the camera can only be opened by one process.

```bash
./venv/bin/python record_testvideo.py --name A_buero --seconds 30
./venv/bin/python benchmark_video.py --video testdata/<video>.mp4 [--models ...] [--threshold 0.5] [--samples 5]
```

- Recording: sensor mode 2304×1296 → 1280×720, 30 fps, continuous autofocus, software H.264 (`LibavH264Encoder`, 8 Mbit/s; the Pi 5 has no hardware H.264 encoder).
- Benchmark: reads the video frame by frame. Per model: one warm-up inference (not measured), then every frame goes through resize to the model input, BGR→RGB, Hailo inference and evaluation.
- Output: `results/benchmark_<video>_<time>_summary.csv`, `..._frames.csv`, and `results/frames/*.jpg` (sample frames with boxes). Copy the summary into [`../results/`](../results/) and commit it.

**Tested with:** Python 3.13.5, Picamera2 0.3.37, OpenCV 4.10.0, NumPy 2.2.4, HailoRT 5.1.1, 13.–15.10.2026.
