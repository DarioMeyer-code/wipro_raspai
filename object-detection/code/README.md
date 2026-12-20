# Object detection: own scripts

Scripts for the own extension of the object-detection capability ([README, chapter 1](../README.md#own-extension-browser-stream-and-benchmark)) and for the external model NanoDet ([chapter 2](../build_hef/README.md)). They run on the Raspberry Pi 5 with the AI HAT+ 2 and Camera Module 3.

The code was written with AI assistance (Claude) and checked by the team: the COCO class list is identical to the official `coco.txt`, the ImageNet labels were verified with the banana test, and all scripts were run on the target platform.

---

## Table of Contents

- [Files](#files)
- [Setup (once)](#setup-once)
- [Browser stream](#browser-stream)
- [Benchmark on a test video](#benchmark-on-a-test-video)
- [NanoDet check](#nanodet-check)

---

## Files

| File | Purpose |
|---|---|
| `stream_detection.py` | Tool: live stream in the browser with model and source selection, `/stats`, `/snapshot`, CSV measurements |
| `benchmark_video.py` | Tool: model comparison on a test video; every model gets the same frames ([README 3.2](../README.md#32-results)) |
| `nanodet_check.py` | Tool: checks the compiled NanoDet HEF on images; with `--compare-cpu` also runs the original ONNX model on the CPU ([README 3.2](../README.md#32-results), "External model NanoDet: CPU vs. Hailo") |
| `postprocessing.py` | Library used by the three tools: COCO class names and the post-processing on the CPU for NanoDet, pose and instance segmentation |
| `pose_utils.py` | Pose post-processing from [picamera2-examples](https://github.com/raspberrypi/picamera2-examples) (`examples/hailo/pose_utils.py`, BSD-2-Clause), copied unchanged |
| `models/nanodet.hef` | NanoDet-Plus-m-1.5x, compiled by us with the Dataflow Compiler 5.1.0 for the Hailo-10H ([chapter 2](../build_hef/README.md)) |
| `requirements.txt` | Python packages for the venv (FastAPI, uvicorn); everything else comes from the system |
| `labels/imagenet_classes.txt` | ImageNet class names for ResNet ([PyTorch Hub](https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt)) |

The tools create `logs/`, `results/` and `snapshots/` in this folder. Git ignores them, together with `venv/` and `testdata/`.

## Setup (once)

Requirements: the setup from the [root README](../../README.md#2-setup) is complete (Hailo packages, camera), and hailo-apps is installed for the test videos and the test image ([README 1.3](../README.md#hailo-apps)).

The repository stays on your local computer (the client), as in [root README 2.7](../../README.md#27-persistent-system-log-deviation-from-the-default), option A. Copy this folder from the client to `~/Documents/Capabilities/Object_Detection/` on the Pi and work there. The trailing slash after `code/` copies the content of the folder, not the folder itself. Run the `rsync` command again whenever you want to copy later changes to the Pi.

```bash
# on the client, in the root folder of the repository
ssh wiprouser@wiproraspai "mkdir -p ~/Documents/Capabilities/Object_Detection"
rsync -av object-detection/code/ wiprouser@wiproraspai:~/Documents/Capabilities/Object_Detection/
```

The scripts use the system packages Picamera2, HailoRT, OpenCV and NumPy. Only FastAPI and uvicorn are installed, in a venv without sudo. The venv must include the system packages (`--system-site-packages`), because the libcamera Python bindings are not on PyPI ([Picamera2 manual](https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf), section 9.5). The browser stream offers every video in `testdata/` as a source, so link the test videos B and C of hailo-apps there:

```bash
# on the Pi
cd ~/Documents/Capabilities/Object_Detection
python3 -m venv --system-site-packages venv
./venv/bin/pip install -r requirements.txt
mkdir -p testdata
ln -s /usr/local/hailo/resources/videos/example.mp4 testdata/
ln -s /usr/local/hailo/resources/videos/tiling_visdrone_720p.mp4 testdata/
```

Undo: delete `venv/` and `testdata/`.

The stream and the benchmark offer the models in `/usr/share/hailo-models/` and in `models/`. To compare the models of the Hailo Model Zoo as in [README 3.2](../README.md#32-results), download them with hailo-apps ([README 1.3](../README.md#hailo-apps)) and link them into `models/`. The stream shows them with the source `model zoo`; restart it after adding a link.

```bash
# on the Pi
cd ~/hailo-apps && source setup_env.sh
for m in yolov11n yolov11m yolov11x; do
  hailo-download-resources --group detection --resource-type model --resource-name $m --arch hailo10h
done
deactivate
cd ~/Documents/Capabilities/Object_Detection
for m in yolov11n yolov11m yolov11x; do
  ln -s /usr/local/hailo/resources/models/hailo10h/$m.hef models/
done
```

Optional:

- Original ONNX model, only for `nanodet_check.py --compare-cpu`. Run the command on the Pi in `~/Documents/Capabilities/Object_Detection`; it saves the file as `models/nanodet.onnx`, the default path of `nanodet_check.py`:
  ```bash
  # on the Pi
  cd ~/Documents/Capabilities/Object_Detection
  wget -O models/nanodet.onnx "https://huggingface.co/opencv/object_detection_nanodet/resolve/main/object_detection_nanodet_2022nov.onnx"
  ```

## Browser stream

```bash
./venv/bin/python stream_detection.py                       # stop with Ctrl+C
./venv/bin/python stream_detection.py --model yolov8m_h10.hef --threshold 0.5 --port 8010
```

If the terminal does not react to Ctrl+C, run `pkill -INT -f stream_detection.py` from a second SSH session.

To keep it running after you close the SSH session, start it in the background and stop it with `pkill`:

```bash
mkdir -p logs
nohup ./venv/bin/python stream_detection.py > logs/stream.log 2>&1 &
pkill -INT -f stream_detection.py
```

Open `http://<pi-hostname>:8010`. The server listens only on the Tailscale IP of the Pi. Use `--port` to choose another port. Without Tailscale, for example without internet, start it with `--host` and the address of the Pi in the local network (`hostname -I`), then open `http://<LAN IP>:8010` (tested December 2026, [root README 2.5](../../README.md#without-internet)).

| Endpoint | Content |
|---|---|
| `/` | Web page: model and source selection, threshold, snapshot, comparison table per model and source |
| `/stream.mjpg` | MJPEG stream |
| `/stats` | Current values as JSON (fps, Hailo ms, CPU temperature of the Pi, detections) |
| `/snapshot` | Saves the current frame as JPEG in `snapshots/` |

Options: `--model --threshold --width --height --quality --port --host`.

- Models are found in `/usr/share/hailo-models/*_h10.hef` (installed with `hailo-h10-all`) and `./models/*.hef`. The type is derived from the HEF outputs: one NMS output means detection, 1000 values classification, 3 outputs with 112 channels NanoDet, 9 outputs pose, 4 outputs segmentation. Other HEFs are listed but cannot be selected. The page shows where each model comes from: `bundled` (installed with `hailo-h10-all`), `model zoo` (link into the hailo-apps resources), `own` (file in `models/`).
- Sources: `Camera (live)` or every `testdata/*.mp4`. While a video plays, the camera is released.
- The stream processes one frame at a time. If a model needs more than about 33 ms per frame, camera frames are skipped, while a test video plays more slowly, because every frame of the video is processed ([README 3.2](../README.md#32-results)).
- Measurements: every 2 s to `logs/measurements_<date>.csv` (time, source, model, type, fps, inference_ms, temp_c of the Pi CPU, n_detections, threshold).
- `hailort.log` goes to `logs/`.

Post-processing per model type:

| Type | Models | Post-processing |
|---|---|---|
| Detection | all YOLO HEFs with NMS included in the HEF (runs on a CPU, not in the neural network core; DFC User Guide 5.1.0, p. 78) | none needed |
| Classification | `resnet_v1_50_h10` | top-3 of 1000 ImageNet classes |
| Pose | `yolov8s_pose_h10`, `yolov8m_pose_h10` | `postproc_yolov8_pose` from picamera2-examples `pose_utils.py`, imported unchanged |
| Instance segmentation | `yolov5n_seg_h10` | own implementation following hailo-apps `instance_segmentation` (MIT), NMS with OpenCV |
| External | NanoDet (`models/*.hef`) | own decoding and NMS, see [chapter 2](../build_hef/README.md) |

The segmentation code of hailo-apps needs `scipy` and a compiled `cython_nms` module, which the venv does not have. A shorter version based on OpenCV was simpler than installing both.

## Benchmark on a test video

Stop the stream first: the camera and the Hailo can only be used by one process.

```bash
./venv/bin/python benchmark_video.py --video /usr/local/hailo/resources/videos/example.mp4              # test video B
./venv/bin/python benchmark_video.py --video /usr/local/hailo/resources/videos/tiling_visdrone_720p.mp4 # test video C
```

Options: `--models <file names>` (default: all detection, classification and NanoDet models), `--threshold 0.5`, `--samples 3`.

- Per model: one warm-up inference (not measured), then for every frame resize to the model input and BGR→RGB (NanoDet: letterbox 416, BGR), Hailo inference and evaluation.
- Output: `results/benchmark_<video>_<time>_summary.csv`, `..._frames.csv`, and `results/frames/*.jpg` (sample frames with boxes). To keep a run, append its summary rows to [`../results/benchmark_summary.csv`](../results/benchmark_summary.csv) (same columns) and commit the file.
- Columns that need a note: `throughput_fps` counts only resizing and the Hailo call per frame. It leaves out the NanoDet post-processing on the CPU and the video decoding, so it is higher than the fps in the stream. `temp_start_c` and `temp_end_c` are the CPU temperature of the Raspberry Pi, not of the Hailo-10H.
- Own test video: any video works; pass it with `--video`. We recorded test video A with Picamera2 at 1280×720 and 30 fps with the H.264 encoder (on the Pi 5, Picamera2 encodes H.264 in software with FFmpeg, [Picamera2 manual](https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf), section 7.1.1). It is not in the repository because it shows a person.

## NanoDet check

```bash
./venv/bin/python nanodet_check.py /usr/local/hailo/resources/images/bus.jpg
./venv/bin/python nanodet_check.py /usr/local/hailo/resources/images/bus.jpg --compare-cpu --runs 100   # CPU (ONNX) vs. Hailo (HEF)
```

`bus.jpg` is an example image installed with hailo-apps in `/usr/local/hailo/resources/images/`; any other image works too. Images with boxes are saved to `results/nanodet/`. With `--compare-cpu`, the lines `PHASE_CPU_START/END` and `PHASE_HAILO_START/END` give Unix times to read CPU load and temperature for each phase in Netdata.

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, Python 3.13.5, Picamera2 0.3.37, OpenCV 4.10.0, NumPy 2.2.4, FastAPI 0.143.0 and 0.165.0, uvicorn 0.54.0, 13.10.–22.11.2026. `benchmark_video.py` and `nanodet_check.py` retested with kernel 6.18.65+rpt-rpi-2712, 06.12.2026.
