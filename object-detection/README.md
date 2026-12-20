# Object detection (computer vision)

## Table of Contents

- [0. Description and overview](#0-description-and-overview)
- [1. Officially supported models (AI HAT+ 2)](#1-officially-supported-models-ai-hat-2)
  - [1.1 Research](#11-research)
  - [1.2 Supported models](#12-supported-models)
  - [1.3 Setup example with one model](#13-setup-example-with-one-model)
- [2. Integration of unsupported models](#2-integration-of-unsupported-models)
- [3. Measurements](#3-measurements)
  - [3.1 Method and test setup](#31-method-and-test-setup)
  - [3.2 Results](#32-results)
- [4. Troubleshooting for chapters 1 and 2](#4-troubleshooting-for-chapters-1-and-2)
- [5. Implementation effort, limits and conclusion](#5-implementation-effort-limits-and-conclusion)
- [6. References](#6-references)

---

## 0. Description and overview

Live object detection on Camera Module 3 video, with the neural network running on the Hailo-10H of the AI HAT+ 2. The same camera pipeline also runs image classification, pose estimation and instance segmentation, and an external model (NanoDet) that we compiled ourselves.

**Use case:** the camera image is analyzed continuously. Each frame gets bounding boxes with class name and confidence for the 80 everyday object classes of the [COCO dataset](https://cocodataset.org/), for example person, cup, cell phone or potted plant. You watch the result in the browser over Tailscale, with no monitor attached to the Pi. The only extra hardware is the Camera Module 3.

Prerequisites: the general setup from the [root README](../README.md#2-setup) is complete, and `rpicam-hello --list-cameras` lists the camera.

| Folder / file | Content |
|---|---|
| [`code/`](code/README.md) | Our scripts for the browser stream, the benchmark on a test video and the NanoDet check, including the CPU vs. Hailo comparison |
| [`build_hef/`](build_hef/README.md) | Chapter 2: compiling NanoDet to a `.hef` with the Hailo Dataflow Compiler |
| [`results/benchmark_summary.csv`](results/benchmark_summary.csv) | Benchmark summaries of all test runs (one row per video, date, model and threshold) |
| [`images/`](images/) | Screenshots used in this README |

---

## 1. Officially supported models (AI HAT+ 2)

### 1.1 Research

Raspberry Pi and Hailo offer three official ways to run vision models on the AI HAT+ 2. We started from the Raspberry Pi documentation [AI software](https://www.raspberrypi.com/documentation/computers/ai.html), went through the three paths in this order and added our own tools where something was missing. The column "How we found it" shows where each path is referenced (checked 20.11.2026).

| Path | Offered by | What it is | How we found it | Result on the Hailo-10H |
|---|---|---|---|---|
| Documentation demos (rpicam-apps) | Raspberry Pi | Hailo post-processing stages for `rpicam-apps`, configured by JSON files in `/usr/share/rpi-camera-assets/` | Described in [AI software](https://www.raspberrypi.com/documentation/computers/ai.html), section "Step 2. Run real-time visual AI demos" | Detection works. Only 3 of 6 documented demos have a Hailo-10H model ([T-OD-01](#t-od-01-only-3-of-6-documented-demos-have-a-hailo-10h-model)) |
| Python examples (picamera2-examples) | Raspberry Pi | `tests/hailo.py`, `examples/hailo/detect.py` and `pose.py`, using the `picamera2.devices.Hailo` class of the preinstalled camera library Picamera2 | Picamera2 is Raspberry Pi's Python camera library, preinstalled on Raspberry Pi OS. Its [manual](https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf) describes the `Hailo` class (section 9.8) and names the repository [picamera2-examples](https://github.com/raspberrypi/picamera2-examples) for further examples (section 2.7). We reached it through the README of [picamera2](https://github.com/raspberrypi/picamera2), which we used for our browser stream ([own extension](#own-extension-browser-stream-and-benchmark)) | All three work, including pose |
| Hailo apps (hailo-apps) | Hailo | Ready-made pipelines (`hailo-detect`, `hailo-pose`, …) plus a model downloader for the Hailo Model Zoo | [AI software](https://www.raspberrypi.com/documentation/computers/ai.html) links [hailo-apps](https://github.com/hailo-ai/hailo-apps) in section "Further Resources" as Hailo's demos for the Raspberry Pi 5 | All work. The installer reports a driver error that can be ignored ([T-OD-04](#t-od-04-hailo-apps-reports-an-unknown-driver-version)) |

The models come from two sources, the apt package `hailo-models` from Raspberry Pi (installed together with `hailo-h10-all`, see [1.2](#12-supported-models)), and the [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo) (v5.1.0, downloaded by hailo-apps).

### 1.2 Supported models

We used pre-compiled models from two sources:

- **Raspberry Pi:** the package `hailo-models` installs six Hailo-10H models in `/usr/share/hailo-models/`. It comes with `hailo-h10-all` from the [root README](../README.md#23-hailo-software-installation), so you do not install it separately. The Picamera2 manual (section 9.8) names this folder.
- **Hailo Model Zoo v5.1.0:** hailo-apps downloads these models to `/usr/local/hailo/resources/models/hailo10h/`. Hailo lists all pre-compiled models per task, with accuracy and speed, in the [Hailo-10H model list](https://github.com/hailo-ai/hailo_model_zoo/tree/v5.1.0/docs/public_models/HAILO10H).

Besides object detection, we also ran pose estimation, instance segmentation and classification. The Raspberry Pi package ships these models together with the detection models, so we explored them as well.

Models we ran:

| Model | Task | Source | How we ran it | Result |
|---|---|---|---|---|
| `yolov8m_h10` | Object detection | Raspberry Pi | rpicam demo, `detect.py`, stream, benchmark | Runs |
| `yolov11m_h10` | Object detection | Raspberry Pi | stream, benchmark | Runs |
| `yolov5m_wo_spp` | Object detection | Model Zoo | `hailo-detect` | Runs |
| `yolov11n`, `yolov11m` | Object detection | Model Zoo | stream, benchmark | Runs |
| `yolov11x` | Object detection | Model Zoo | stream, benchmark, `hailo-detect` | Runs. About 15 fps in our browser stream, about 29 fps in hailo-apps ([3.2](#32-results)) |
| `yolov8s_pose_h10` | Pose estimation | Raspberry Pi | `pose.py`, stream | Runs |
| `yolov8m_pose_h10` | Pose estimation | Raspberry Pi | rpicam demo, `hailo-pose`, stream | Runs, except in the rpicam demo, which shows the video without skeleton ([T-OD-03](#t-od-03-pose-demo-draws-no-skeletons)) |
| `yolov8m_pose` | Pose estimation | Model Zoo | `hailo-pose` | Runs |
| `yolov5n_seg_h10` | Instance segmentation | Raspberry Pi | rpicam demo, stream | Runs. The rpicam demo opens its own window and needs the Pi desktop ([1.3](#rpicam-apps-documentation-demos)) |
| `resnet_v1_50_h10` | Classification | Raspberry Pi | rpicam demo, stream, benchmark | Runs |

Most models first ran on an official path (column "How we ran it"). `yolov11m_h10` and YOLOv11 n, m and x ran only in our stream and benchmark. We downloaded the YOLOv11 models with hailo-apps to compare model sizes. For measurements, all models ran in our stream and benchmark ([own extension](#own-extension-browser-stream-and-benchmark)). We assume that other models of the same task run the same way (option `--hef-path` in hailo-apps). We did not test them.

`yolov11m_h10` and `yolov11m`, and `yolov8m_pose_h10` and `yolov8m_pose`, are the same networks from both sources, stored as different files.

What the models return:

| Task | Output | What the percentage means |
|---|---|---|
| Object detection | One box per object, with one of the 80 COCO classes and a percentage | How confident the model is that the box contains an object of this class. Our stream shows only boxes above the threshold (default 50 %). It is not a measured accuracy. |
| Instance segmentation | As object detection, plus a mask with the pixels of each object | As for object detection |
| Pose estimation | One box per person and 17 keypoints (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles), joined into a skeleton | Confidence for the person as above. Each keypoint has its own value, and our stream draws keypoints above 50 %. |
| Classification | The three most likely of the 1000 [ImageNet](https://www.image-net.org/) classes for the whole image, without boxes | The last layer of the model (`softmax1` in `hailortcli parse-hef`) splits 100 % across the 1000 classes. ImageNet has no class for persons, so an image of a person in a room gets low values. |

### 1.3 Setup example with one model

The example model is `yolov8m_h10`, the object detection model of the Raspberry Pi package. It runs on all three official paths (tested 22.11.2026). The paths differ in how you choose the model:

| Path | How the model is chosen |
|---|---|
| rpicam-apps | Fixed in the JSON file of each demo, one demo per model |
| picamera2-examples | `detect.py` uses `yolov8m_h10` by default, another model with `--model` |
| hailo-apps | Any HEF with `--hef-path` |

Follow the official instructions linked in each part. We only describe what differs on our Pi.

Some commands open a window. Over SSH there is no screen, so put `DISPLAY=:0` in front of the command. The window then opens on the Pi desktop, which you see on a monitor connected to the Pi or over VNC (setup in the [root README, 2.5](../README.md#vnc-with-tigervnc-optional)).

#### rpicam-apps (documentation demos)

Official tutorial: [AI software](https://www.raspberrypi.com/documentation/computers/ai.html), section "Step 2. Run real-time visual AI demos". `rpicam-apps` is preinstalled on Raspberry Pi OS with desktop. The install command of the documentation (`sudo apt update && sudo apt install rpicam-apps`) updates it to the latest version; run it if your setup is older. The documentation describes `-n` (no preview window) and `-v 2` (print the results as text). `-t 10000` runs a demo for 10 seconds. Use `-t 0` to run it until `Ctrl+C`.

Object detection over SSH, as text:

```bash
rpicam-hello -t 10000 -n -v 2 \
  --post-process-file /usr/share/rpi-camera-assets/hailo_yolov8_inference.json
```

Each detected object is printed as a line like `Object: person[1] (0.97) @ 729,363 1569x929`. It shows the class, the confidence, the top-left corner and the size of the box in pixels.

The same demo with a window on the Pi desktop, showing the boxes in the camera image:

```bash
DISPLAY=:0 rpicam-hello -t 10000 \
  --post-process-file /usr/share/rpi-camera-assets/hailo_yolov8_inference.json
```

The segmentation demo also opens a window:

```bash
DISPLAY=:0 rpicam-hello -t 10000 \
  --post-process-file /usr/share/rpi-camera-assets/hailo_yolov5_segmentation.json --framerate 20
```

Deviations from the documentation:

- Only three of the six documented demos have a Hailo-10H model, namely YOLOv8 detection, YOLOv8 pose and YOLOv5 segmentation. The other three start but detect nothing ([T-OD-01](#t-od-01-only-3-of-6-documented-demos-have-a-hailo-10h-model)).
- The documented `hailo_yolov5_inference.json` does not exist ([T-OD-02](#t-od-02-hailo_yolov5_inferencejson-does-not-exist)).
- The documented pose demo runs but draws no skeletons, neither in the preview nor in the window "Pose". Use `pose.py` or `hailo-pose` instead ([T-OD-03](#t-od-03-pose-demo-draws-no-skeletons)):
  ```bash
  DISPLAY=:0 rpicam-hello -t 10000 \
    --post-process-file /usr/share/rpi-camera-assets/hailo_yolov8_pose.json
  ```

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, rpicam-apps 1.13.0-1, `rpicam-apps-hailo-postprocess` 1.13.0-1, 12.10.–22.11.2026. Retested on a new installation with kernel 6.18.65+rpt-rpi-2712, HailoRT 5.1.1, rpicam-apps 1.15.0-1, 11.12.2026: same results.

#### picamera2-examples (Python examples)

Official source: [picamera2-examples](https://github.com/raspberrypi/picamera2-examples), folder `examples/hailo`.

```bash
cd ~                              # or any other folder
git clone --depth 1 https://github.com/raspberrypi/picamera2-examples.git
cd picamera2-examples/examples/hailo
DISPLAY=:0 python3 detect.py      # boxes in a window on the Pi desktop
DISPLAY=:0 python3 pose.py        # skeletons, uses yolov8s_pose_h10
```

If you cloned the repository somewhere else, change to its folder `examples/hailo` (ours is in `~/Documents/Capabilities/picamera2-examples`).

Notes:

- Use the system Python, not a venv.
- `Ctrl+C` does not stop `detect.py` or `pose.py` while their window is open. Close the window or run `pkill -f detect.py` or `pkill -f pose.py` in a second terminal.
- `detect.py` and `pose.py` show a narrower field of view than `rpicam-hello`. This is the default of the examples, not a camera setting: they request a 4:3 image (1280×960 and 1024×768), while the sensor of the Camera Module 3 is 16:9 (4608×2592), so the sides are cut off. For `pose.py`, the output shows the selected mode (`Selected sensor format: 1536x864`), which uses only part of the sensor.

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, Picamera2 0.3.37, picamera2-examples commit `d25baef`, 15.10.2026. Retested on a fresh installation with kernel 6.18.65+rpt-rpi-2712 and Picamera2 0.3.39, 11.12.2026.

#### hailo-apps

Official tutorial: [hailo-apps installation guide](https://github.com/hailo-ai/hailo-apps/blob/main/doc/user_guide/installation.md).

The installation guide also lists packages to install "on Ubuntu" (`curl`, `wget`, `python3-venv`, `gir1.2-gtk-3.0`). Raspberry Pi OS with desktop already contains them (checked with `dpkg-query`, 11.12.2026), so you can skip that step.

`git clone --depth 1` fetches the latest state of hailo-apps, which may be newer than the one we tested. Before installing, check that the cloned version accepts your HailoRT and TAPPAS versions. The installer reads them from `hailo_apps/config/config.yaml`; the online documentation may name different versions.

```bash
cd ~                              # or any other folder
git clone --depth 1 https://github.com/hailo-ai/hailo-apps.git
cd hailo-apps
grep -A4 "^valid_combinations" hailo_apps/config/config.yaml
```

The line `hailo10h:` must contain the pair `5.1.1:5.1.0` (HailoRT 5.1.1 with TAPPAS 5.1.0). Release 26.10.0 and the state of 25.11.2026 (commit `1df9b45`) both contain it. If the pair is missing, do not install. The state we tested is release 26.10.0 (commit `c61f843`).

Then install once:

```bash
./install.sh                      # needs sudo, about 7 minutes
```

The installer adds a venv of about 750 MB in the repository folder and about 1.1 GB of models and videos in `/usr/local/hailo/resources/`.

In every new terminal, first activate the environment of hailo-apps (venv and settings), then start an app:

```bash
cd ~/hailo-apps && source setup_env.sh
DISPLAY=:0 hailo-detect --input rpi --hef-path /usr/share/hailo-models/yolov8m_h10.hef \
  --show-fps --run-duration 30
```

Without `--hef-path`, `hailo-detect` uses its own default model `yolov5m_wo_spp`. If the selected model is not on the Pi yet, `hailo-detect` downloads it on start (our log of 11.12.2026: `Model 'yolov11m' is not downloaded` … `Model downloaded successfully`). To download a model beforehand, for example `yolov8n` (example from `hailo-download-resources --help`):

```bash
hailo-download-resources --group detection --resource-type model --resource-name yolov8n --arch hailo10h
```

Video files: hailo-apps restarts a video file when it ends. In our run with `yolov11x` on test video B (12.12.2026), the first pass ran at about 29 fps without drops. After the restart, the counter in the window showed most frames as dropped (for example `rendered: 30, dropped: 242`), and the picture stalled. In an earlier run (11.12.2026), the drops started within the first 6 s. The FPS lines in the terminal stayed at about 30 fps with `drop=0`, so only the counter in the window shows the drops. With `--disable-sync`, both passes ran at about 29 fps without drops. We did not investigate the cause. If the window stalls with a video file, add `--disable-sync`.

Note: the installer reports the Hailo driver version as unknown. The driver works anyway, so you can ignore the message ([T-OD-04](#t-od-04-hailo-apps-reports-an-unknown-driver-version)).

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, TAPPAS Core 5.1.0, hailo-apps 26.10.0 (commit `c61f843`), Hailo Model Zoo v5.1.0, 22.10. and 22.11.2026. Retested on a fresh installation with kernel 6.18.65+rpt-rpi-2712 and hailo-apps state of 25.11.2026 (commit `1df9b45`), 11.12.2026.

#### Own extension: browser stream and benchmark

The documentation demos and the picamera2-examples show the result only in a window on the Pi desktop and measure nothing. Our browser stream adds what we needed for the evaluation: switching model, source (camera or test video) and threshold while it runs, a comparison table per model, measurements written to a CSV file, and snapshots. It runs in any browser, without a desktop or VNC client, also from outside the local network. We wrote it from the same official building blocks, Picamera2, the `picamera2.devices.Hailo` class and the MJPEG web server from picamera2-examples (section 9.1.1 of the [Picamera2 manual](https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf)). The idea of serving the stream with FastAPI comes from Sam Meech-Ward's video [Every Developer Needs a Raspberry Pi](https://www.youtube.com/watch?v=Vp4glSVPT8o).

![Browser stream with model selection](images/stream_webpage.jpg)

*Browser stream with `yolov8m_h10` on test video B (`example.mp4` from hailo-apps), with model and source selection, threshold and a comparison per model.*

What the stream does:

1. Picamera2 delivers two streams, `main` (1280×720) for display and `lores` (640×640) for the model, as section 9.8 of the Picamera2 manual suggests. The camera's ISP does the scaling, not the CPU. Autofocus has to be enabled explicitly.
2. `lores` goes through `picamera2.devices.Hailo` to the selected HEF.
3. Boxes, skeletons or masks are drawn on `main` with OpenCV and sent as an MJPEG stream by FastAPI. The server listens only on the Tailscale IP of the Pi.
4. In the browser you choose model, source (live camera or a test video) and threshold, save snapshots and see fps, Hailo time and the CPU temperature of the Raspberry Pi. Measurements are written to a CSV file every 2 seconds.

Setup, start and all options are in [`code/README.md`](code/README.md).

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, Python 3.13.5, Picamera2 0.3.37, OpenCV 4.10.0, NumPy 2.2.4, FastAPI 0.143.0 and 0.165.0, uvicorn 0.54.0, 13.10.–22.11.2026.

---

## 2. Integration of unsupported models

Chapter 2 lives in its own folder [`build_hef/`](build_hef/README.md). The DFC environment is described in [`setup/dfc/`](../setup/dfc/README.md).

Our model is [NanoDet-Plus-m-1.5x](https://huggingface.co/opencv/object_detection_nanodet) from the OpenCV Zoo (Apache-2.0). It detects the same 80 COCO classes as the YOLO models, but it is a different architecture, is not part of the Hailo Model Zoo v5.1.0, and Hailo provides no recipe for it.

| Section | Content |
|---|---|
| [2.1 Research](build_hef/README.md#21-research) | Candidates and the criteria for choosing one |
| [2.2 Our chosen model](build_hef/README.md#22-our-chosen-model) | NanoDet-Plus-m-1.5x (416×416) |
| [2.3 Compile to `.hef`](build_hef/README.md#23-compile-to-hef) | Steps 1 to 6 with the Dataflow Compiler 5.1.0 |
| [2.4 Integration of the compiled `.hef`](build_hef/README.md#24-integration-of-the-compiled-hef) | Test on the Pi and post-processing on the CPU |

Measurement results for NanoDet are in [3.2](#32-results).

---

## 3. Measurements

### 3.1 Method and test setup

We measure on videos instead of the live camera, because every model gets exactly the same frames and the speed is not limited by the 30 fps of the camera.

| Video | Content | Source | Frames |
|---|---|---|---|
| A | Office, one person, plant, wall clock, cup, phone | Recorded by us with Camera Module 3, not in the repository (shows a person) | 900 (1280×720, 30 fps) |
| B | Street with pedestrians and vehicles | hailo-apps, `/usr/local/hailo/resources/videos/example.mp4` | 336 (1280×720, 30 fps) |
| C | Drone view, many small objects | hailo-apps, `/usr/local/hailo/resources/videos/tiling_visdrone_720p.mp4` | 315 (1280×720, 29.8 fps) |

Videos B and C come with hailo-apps, so you can repeat our measurements, for example with `./venv/bin/python benchmark_video.py --video /usr/local/hailo/resources/videos/example.mp4` (setup and options in [`code/README.md`](code/README.md)). The benchmark gives every model one warm-up inference and then measures each frame. Threshold 0.5 unless stated otherwise. Pose and segmentation were measured in the browser stream with test video B as source, because the benchmark script does not support them. CPU load and the temperature of the Raspberry Pi's main chip (SoC, system on a chip) come from Netdata ([root README 2.6](../README.md#26-monitoring-dashboard-netdata)). There is no ground truth, so detection counts are qualitative.

What the values mean:

- **Hailo ms:** time of one `hailo.run()` call from Python. It covers sending the frame to the Hailo-10H, the inference and returning the outputs. Post-processing on the CPU, drawing and video decoding are not included. Our scripts process one frame at a time. Programs that work on several frames at once, such as hailo-apps, can reach more frames per second than 1000 divided by Hailo ms ([3.2](#32-results)).
- **Chip alone:** throughput of the Hailo-10H measured with `hailortcli run2`. The tool sends random input over PCIe and keeps several frames in flight; no Python, no camera or image decoding (HailoRT User Guide 5.1.0, p. 103). The value is frames per second, not a time per frame.
- **fps in the stream:** frames per second of the whole loop (getting the frame, Hailo, post-processing on the CPU and drawing), whose steps run one after the other. The camera delivers at most 30 frames per second.

### 3.2 Results

#### Speed

Hailo ms and results per frame from [`results/benchmark_summary.csv`](results/benchmark_summary.csv), threshold 0.5.

| Model | Source | Chip alone (fps) | Hailo ms (video B) | Results per frame B | Results per frame C |
|---|---|---|---|---|---|
| `resnet_v1_50_h10` (classification) | Raspberry Pi | 307 | 4.8 | – | – |
| `nanodet` | compiled by us | 344 | 14.8 | 4.6 | 0 |
| `yolov11n` | Model Zoo | 228 | 16.7 | 6.2 | 3.8 |
| `yolov8m_h10` | Raspberry Pi | 76 | 26.6 | 7.3 | 16.0 |
| `yolov11m_h10` | Raspberry Pi | 71 | 27.4 | 7.0 | 2.0 |
| `yolov11m` | Model Zoo | 70 | 27.6 | 6.9 | 2.0 |
| `yolov11x` | Model Zoo | 23 | 57.5 | 7.7 | 8.7 |

Classification has no count, because it always returns the three most likely classes for the whole image.

Pose and segmentation, in the browser stream with test video B:

| Model | Chip alone (fps) | Hailo ms | Post-processing on the CPU | fps in the stream |
|---|---|---|---|---|
| `yolov8s_pose_h10` | 157 | 28 | about 27 ms | 15 |
| `yolov8m_pose_h10` | 79 | 33 | about 28 ms | 13.5 |
| `yolov5n_seg_h10` | 48 | 83 | about 28 ms | 8 |

![Pose in the browser stream](images/stream_pose_video_b.jpg)

*`yolov8m_pose_h10` on test video B (`example.mp4` from hailo-apps) in the browser stream.*

Observations:

- The Hailo time depends on the model, not on the scene. On videos A, B and C it differs by less than 1 ms per model (values for A in the CSV file), and p95 lies only about 0.5 ms above the median.
- Model size decides the time per frame on the Hailo-10H. Processed one frame at a time, as in our benchmark and stream, models up to size m need less than 33 ms per call, which is the interval between two frames at 30 fps. `yolov11x` needs about 57 ms.
- Our browser stream handles one frame at a time: get the frame, run the Hailo, draw, encode and send it. Only then does it take the next frame. With the camera, frames that arrive in the meantime are skipped, because Picamera2 keeps the last frame it received and may return it on the next request ([Picamera2 manual](https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf), section 4.2.1). With a test video, the stream reads every frame in order, so the video plays more slowly instead (`get_frame()` in [`code/stream_detection.py`](code/stream_detection.py)). Measured with the camera on 29.11.2026, 300 frames per model: `yolov8m_h10` about 28 fps, `yolov11x` about 15 fps (about every second camera frame). With test video B, `yolov11x` plays at about 46 % of the original speed.
- hailo-apps runs the same models in a GStreamer pipeline built on TAPPAS (AI SW Suite User Guide 2026-10, p. 4). Its stages work in parallel, and the detection app uses batch size 2 by default (`detection_pipeline.py`). With `hailo-detect`, `yolov11x` reached about 29 fps with the camera and with test video B (29.11.2026). Large models therefore run close to real time in hailo-apps, but not in our stream.
- The same network from both sources (`yolov11m_h10` and `yolov11m`) runs at the same speed.
- From Python, a frame takes 26.6 ms with `yolov8m_h10`. `run2` reaches 76 fps for the same model, which corresponds to 13 ms per frame, but as a throughput with several frames in flight, not as a time per frame. The two values are therefore not directly comparable. **Assumption:** the difference comes from processing one frame at a time in Python (no overlap) plus returning and converting the outputs. For `yolov5n_seg_h10`, with about 3.8 million output values per frame, the gap is largest (83 ms per frame from Python, 21 ms derived from the `run2` throughput). We did not measure the share of each step.
- No throttling (`vcgencmd get_throttled` returns `0x0`), and the main chip of the Raspberry Pi stayed below about 60 °C.

#### External model NanoDet: CPU vs. Hailo

`nanodet_check.py --compare-cpu` with `bus.jpg`, 100 runs each (command in [`code/README.md`](code/README.md#nanodet-check)). The time is one inference call including Python and data transfer, without pre- and post-processing.

| | Median per call | CPU load avg / max |
|---|---|---|
| CPU (original ONNX, float32, OpenCV, 4 threads) | 68.1 ms | 32.8 / 83 % |
| Hailo-10H (HEF, int8) | 14.5 ms | 3.6 / 10 % |

On this image, quantization to 8 bit made practically no difference. The bus scored 0.74 on the CPU and 0.73 on the Hailo, persons differed by 0.01 at most. With a stretched instead of letterboxed input, the bus dropped to 0.60. NanoDet's scores are lower than YOLO's (about 0.35 to 0.75 instead of 0.85 to 0.95), so its own threshold of 0.35 suits it better than 0.5.

![NanoDet on bus.jpg](images/nanodet_bus_hailo.jpg)

*NanoDet on the Hailo-10H with `bus.jpg` (installed with hailo-apps), output of `nanodet_check.py`, threshold 0.35.*

#### Detection results (qualitative)

Video A, number of frames (out of 900) that contain the class, threshold 0.5. Source: per-frame output of `benchmark_video.py` (`_frames.csv`, not in the repository).

| Class | `yolov8m_h10` | `yolov11m_h10` | `yolov11n` | `yolov11m` | `yolov11x` | `nanodet` |
|---|---|---|---|---|---|---|
| person (visible almost all the time) | 893 | 869 | 781 | 882 | 900 | 822 |
| clock (always visible) | 3 | 693 | 313 | 678 | 2 | 698 |
| cup | 126 | 26 | 0 | 31 | 5 | 0 |
| cell phone | 38 | 44 | 0 | 41 | 44 | 0 |
| vase (probably the plant pot) | 9 | 183 | 385 | 223 | 0 | 0 |

No model wins everywhere. `yolov11m` finds the wall clock that `yolov8m_h10` misses, `yolov8m_h10` is better with the cup, `yolov11n` loses phone and cup, and the largest model `yolov11x` sees the clock only below the threshold. On the drone view (video C) the counts differ strongly. `yolov8m_h10` reports 16 results per frame, mostly cars, the YOLOv11 models of size n and m 2 to 4, NanoDet none at 0.5 and 0.6 at its own threshold of 0.35. Without ground truth we cannot say which count is right.

A lower threshold does not change this picture. At 0.25, `yolov11n` still finds the cup and the phone in only one frame each, so the small model does not recognize them. A lower threshold mainly adds uncertain detections. `yolov11n` then reports "vase" for the plant pot in 865 of 900 frames, and `yolov8m_h10` finds the clock in 481 frames instead of 3. At 0.5, a repeat run gave exactly the same counts as the table.

Cup and cell phone are among the 80 COCO classes of all models, so the difference lies in the models themselves. Two values describe a model:

- **Parameters:** the numbers a network learns during training. More parameters let a model tell finer details apart, but make it slower. `yolov11n` has 2.6 million, `yolov8m` 25.9 million ([Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/), [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/)).
- **mAP (mean average precision):** how well a model finds the objects in the COCO test images, on a scale from 0 to 100. On the Hailo-10H, Hailo lists 38.1 for `yolov11n` and 49.3 for `yolov8m` ([Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo/blob/v5.1.0/docs/public_models/HAILO10H/HAILO10H_object_detection.rst)). NanoDet-Plus-m-1.5x reaches 34.1 ([NanoDet](https://github.com/RangiLyu/nanodet)).

We assume that small objects held in the hand, like the cup and the phone, are the first ones the smaller models miss. In addition, the NMS included in the YOLO HEFs drops boxes below its score threshold (**assumption:** 0.2; we did not read the value from the HEF) before our code sees them. Lowering the threshold in our code therefore cannot bring them back. HailoRT can change the HEF threshold at runtime (`set_nms_score_threshold`, HailoRT User Guide 5.1.0, p. 322); we did not use it.

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, scripts in [`code/`](code/README.md), hailo-apps 26.10.0, 13.10.–29.11.2026. Benchmark (video B) retested with kernel 6.18.65+rpt-rpi-2712 on 06.12.2026: same values.

---

## 4. Troubleshooting for chapters 1 and 2

Entries are numbered `T-OD-xx` ([root README, chapter 5](../README.md#5-troubleshooting)). They cover problems that occur when you follow the official documentation, namely [AI software](https://www.raspberrypi.com/documentation/computers/ai.html) (accessed 12.10.2026) and hailo-apps release 26.10.0.

| ID | Issue | Chapter |
|---|---|---|
| T-OD-01 | Only 3 of 6 documented demos have a Hailo-10H model | 1.3 |
| T-OD-02 | `hailo_yolov5_inference.json` does not exist | 1.3 |
| T-OD-03 | Pose demo draws no skeletons | 1.2, 1.3 |
| T-OD-04 | hailo-apps reports an unknown driver version | 1.3 |

### T-OD-01 Only 3 of 6 documented demos have a Hailo-10H model

**Symptom:** the documentation lists six demos (YOLOv6, YOLOv8, YOLOX, YOLOv5 person/face, segmentation and pose). On the AI HAT+ 2, three of them start but detect nothing and exit with code 0:
- YOLOv6 (`hailo_yolov6_inference.json`) prints `Unable to use a suitable HEF file.` and `HailoRT not ready!`.
- YOLOX and YOLOv5 person/face (`hailo_yolox_inference.json`, `hailo_yolov5_personface.json`) print `HAILO_HEF_NOT_COMPATIBLE_WITH_DEVICE(93)` and `HailoRT not ready!`.

**Cause:** only the files for YOLOv8 detection, YOLOv8 pose and YOLOv5 segmentation contain a `hef_file_10` entry for the Hailo-10H. The YOLOv6 file names models for the Hailo-8 and Hailo-8L only, the YOLOX and person/face files only a model compiled for the Hailo-8L. None of them runs on the Hailo-10H. The demos and their models come in the same packages for all Hailo chips (`rpicam-apps-hailo-postprocess` and `hailo-models`, installed by both `hailo-all` and `hailo-h10-all`), so the missing Hailo-10H models are not an installation error. rpicam-apps loads `hef_file_10` for a Hailo-10H and otherwise falls back to `hef_file` ([`hailo_postprocessing_stage.cpp`](https://github.com/raspberrypi/rpicam-apps/blob/main/post_processing_stages/hailo/hailo_postprocessing_stage.cpp)).
**Fix:** use the three demos with a Hailo-10H model, or models from hailo-apps.
**Verification:** `grep -l hef_file_10 /usr/share/rpi-camera-assets/hailo_*.json` lists the three files, plus `hailo_classifier.json`, which the documentation does not mention.
**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, `rpicam-apps-hailo-postprocess` 1.13.0-1, 12.–13.10.2026. Configuration files and package dependencies rechecked with `rpicam-apps-hailo-postprocess` 1.15.0-1 and kernel 6.18.65+rpt-rpi-2712 on 15.12.2026.

### T-OD-02 hailo_yolov5_inference.json does not exist

**Symptom:** the documented command uses `hailo_yolov5_inference.json`, but rpicam-apps cannot open the file.
**Cause:** the package installs `hailo_yolov5_personface.json` instead (`ls /usr/share/rpi-camera-assets`).
**Fix:** use `hailo_yolov5_personface.json`. On the Hailo-10H it still finds nothing ([T-OD-01](#t-od-01-only-3-of-6-documented-demos-have-a-hailo-10h-model)).
**Tested with:** `rpicam-apps-hailo-postprocess` 1.13.0-1, 12.10.2026.

### T-OD-03 Pose demo draws no skeletons

**Symptom:** `DISPLAY=:0 rpicam-hello -t 30000 -v 2 --post-process-file /usr/share/rpi-camera-assets/hailo_yolov8_pose.json` runs without an error (exit code 0) but draws no skeletons, neither in the preview nor in the separate window "Pose". A copy of the JSON file with `yolov8s_pose_h10` behaves the same.
**Cause (assumption):** the Hailo-10H pose models output the keypoints as 16-bit values, the Hailo-8L model as 8-bit values (see Verification). The demo passes the outputs unchanged to the TAPPAS post-process `libyolov8pose_post.so` (package `hailo-tappas-core` 5.1.0). Its source reads the keypoints with `common::get_xtensor` as `uint8_t` and never uses the 16-bit variant `get_xtensor_uint16` ([`yolov8pose_postprocess.cpp`](https://github.com/hailo-ai/tappas/blob/v5.1.0/core/hailo/libs/postprocesses/pose_estimation/yolov8pose_postprocess.cpp), [`tensors.hpp`](https://github.com/hailo-ai/tappas/blob/v5.1.0/core/hailo/libs/postprocesses/common/tensors.hpp), tag v5.1.0). We assume it therefore misreads the keypoints and gets no valid skeletons. We did not inspect the decoded values at runtime. We excluded other causes: both models draw skeletons in `pose.py` and `hailo-pose`, `dpkg --verify` on `rpicam-apps`, `rpicam-apps-hailo-postprocess` and `hailo-models` shows no modified files, and screenshots taken directly on `DISPLAY=:0` rule out VNC. We found no forum reports on this.
**Fix:** use `pose.py` (picamera2-examples), `hailo-pose` (hailo-apps) or the browser stream.
**Verification:** `hailortcli parse-hef /usr/share/hailo-models/<model>.hef` lists the output formats. The keypoint outputs (shape `…x51`) are `UINT16` for `yolov8m_pose_h10` and `yolov8s_pose_h10`, and `UINT8` for `yolov8s_pose_h8l_pi`:

```text
yolov8m_pose_h10     Output yolov8m_pose/conv92 UINT16, NHWC(20x20x51)
yolov8s_pose_h10     Output yolov8s_pose/conv72 UINT16, NHWC(20x20x51)
yolov8s_pose_h8l_pi  Output yolov8s_pose/conv72 UINT8, FCR(20x20x51)
```

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, rpicam-apps 1.13.0-1, `hailo-models` 1.0.0-2, 13.10., 15.10., 22.10. and 22.11.2026. Same behavior with kernel 6.18.65+rpt-rpi-2712, rpicam-apps 1.15.0-1, 11.12.2026. Output formats and TAPPAS source checked on 15.12.2026 (`hailo-tappas-core` 5.1.0).

### T-OD-04 hailo-apps reports an unknown driver version

**Symptom:** `scripts/check_installed_packages.sh` reports `[ERROR] Driver version (unknown) … does not match HailoRT`, and `install.sh` shows `Driver: -1`.
**Cause:** the script looks for a package called `hailort-pcie-driver`. Raspberry Pi names it `h10-hailort-pcie-driver`, and the kernel module `hailo1x_pci` reports no version.
**Fix:** ignore the message. The installation completes ("Installation completed successfully").
**Verification:** `dpkg -l h10-hailort-pcie-driver` shows 5.1.1, `hailortcli fw-control identify` shows firmware 5.1.1.
**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, hailo-apps 26.10.0, 22.10.2026.

---

## 5. Implementation effort, limits and conclusion

### Effort

We rate the effort of each part on three levels. The rating is our own expert estimate as the people who did the work. Expert estimation is the most common way to estimate software effort, and formal models are not clearly more accurate ([Jørgensen, 2004](https://doi.org/10.1016/S0164-1212(02)00156-5)). A part gets the highest level for which at least one criterion applies.

| Criterion | Low | Medium | High |
|---|---|---|---|
| Instructions | Official steps work as documented (you may need to skip parts that do not support the Hailo-10H) | Official steps must be changed or extended | No instructions available, own way worked out |
| Infrastructure | Raspberry Pi with software from official instructions | Additional software not covered by official instructions | Second computer for compiling (for example an x86 host with the Dataflow Compiler) |
| Own code | None | Own scripts | Own post-processing of the model |

- picamera2-examples (**Low**): the packages are already installed with `hailo-h10-all`, the examples run unchanged.
- Documentation demos (**Low**): the packages are already installed as well. Use the three demos that have a Hailo-10H model (T-OD-01 to T-OD-03).
- hailo-apps (**Low**): installation with the official installer, about 7 minutes plus the version check beforehand. Activate the environment in every new terminal.
- Own extension (**Medium**): own scripts for the browser stream, benchmark and post-processing for pose and segmentation.
- External model (**High**): compiling on an x86 host with GPU (compile step 8 min 19 s, see chapter 2) and our own post-processing on the Pi.

### Limits

- Only 3 of the 6 documented vision demos work on the Hailo-10H. The other three run without detections and still exit with code 0 (T-OD-01).
- The official examples are built for a local desktop (the TAPPAS User Guide 5.1.0 states that its application examples require a monitor, p. 4). For remote work you need your own stream.
- The camera can be opened by one process at a time (`Device or resource busy`). Stop the stream before you run a benchmark or another camera program.
- Pose and segmentation need post-processing on the CPU (about 28 ms per frame), which limits them to 8 to 15 fps in our stream.
- Our browser stream processes one frame at a time. Large models such as `yolov11x` reach about 15 fps in it, while hailo-apps reaches about 29 fps with the same model. For large models in live use, build on hailo-apps or process several frames at once.
- An external model needs an x86 host with the Dataflow Compiler and its own post-processing on the Pi. Transformer-based detectors (DETR family) were not attempted. Without a Hailo recipe, community reports describe them failing at the parse step on the Hailo-10H ([Hailo Community, 2026](https://community.hailo.ai/t/hailo-10h-on-rpi5-undocumented-api-findings-dfc-conversion-failures-with-transformer-based-models-swinv2-vit-convnext/18979)). Hailo itself ships transformer models such as DETR and ViT with recipes, partly with LayerNorm replaced (Hailo Model Zoo User Guide v5.1.0, changelog).
- Accuracy was only assessed qualitatively, without annotated data.
- The guide was tested with the versions in the *Tested with* lines. The official documentation and tools changed during the project, and later versions may behave differently.

### Conclusion

Suitable for live object detection on a camera image without an internet connection ([root README 2.5](../README.md#without-internet)), for example to count people, for simple monitoring or for teaching demos of edge AI. The official models run on all three official paths. picamera2-examples and hailo-apps work as described, while the documentation demos are only partly usable on the AI HAT+ 2. To work without a monitor and to measure, you need your own stream, such as ours. In our stream, small models process every camera frame and medium-sized models about 28 of 30 frames per second. The largest model is slower because of its own computing time on the Hailo-10H, and it runs close to real time only in hailo-apps. Pose estimation and segmentation are slower because part of their work runs on the CPU. Compiling an own model works for classic convolutional networks, but needs a separate computer with the Dataflow Compiler and took the largest part of our effort. For a first setup, start with picamera2-examples or hailo-apps and a medium-sized model.

---

## 6. References

Accessed between 12.10. and 15.12.2026.

- Jørgensen, M. (2004). A review of studies on expert estimation of software development effort. *Journal of Systems and Software*, 70(1–2), 37–60. https://doi.org/10.1016/S0164-1212(02)00156-5
- Raspberry Pi Ltd.: AI software. https://www.raspberrypi.com/documentation/computers/ai.html
- rpicam-apps. https://github.com/raspberrypi/rpicam-apps · model selection of the Hailo stage: https://github.com/raspberrypi/rpicam-apps/blob/main/post_processing_stages/hailo/hailo_postprocessing_stage.cpp
- Raspberry Pi Ltd.: The Picamera2 Library, release 7 (27.10.2026), describes Picamera2 0.3.37. https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf
- picamera2. https://github.com/raspberrypi/picamera2
- picamera2-examples (BSD-2-Clause). https://github.com/raspberrypi/picamera2-examples
- hailo-apps. https://github.com/hailo-ai/hailo-apps · Installation guide: https://github.com/hailo-ai/hailo-apps/blob/main/doc/user_guide/installation.md
- Hailo Model Zoo v5.1.0. https://github.com/hailo-ai/hailo_model_zoo · Hailo-10H models: https://github.com/hailo-ai/hailo_model_zoo/tree/v5.1.0/docs/public_models/HAILO10H · object detection with mAP: https://github.com/hailo-ai/hailo_model_zoo/blob/v5.1.0/docs/public_models/HAILO10H/HAILO10H_object_detection.rst
- Hailo: Model Zoo User Guide, release v5.1.0 (changelog, transformer models). Hailo Developer Zone, sign-in required: https://hailo.ai/developer-zone/documentation/
- Hailo: HailoRT User Guide, release 5.1.0 (`hailortcli run2`, p. 103; `set_nms_score_threshold`, p. 322), TAPPAS User Guide, release 5.1.0 (p. 4), AI SW Suite User Guide, release 2026-10 (p. 4). Hailo Developer Zone, sign-in required
- Hailo TAPPAS, tag v5.1.0 (LGPL-2.1), pose post-process and tensor helpers. https://github.com/hailo-ai/tappas/tree/v5.1.0
- Hailo Community: Hailo-10H on RPi5, DFC conversion failures with transformer-based models. https://community.hailo.ai/t/hailo-10h-on-rpi5-undocumented-api-findings-dfc-conversion-failures-with-transformer-based-models-swinv2-vit-convnext/18979
- OpenCV Zoo, NanoDet-Plus. https://huggingface.co/opencv/object_detection_nanodet · original project with mAP values: https://github.com/RangiLyu/nanodet
- Ultralytics: YOLO11 and YOLOv8 model pages (number of parameters). https://docs.ultralytics.com/models/yolo11/ · https://docs.ultralytics.com/models/yolov8/
- COCO dataset. https://cocodataset.org/
- ImageNet. https://www.image-net.org/
- Sam Meech-Ward: Every Developer Needs a Raspberry Pi (YouTube). https://www.youtube.com/watch?v=Vp4glSVPT8o
