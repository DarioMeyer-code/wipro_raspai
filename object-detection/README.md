# Object detection (computer vision)

## 0. Description and overview

Live object detection on Camera Module 3 video, with the neural network running on the Hailo-10H of the AI HAT+ 2. The same camera pipeline also runs image classification, pose estimation and instance segmentation, and an external model (NanoDet) that we compiled ourselves.

**Use case:** the camera image is analysed continuously. Each frame gets bounding boxes with class name and confidence for the 80 everyday object classes of the COCO dataset, for example person, cup, cell phone or potted plant. You watch the result in the browser over Tailscale, with no monitor attached to the Pi. Extra hardware: Camera Module 3.

**Status (19.11.2026):** official models run on all three official paths (rpicam-apps, picamera2-examples, hailo-apps) and in our browser stream. The external model NanoDet runs on the Hailo-10H. Open: benchmark on test videos B and C, conclusion.

Prerequisites: the general setup from the [root README](../README.md#2-setup) is complete, and `rpicam-hello --list-cameras` lists the camera.

| Folder / file | Content |
|---|---|
| [`code/`](code/README.md) | Our scripts: browser stream, test video recording, benchmark, NanoDet test and CPU vs. Hailo comparison |
| [`build_hef_fromExternalModel/`](build_hef_fromExternalModel/README.md) | Chapter 2: compiling NanoDet to a `.hef` with the Hailo Dataflow Compiler |
| [`results/benchmark_summary.csv`](results/benchmark_summary.csv) | Benchmark summaries of all test runs (one row per video, date, model and threshold) |
| `images/` | Screenshots used in this README, not yet added (**TODO**: `stream_webpage.jpg`, `nanodet_bus_hailo.jpg`, `stream_pose_video_b.jpg`; JPG, about 1000 px wide, under 300 KB each. Check the licence of the example videos and test images and whether people shown have agreed) |

---

## 1. Officially supported models (AI HAT+ 2)

### 1.1 Research

Raspberry Pi and Hailo offer three official ways to run vision models on the AI HAT+ 2. We went through them in this order, then added our own tools where something was missing.

| Path | Offered by | What it is | Where you find it | Result on the Hailo-10H |
|---|---|---|---|---|
| Documentation demos (rpicam-apps) | Raspberry Pi | Hailo post-processing stages for `rpicam-apps`, configured by JSON files in `/usr/share/rpi-camera-assets/` | [AI software](https://www.raspberrypi.com/documentation/computers/ai.html) | Detection works. Only 3 of 6 documented demos have a Hailo-10H model (T-OD-01) |
| Python examples (picamera2-examples) | Raspberry Pi | `tests/hailo.py`, `detect.py`, `pose.py` using the `picamera2.devices.Hailo` class | [picamera2-examples](https://github.com/raspberrypi/picamera2-examples), linked from the [picamera2](https://github.com/raspberrypi/picamera2) repository; not mentioned in the AI documentation | All three work, including pose |
| Hailo apps (hailo-apps) | Hailo | Ready-made pipelines (`hailo-detect`, `hailo-pose`, …) plus a model downloader for the Hailo Model Zoo | [hailo-apps](https://github.com/hailo-ai/hailo-apps), linked from the AI documentation under *Further Resources* | All work. The installer reports a driver error that can be ignored (T-OD-10) |

The models come from two sources: the apt package `hailo-models` from Raspberry Pi (installed together with `hailo-h10-all`, see [1.2](#12-supported-models)), and the [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo) (v5.1.0, downloaded by hailo-apps).

### 1.2 Supported models

Package `hailo-models` 1.0.0-2 installs the Hailo-10H models in `/usr/share/hailo-models/`. hailo-apps downloads further models from the Hailo Model Zoo v5.1.0 to `/usr/local/hailo/resources/models/hailo10h/`.

You do not need to install `hailo-models` separately. `sudo apt install hailo-h10-all` from the [root README](../README.md#23-hailo-software-installation) brings in `rpicam-apps-hailo-postprocess`, which depends on `hailo-models` (`apt-cache depends hailo-h10-all`, `apt-cache rdepends --installed hailo-models`). The Raspberry Pi documentation does not mention the package.

Models we ran:

| Model | Task | Source | How we ran it | Result |
|---|---|---|---|---|
| `yolov8m_h10` | Detection, COCO 80 | Raspberry Pi (`hailo-models`) | rpicam demo, `detect.py`, stream | Default model, runs out of the box |
| `yolov11m_h10` | Detection, COCO 80 | Raspberry Pi (`hailo-models`) | stream | Runs; no official demo uses it |
| `yolov5m_wo_spp` | Detection, COCO 80 | Hailo Model Zoo v5.1.0 | `hailo-detect` | Default model of `hailo-detect` |
| `yolov11n`, `yolov11m`, `yolov11x` | Detection, COCO 80 | Hailo Model Zoo v5.1.0 | `hailo-detect`, stream | Run; `yolov11x` is too slow for 30 fps live video |
| `resnet_v1_50_h10` | Classification, ImageNet 1000 | Raspberry Pi (`hailo-models`) | stream | Runs; classifies the whole image |
| `yolov8s_pose_h10` | Pose | Raspberry Pi (`hailo-models`) | `pose.py`, stream | Runs |
| `yolov8m_pose_h10` | Pose | Raspberry Pi (`hailo-models`) | rpicam demo, `hailo-pose`, stream | Runs, except in the rpicam demo (T-OD-09) |
| `yolov8m_pose` | Pose | Hailo Model Zoo v5.1.0 | `hailo-pose` | Runs |
| `yolov5n_seg_h10` | Instance segmentation | Raspberry Pi (`hailo-models`) | rpicam demo, stream | Runs; the rpicam demo needs a desktop (T-OD-05) |

hailo-apps offers many more pre-compiled models for the Hailo-10H. We only tested the ones above, because further models of the same type run the same way (`--hef-path`). The full list, as returned by `hailo-download-resources --list-models --arch hailo10h` (hailo-apps 26.10.0, 22.10.2026):

| Task | Models |
|---|---|
| Object detection (COCO 80) | YOLOv5 s/m/m_wo_spp, v6n, v7/v7x, v8 n/s/m/l/x, v9c, v10 n/s/b/x, v11 n/s/m/l/x, YOLO26 n/s/m, ssd_mobilenet_v1 |
| Oriented boxes | yolo11s_obb |
| Pose | yolov8 m/s_pose, YOLO26 n/s/m_pose |
| Instance segmentation | YOLOv5 n/s/m/l_seg, YOLOv8 n/s/m_seg |
| Semantic segmentation | fcn8_resnet_v1_18, deeplab_v3_mobilenet_v2, segformer_b0, stdc1 |
| Classification | fastvit_sa12, hardnet39ds/68, resnet_v1 18/34/50 |
| Depth | scdepthv3, stereonet |
| Faces | scrfd_10g, arcface_mobilefacenet |
| OCR | PaddleOCR (ocr_det, ocr) |
| Lane detection | ufld_v2_tu |
| Upscaling | real_esrgan_x2 |
| Image and text | CLIP ViT-B/32 |
| Speech to text | Whisper base and tiny |
| LLM / VLM | Qwen2.5-1.5B-Instruct, Qwen2.5-Coder-1.5B, Qwen2-VL-2B-Instruct |
| Text embeddings | all_minilm_l6_v2 |

YOLO26 detection models are not listed by `hailo-detect --list-models`, only by the standalone apps `object_detection` and `multisource`. We did not check why.

### 1.3 Setup example with one model

The example model is `yolov8m_h10`, the default detection model of the Raspberry Pi demos. Follow the official instructions linked below; this section only lists what differs on the AI HAT+ 2. Each problem is described in detail in [chapter 4](#4-troubleshooting-for-chapters-1-and-2).

`yolov8m_h10.hef` at a glance:

| Property | Value |
|---|---|
| Architecture | YOLOv8m (Ultralytics), 25.9 M parameters, 78.93 GOPs |
| Training data | COCO, 80 classes |
| Compiled for | HAILO15H, HAILO10H |
| Input | 640×640×3 UINT8 |
| Post-processing in the HEF | NMS on the chip (score 0.2, IoU 0.7, max. 100 boxes per class); output per class `[y0, x0, y1, x1, score]` |
| Hailo reference | mAP 49.9 (float) / 49.2 (quantised), 76.2 FPS batch 1 on Hailo-10H, measured by Hailo with DFC 5.4.0 |

Sources: `hailortcli parse-hef`, [Hailo Model Zoo, HAILO10H object detection](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO10H/HAILO10H_object_detection.rst). Our HEF comes from the Raspberry Pi package, not from Hailo's measurement setup, so the reference values are for orientation only.

#### Raspberry Pi documentation demos (rpicam-apps)

The camera tools of `rpicam-apps` run the model as a post-processing stage, configured by a JSON file. Official tutorial: [AI software → Run vision AI models](https://www.raspberrypi.com/documentation/computers/ai.html).

To work over SSH without a preview window, add `-n` (no preview) and `-v 2` (print detections):

```bash
rpicam-hello -t 10000 -n -v 2 \
  --post-process-file /usr/share/rpi-camera-assets/hailo_yolov8_inference.json
```

Every detected object is printed as a line like `Object: person[0] (0.93) @ ...`. The demo runs at about 30 fps, which is the camera frame rate.

Deviations:

- Only the YOLOv8 detection, YOLOv8 pose and YOLOv5 segmentation demos have a Hailo-10H model. The other three start, show no detections and exit with code 0 ([T-OD-01](#t-od-01-only-3-of-6-documented-demos-have-a-hailo-10h-model), [T-OD-02](#t-od-02-yolov6-demo-runs-without-detections), [T-OD-03](#t-od-03-yolox-and-yolov5-personface-demos-run-without-detections)).
- The documented `hailo_yolov5_inference.json` does not exist; use `hailo_yolov5_personface.json` ([T-OD-04](#t-od-04-hailo_yolov5_inferencejson-does-not-exist)).
- The segmentation demo needs `DISPLAY=:0` over SSH ([T-OD-05](#t-od-05-segmentation-demo-aborts-over-ssh)). Segmentation and pose print nothing with `-v 2` ([T-OD-06](#t-od-06-pose-and-segmentation-print-nothing-with--v-2)).
- The pose demo draws no skeletons. Use `pose.py` (picamera2-examples) or `hailo-pose` (hailo-apps) instead ([T-OD-09](#t-od-09-pose-demo-draws-no-skeletons)).
- Do not use `rpicam-still` or `rpicam-vid` with a Hailo stage ([T-OD-07](#t-od-07-rpicam-still-photo-has-no-boxes), [T-OD-08](#t-od-08-pi-freezes-with-rpicam-vid-and-a-hailo-stage)).

How rpicam-apps picks the model: it asks the chip for its type, loads `hef_file_10` from the JSON file for a `HAILO10H`, falls back to `hef_file`, and gives up otherwise ([source](https://github.com/raspberrypi/rpicam-apps/blob/main/post_processing_stages/hailo/hailo_postprocessing_stage.cpp)).

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, rpicam-apps 1.13.0-1, `rpicam-apps-hailo-postprocess` 1.13.0-1, 12.–13.10.2026.

#### Raspberry Pi Python examples (picamera2-examples)

Short Python scripts that read the camera with Picamera2 and run the model through the `picamera2.devices.Hailo` class. Official source: [picamera2-examples](https://github.com/raspberrypi/picamera2-examples), folder `examples/hailo`.

```bash
cd ~/Documents/Capabilities
git clone --depth 1 https://github.com/raspberrypi/picamera2-examples.git
cd picamera2-examples
python3 tests/hailo.py                 # detection and pose, 30 frames each
cd examples/hailo
DISPLAY=:0 python3 detect.py           # boxes in a window on the Pi desktop
DISPLAY=:0 python3 pose.py             # skeletons, uses yolov8s_pose_h10
```

Notes:

- Use the system Python, not a venv.
- `Ctrl+C` does not stop `detect.py` or `pose.py`, because the Qt window holds the event loop. Close the window or run `pkill -f detect.py` in a second terminal.
- `tests/hailo.py` only checks that the chip returns results, not whether they are correct. The full Picamera2 test suite (`run_tests.py`, 126 tests) is not needed: only one test concerns the Hailo.
- The examples use about 5 to 6 % CPU, so the work is done on the Hailo.

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, Picamera2 0.3.37, picamera2-examples commit `d25baef`, 15.10.2026.

#### Hailo apps (hailo-apps)

Ready-made applications from Hailo (GStreamer pipelines with TAPPAS) for detection, pose, segmentation and more, plus a downloader for models from the Hailo Model Zoo. Official tutorial: [hailo-apps installation guide](https://github.com/hailo-ai/hailo-apps/blob/main/doc/user_guide/installation.md).

Before installing, check that your HailoRT and TAPPAS versions are listed in `hailo_apps/config/config.yaml` of the cloned repository. Release 26.10.0 accepts HailoRT 5.1.1 and TAPPAS 5.1.0 and then downloads models from Hailo Model Zoo v5.1.0. The online documentation names different version ranges; the file in the repository is the one the installer uses.

```bash
cd ~/Documents/Capabilities
git clone --depth 1 https://github.com/hailo-ai/hailo-apps.git
cd hailo-apps
bash scripts/check_installed_packages.sh   # read-only check, see T-OD-10 and T-OD-11
./install.sh                               # needs sudo, about 7 minutes
```

The installer adds three apt packages, a venv of about 750 MB in the repository folder, and about 1.1 GB of models, videos and libraries in `/usr/local/hailo/resources/`. Kernel, HailoRT, driver, firmware and the system Python stayed unchanged on our Pi, and hailo-ollama kept working. The default download group loads the default model of every app (about 25, including faces, OCR, depth and the Whisper models for speech-to-text). You can only narrow this down by editing `config.yaml`. `stereonet.hef` first returned HTTP 403 during the download but was present afterwards.

```bash
cd ~/Documents/Capabilities/hailo-apps && source setup_env.sh
DISPLAY=:0 hailo-detect --show-fps --run-duration 30               # example video
DISPLAY=:0 hailo-detect --input rpi --show-fps --run-duration 30   # Camera Module 3
DISPLAY=:0 hailo-pose --input rpi --show-fps --run-duration 30
```

`hailo-detect` uses `yolov5m_wo_spp` by default and also shows a tracking ID per object. All three commands ran at about 30 fps. `--run-duration` ends the app cleanly, so you do not need `Ctrl+C`. The apps are templates: your own logic goes into the callback, which in `hailo-detect` only prints the detected persons.

To use another model, download it and pass it with `--hef-path`. The download option in the documentation does not exist ([T-OD-12](#t-od-12-hailo-download-resources---model-does-not-exist)):

```bash
hailo-download-resources --group detection --resource-type model \
  --resource-name yolov11n --arch hailo10h
DISPLAY=:0 hailo-detect --input rpi --hef-path /usr/local/hailo/resources/models/hailo10h/<model>.hef
```

The Raspberry Pi models work the same way, for example `hailo-pose --input rpi --hef-path /usr/share/hailo-models/yolov8m_pose_h10.hef`.

Deviations: driver version reported as unknown ([T-OD-10](#t-od-10-hailo-apps-reports-an-unknown-driver-version)), dry run skips the checks ([T-OD-11](#t-od-11-installsh---dry-run-skips-the-prerequisite-check)), `hailortcli monitor` shows no data ([T-OD-13](#t-od-13-hailortcli-monitor-shows-no-data)).

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, TAPPAS Core 5.1.0, hailo-apps 26.10.0 (commit `c61f843`), Hailo Model Zoo v5.1.0, 22.10.2026.

### Own extension: browser stream and benchmark

To watch the detections live, the documentation demos and the picamera2-examples need a desktop window on the Pi, so either a monitor or VNC. Over VNC the video stutters heavily, and TigerVNC froze once. The examples also cannot measure anything. We therefore wrote our own tools on the same official building blocks: Picamera2, the `picamera2.devices.Hailo` class, and the idea of `mjpeg_server.py` from picamera2-examples. Streaming Picamera2 video as MJPEG with FastAPI comes from Sam Meech-Ward's video [Every Developer Needs a Raspberry Pi](https://www.youtube.com/watch?v=Vp4glSVPT8o), adapted from Hailo-8L and C++ to Hailo-10H and Python.

<!-- TODO image, enable once the file exists: ![Browser stream with model selection](images/stream_webpage.jpg) -->

What the stream does:

1. Picamera2 delivers two streams: `main` (1280×720) for display and `lores` (640×640) for the model. The camera's ISP does the scaling, not the CPU. Autofocus has to be enabled explicitly (`AfMode=Continuous`).
2. `lores` goes through `picamera2.devices.Hailo` to the selected HEF.
3. Boxes, skeletons or masks are drawn on `main` with OpenCV and sent as an MJPEG stream by FastAPI. The server listens only on the Tailscale IP of the Pi.
4. In the browser you choose model, source (live camera or a test video) and threshold, save snapshots and see fps, Hailo time and temperature. Measurements are written to a CSV file every 2 seconds.

Supported model types:

| Type | Models | Post-processing |
|---|---|---|
| Detection | all YOLO HEFs with NMS on the chip | none needed |
| Classification | `resnet_v1_50_h10` | top-3 of 1000 ImageNet classes |
| Pose | `yolov8s_pose_h10`, `yolov8m_pose_h10` | `postproc_yolov8_pose` from picamera2-examples `pose_utils.py`, imported unchanged |
| Instance segmentation | `yolov5n_seg_h10` | own implementation following hailo-apps `instance_segmentation` (MIT), NMS with OpenCV |
| External | NanoDet (`models/*.hef`) | own decoding and NMS, see [chapter 2](#2-integration-of-unsupported-models) |

The segmentation code of hailo-apps needs `scipy` and a compiled `cython_nms` module, which the stream's venv does not have. A shorter version based on OpenCV was simpler than installing both.

Problems with the `Hailo` class when switching models: [T-OD-15](#t-od-15-closing-the-hailo-model-hangs-with-hailo_timeout) and [T-OD-16](#t-od-16-loading-a-model-during-inference-freezes-the-program). Both are fixed in the stream.

Setup, start and all options are in [`code/README.md`](code/README.md).

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, Python 3.13.5, Picamera2 0.3.37, OpenCV 4.10.0, NumPy 2.2.4, FastAPI 0.143.0, uvicorn 0.54.0, 13.10.–20.11.2026.

---

## 2. Integration of unsupported models

Chapter 2 lives in its own folder: [`build_hef_fromExternalModel/`](build_hef_fromExternalModel/README.md). The DFC environment is described in [`setup_dataflow_compiler_external_models/`](../setup_dataflow_compiler_external_models/README.md).

Our model is [NanoDet-Plus-m-1.5x](https://huggingface.co/opencv/object_detection_nanodet) from the OpenCV Zoo (Apache-2.0): it detects the same 80 COCO classes as the YOLO models, but it is a different architecture, is not part of the Hailo Model Zoo v5.1.0, and Hailo provides no recipe for it.

| Section | Where it is now |
|---|---|
| 2.1 Research | [Model selection: Research](build_hef_fromExternalModel/README.md#research) |
| 2.2 Our chosen model | [Model selection: Our chosen model](build_hef_fromExternalModel/README.md#our-chosen-model) |
| 2.3 Compile to `.hef` | [Overview](build_hef_fromExternalModel/README.md#1-overview) and steps 1 to 6 |
| 2.4 Integration of the compiled `.hef` | [Step 7: Test on the Raspberry Pi](build_hef_fromExternalModel/README.md#step-7-test-on-the-raspberry-pi) and [Postprocessing on the Pi](build_hef_fromExternalModel/README.md#postprocessing-on-the-pi) |

Measurement results for NanoDet are in [3.2](#32-results), problems in [chapter 4](#4-troubleshooting-for-chapters-1-and-2) (T-OD-14, T-OD-15).

---

## 3. Measurements

### 3.1 Method and test setup

We measure on recorded videos instead of the live camera for two reasons: every model gets exactly the same frames, which the live camera cannot provide, and the speed is not capped by the camera's 30 fps. Video A only shows our office, so we added videos B and C with other scenes, where differences between the models become visible.

| Video | Content | Source | Frames |
|---|---|---|---|
| A | Office, one person, plant, wall clock, cup, phone, banana | Recorded by us with Camera Module 3, not in the repository (shows a person) | 900 (30 s, 1280×720, 30 fps) |
| B | Street with pedestrians and vehicles | hailo-apps: `/usr/local/hailo/resources/videos/example.mp4` | 336 (1280×720, 30 fps) |
| C | Drone view, many small objects | hailo-apps: `/usr/local/hailo/resources/videos/tiling_visdrone_720p.mp4` | 315 (1280×720, 29.8 fps) |

Videos B and C are installed with hailo-apps, so you can repeat our measurements on them without our recording.

`benchmark_video.py` reads the video frame by frame and gives every model identical frames: one warm-up inference, then for each frame resize to the model input, Hailo inference and evaluation. Threshold 0.5 unless stated otherwise. Pose and segmentation were measured live in the browser stream. CPU load and SoC temperature come from Netdata (`http://wiproraspai:19999`, see [root README 2.6](../README.md#26-monitoring-dashboard-netdata)). There is no ground truth, so detection counts are qualitative. Details in [`code/README.md`](code/README.md).

**What the values mean.** *Hailo ms* is the time of one `hailo.run()` call from Python: sending the frame to the Hailo-10H, inference, returning the outputs and converting them to float. Post-processing on the CPU, drawing and video decoding are not included. *fps* is the number of frames the whole loop of the stream or the benchmark handles per second; its steps run one after the other. Therefore:

- For pose and segmentation, the fps depend on the Hailo time plus the post-processing on the CPU (about 28 ms). Example: 33 ms + 28 ms gives about 14 fps for `yolov8m_pose_h10`.
- With a test video as source, decoding and scaling on the CPU lower the fps (`yolov8m_h10`: about 24 instead of 28 fps).
- `resnet_v1_50_h10` and NanoDet reach 30 fps because the camera, or the video, delivers 30 frames per second. The Hailo-10H would be faster.

`hailortcli run2` measures the chip alone, with random input and without Python, image transfer from the camera or conversion of the outputs (`hailortcli run2 -t 10 set-net <file>.hef`, 20.11.2026):

| Model | Input | `run2` fps | Hailo ms in the stream (test video B, 20.11.2026) |
|---|---|---|---|
| `resnet_v1_50_h10` | 224×224 | 307 | 4.8 |
| NanoDet (compiled by us) | 416×416 | 344 | 14.9 |
| `yolov8m_h10` | 640×640 | 76 | 26.6 |
| `yolov8m_pose_h10` | 640×640 | 79 | 33.0 |
| `yolov5n_seg_h10` | 640×640 | 48 | 83.0 |

`yolov5n_seg_h10` is small, but returns about 3.8 million raw values per frame (three outputs with 351 channels in 16 bit and the 160×160×32 mask prototypes). We assume that transferring and converting these outputs takes most of the 83 ms, since the chip alone handles 48 frames per second (not verified further).

### 3.2 Results

#### Speed

Test video A, Hailo inference time per frame. Throughput is without video decoding. All values in this section come from [`results/benchmark_summary.csv`](results/benchmark_summary.csv).

| Model | Source | Median ms | p95 ms | Frames/s |
|---|---|---|---|---|
| `nanodet` | compiled by us | 14.8 | 15.1 | 62.2 |
| `yolov11n` | Model Zoo | 16.6 | 16.8 | 51.1 |
| `yolov8m_h10` | Raspberry Pi | 26.2 | 26.5 | 34.0 |
| `yolov11m_h10` | Raspberry Pi | 27.2 | 27.5 | 33.0 |
| `yolov11m` | Model Zoo | 27.4 | 27.6 | 32.8 |
| `yolov11x` | Model Zoo | 57.0 | 57.5 | 16.6 |
| `resnet_v1_50_h10` (classification) | Raspberry Pi | 4.8 | 4.9 | 101.5 |

Test videos B and C (20.11.2026, threshold 0.5):

| Model | B median ms | B frames/s | B results/frame | C median ms | C frames/s | C results/frame |
|---|---|---|---|---|---|---|
| `nanodet` | 14.8 | 62.0 | 4.6 | 14.9 | 61.7 | 0 |
| `yolov11n` | 16.7 | 51.3 | 6.2 | 16.9 | 50.8 | 3.8 |
| `yolov8m_h10` | 26.6 | 33.4 | 7.3 | 26.9 | 33.7 | 16.0 |
| `yolov11m_h10` | 27.4 | 33.1 | 7.0 | 27.4 | 32.9 | 2.0 |
| `yolov11m` | 27.6 | 32.5 | 6.9 | 27.6 | 32.9 | 2.0 |
| `yolov11x` | 57.5 | 16.4 | 7.7 | 57.6 | 16.4 | 8.7 |
| `resnet_v1_50_h10` (classification) | 4.8 | 101.6 | 3 | 4.8 | 101.5 | 3 |

The Hailo time per frame on B and C is the same as on video A (within 0.5 ms), so it depends on the model, not on the scene. "Results/frame" is the mean number of detections per frame (for classification always the top 3).

Pose and segmentation, live in the stream on test video B:

| Model | fps | Hailo ms | Post-processing on CPU |
|---|---|---|---|
| `yolov8s_pose_h10` | 15.0 | 28 | about 27 ms |
| `yolov8m_pose_h10` | 13.5 | 33 | about 28 ms |
| `yolov5n_seg_h10` | 8 | 82 | about 28 ms |

<!-- TODO image, enable once the file exists: ![Pose in the browser stream](images/stream_pose_video_b.jpg) -->

Observations:

- The Hailo time is very stable: p95 is only about 0.3 ms above the median. Repeated runs on different days gave the same values.
- Model size decides the speed. `yolov11x` needs 7 contexts on the chip and manages at most about 17 fps, so it is too slow for 30 fps live video. Models up to size m keep up with the camera.
- The source of the HEF does not matter: `yolov11m` from Raspberry Pi and from the Hailo Model Zoo are two different compilations with the same speed and almost the same detections.
- Live with the camera, `yolov8m_h10` reaches about 28 fps; the camera's 30 fps is the limit. With a test video as source the stream drops to about 24 fps, because decoding and scaling run on the CPU.
- No throttling (`vcgencmd get_throttled` → `0x0`), SoC temperature at most about 60 °C.
- On the street scene (B), all detectors mainly find persons, traffic lights, bicycles and cars, with 4.6 (NanoDet) to 7.7 (`yolov11x`) results per frame.
- On the drone view (C, many small objects seen from above), the models differ strongly: `yolov8m_h10` reports 16 results per frame, mostly cars, the YOLO11 models of size n and m only 2 to 4, `yolov11x` 8.7. NanoDet finds nothing at threshold 0.5 and 0.6 objects per frame at its own threshold 0.35 (car, truck). Without ground truth we cannot say which of these counts is right.

#### External model NanoDet

| Test | NanoDet (HEF, Hailo) | Comparison |
|---|---|---|
| Chip alone (`hailortcli run2`, random input) | 344 fps | `yolov11n` (Model Zoo): 221 fps |
| One image incl. Python and transfer | 14.5 ms | original ONNX on the CPU: 68.1 ms |
| Test video A, Hailo time per frame | 14.8 ms (plus 2.8 ms post-processing and 1.0 ms letterbox on the CPU) | `yolov11n`: 16.6 ms, `yolov8m_h10`: 26.2 ms |
| Live stream, camera | 30 fps, 15 ms Hailo, about 5 ms post-processing | `yolov8m_h10`: 28.5 fps |

Quantisation to 8 bit cost little accuracy. Test image: `bus.jpg`, installed with hailo-apps in `/usr/local/hailo/resources/images/`. On it the bus scored 0.74 on the CPU and 0.73 on the Hailo, persons differed by 0.01 at most. With a stretched instead of letterboxed input, the bus dropped to 0.60. NanoDet's scores are lower than YOLO's (about 0.35 to 0.75 instead of 0.85 to 0.95), so the threshold of 0.35 from `nanodet.py` suits it better than 0.5.

<!-- TODO image, enable once the file exists: ![NanoDet on the Hailo-10H](images/nanodet_bus_hailo.jpg) -->

#### CPU vs. Hailo

Same NanoDet model, same pre- and post-processing, 100 runs each on one image:

| | Median | Frames/s | CPU load avg / max | SoC temperature avg / max |
|---|---|---|---|---|
| CPU (original ONNX, float32, OpenCV, 4 threads) | 68.1 ms | 14.6 | 32.8 / 83 % | 51.7 / 55.6 °C |
| Hailo-10H (HEF, int8) | 14.5 ms | 68.6 | 3.6 / 10 % | 49.0 / 49.6 °C |

#### Detection results (qualitative)

Test video A, number of frames (out of 900) that contain the class, threshold 0.5:

| Class | `yolov8m_h10` | `yolov11m_h10` | `yolov11n` | `yolov11m` | `yolov11x` | `nanodet` |
|---|---|---|---|---|---|---|
| person (visible almost all the time) | 893 | 869 | 781 | 882 | 900 | 822 |
| clock (always visible) | 3 | 693 | 313 | 678 | 2 | 698 |
| cup | 126 | 26 | 0 | 31 | 5 | 0 |
| cell phone | 38 | 44 | 0 | 41 | 44 | 0 |
| vase (probably the plant pot) | 9 | 183 | 385 | 223 | 0 | 0 |

No model wins everywhere. `yolov11m` finds the wall clock that `yolov8m` misses, but labelled a phone held close to the camera as "laptop"; `yolov8m` is better with the occluded person and the cup. `yolov11n` loses persons, phone and cup. A larger model is not automatically better: `yolov11x` sees the clock only with low confidence (median 0.32 at threshold 0.25). With NanoDet at its own threshold of 0.35, person rises to 881 and clock to 894 frames.

`resnet_v1_50_h10` classifies the whole image into one of 1000 ImageNet classes and has no class "person", so an office scene gives results like "iron". A banana held close to the camera was classified correctly.

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, scripts in [`code/`](code/README.md), 13.10.–20.11.2026.

---

## 4. Troubleshooting for chapters 1 and 2

Entries are numbered per area: `T-S-xx` setup ([root README](../README.md#5-troubleshooting)), `T-OD-xx` object detection, `T-STT-xx` speech-to-text, `T-CA-xx` conversational AI. Reference for the documentation demos: [Raspberry Pi: AI software](https://www.raspberrypi.com/documentation/computers/ai.html), accessed 12.10.2026. Reference for hailo-apps: release 26.10.0 and its documentation, 22.10.2026.

| ID | Symptom | Path | Status |
|---|---|---|---|
| T-OD-01 | Only 3 of 6 documented demos have a Hailo-10H model | Documentation demos | Documented |
| T-OD-02 | YOLOv6 demo runs without detections | Documentation demos | Documented |
| T-OD-03 | YOLOX and YOLOv5 person/face demos run without detections | Documentation demos | Documented |
| T-OD-04 | `hailo_yolov5_inference.json` does not exist | Documentation demos | Workaround |
| T-OD-05 | Segmentation demo aborts over SSH | Documentation demos | Workaround |
| T-OD-06 | Pose and segmentation print nothing with `-v 2` | Documentation demos | Documented |
| T-OD-07 | `rpicam-still` photo has no boxes | Documentation demos | Documented |
| T-OD-08 | Pi freezes with `rpicam-vid` and a Hailo stage | Documentation demos | Open |
| T-OD-09 | Pose demo draws no skeletons | Documentation demos | Workaround |
| T-OD-10 | hailo-apps reports an unknown driver version | hailo-apps | Can be ignored |
| T-OD-11 | `install.sh --dry-run` skips the prerequisite check | hailo-apps | Workaround |
| T-OD-12 | `hailo-download-resources --model` does not exist | hailo-apps | Workaround |
| T-OD-13 | `hailortcli monitor` shows no data | hailo-apps | Open |
| T-OD-14 | `hailortcli run` is not supported | Chapter 2 | Workaround |
| T-OD-15 | Closing the Hailo model hangs with `HAILO_TIMEOUT` | Own extension, chapter 2 | Fixed |
| T-OD-16 | Loading a model during inference freezes the program | Own extension | Fixed |

### T-OD-01 Only 3 of 6 documented demos have a Hailo-10H model

**Symptom:** the documentation lists demos for YOLOv6, YOLOv8, YOLOX, YOLOv5 (person/face), segmentation and pose. Only some of them detect anything on the AI HAT+ 2.
**Cause:** only `hailo_yolov8_inference.json`, `hailo_yolov8_pose.json` and `hailo_yolov5_segmentation.json` (plus `hailo_classifier.json`, which the documentation does not mention) contain a `hef_file_10` entry for the Hailo-10H. Checked in `/usr/share/rpi-camera-assets/hailo_*.json` and in the model selection of `hailo_postprocessing_stage.cpp`.
**Fix:** use the three demos with a Hailo-10H model, or the models from hailo-apps.
**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, `rpicam-apps-hailo-postprocess` 1.13.0-1, 12.10.2026.

### T-OD-02 YOLOv6 demo runs without detections

**Symptom:** `hailo_yolov6_inference.json` prints `Unable to use a suitable HEF file.`, then `HailoRT not ready!`. The preview keeps running without detections, and the exit code is 0.
**Cause:** the JSON file has neither `hef_file_10` nor `hef_file`, so rpicam-apps finds no model.
**Fix:** none for this demo. Use the YOLOv8 demo.
**Verification:** `timeout 20 rpicam-hello -t 5000 -n -v 2 --post-process-file /usr/share/rpi-camera-assets/hailo_yolov6_inference.json; echo $?` prints the two messages and `0`.
**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, `rpicam-apps-hailo-postprocess` 1.13.0-1, 13.10.2026.

### T-OD-03 YOLOX and YOLOv5 person/face demos run without detections

**Symptom:** `hailo_yolox_inference.json` and `hailo_yolov5_personface.json` print `HAILO_HEF_NOT_COMPATIBLE_WITH_DEVICE(93)`, then `HailoRT not ready!`. The preview keeps running, exit code 0.
**Cause:** both files only contain `hef_file` with a model compiled for the Hailo-8L. HEFs for Hailo-8/8L do not run on the Hailo-10H.
**Fix:** none for these demos.
**Verification:** same command as T-OD-02 with the respective JSON file.
**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, `rpicam-apps-hailo-postprocess` 1.13.0-1, 13.10.2026.

### T-OD-04 hailo_yolov5_inference.json does not exist

**Symptom:** the documented command uses `hailo_yolov5_inference.json`; rpicam-apps cannot open the file.
**Cause:** the package installs `hailo_yolov5_personface.json` instead (`ls /usr/share/rpi-camera-assets`).
**Fix:** use `hailo_yolov5_personface.json`. On the Hailo-10H it still finds nothing (T-OD-03).
**Tested with:** `rpicam-apps-hailo-postprocess` 1.13.0-1, 12.10.2026.

### T-OD-05 Segmentation demo aborts over SSH

**Symptom:** `hailo_yolov5_segmentation.json` aborts over SSH with `could not connect to display … Aborted`, exit code 134, even with `-n`.
**Cause:** the JSON file sets `"show_results": true`, so the stage opens its own window. Over SSH there is no display.
**Fix:** put `DISPLAY=:0` in front of the command. The window then appears on the Pi desktop (or in VNC).
**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, rpicam-apps 1.13.0-1, 13.10.2026.

### T-OD-06 Pose and segmentation print nothing with -v 2

**Symptom:** with `-v 2`, the detection demo prints a line per object (`Object: …`). The pose and segmentation demos print nothing.
**Cause:** only the detection stage writes its results as text.
**Fix:** check pose and segmentation visually (`DISPLAY=:0`), or use the browser stream.
**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, rpicam-apps 1.13.0-1, 13.10.2026.

### T-OD-07 rpicam-still photo has no boxes

**Symptom:** `rpicam-still -n -t 3000 --width 2304 --height 1296 --post-process-file …/hailo_yolov8_inference.json -o <file>.jpg` saves a photo without boxes and prints `HailoRT not ready!`. Same with `--zsl`.
**Cause:** for a still image, rpicam-still reconfigures the camera without the 640×640 `lores` stream, so the Hailo stage gets no image (output of `configuring streams`).
**Fix:** none in rpicam-apps. Save a frame with boxes via `/snapshot` in the browser stream.
**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, rpicam-apps 1.13.0-1, 12.10.2026.

### T-OD-08 Pi freezes with rpicam-vid and a Hailo stage

**Symptom:** `rpicam-vid -n -t 2000 --codec mjpeg --segment 1 --post-process-file /usr/share/rpi-camera-assets/hailo_yolov8_inference.json` (at 1920×1080 and 1280×720) froze the Pi completely: SSH and ping lost, restart needed. This happened in 2 of 2 attempts.
**Cause:** unknown. The power supply was detected with 5000 mA and `vcgencmd get_throttled` showed `0x0`, so undervoltage is unlikely.
**Fix:** none. Do not combine `rpicam-vid` with a Hailo stage. For live video use the [browser stream](#own-extension-browser-stream-and-benchmark).
**Next step:** the system log is now persistent ([root README 2.7](../README.md#27-persistent-system-log-deviation-from-the-default)). After the next freeze, read it with `journalctl -b -1 -k`.
**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, rpicam-apps 1.13.0-1, 12.10.2026.

### T-OD-09 Pose demo draws no skeletons

**Symptom:** `DISPLAY=:0 rpicam-hello -t 30000 -v 2 --post-process-file /usr/share/rpi-camera-assets/hailo_yolov8_pose.json` runs without an error (exit code 0) but draws no skeletons, neither in the preview nor in the separate window "Pose". A copy of the JSON file with `yolov8s_pose_h10` behaves the same.
**Cause:** the problem lies in the rpicam-apps pose demo; we did not find its exact cause. Excluded: the models (both draw skeletons in `pose.py` and `hailo-pose`), modified package files (`dpkg --verify` on `rpicam-apps`, `rpicam-apps-hailo-postprocess` and `hailo-models` shows no change), VNC (screenshots taken directly on `DISPLAY=:0`). According to the source (`post_processing_stages/hailo/hailo_yolov8_pose.cpp`, tag v1.13.0), the demo draws into the 640×640 input image in the window "Pose" and uses the TAPPAS library `libyolov8pose_post.so`. We found no forum reports on this.
**Fix:** use `pose.py` (picamera2-examples), `hailo-pose` (hailo-apps) or the browser stream.
**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, rpicam-apps 1.13.0-1, `hailo-models` 1.0.0-2, 13.10., 15.10. and 22.10.2026.

### T-OD-10 hailo-apps reports an unknown driver version

**Symptom:** `scripts/check_installed_packages.sh` reports `[ERROR] Driver version (unknown) … does not match HailoRT`, and `install.sh` shows `Driver: -1`.
**Cause:** the script looks for a package called `hailort-pcie-driver`. Raspberry Pi names it `h10-hailort-pcie-driver`, and the kernel module `hailo1x_pci` reports no version.
**Fix:** ignore the message. The installation completes ("Installation completed successfully").
**Verification:** `dpkg -l h10-hailort-pcie-driver` shows 5.1.1, `hailortcli fw-control identify` shows firmware 5.1.1.
**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, hailo-apps 26.10.0, 22.10.2026.

### T-OD-11 install.sh --dry-run skips the prerequisite check

**Symptom:** `./install.sh --dry-run` only prints "Would check …" for the prerequisites.
**Cause:** the dry run does not run the checks.
**Fix:** run `bash scripts/check_installed_packages.sh` separately before installing. It is read-only.
**Tested with:** hailo-apps 26.10.0, 22.10.2026.

### T-OD-12 hailo-download-resources --model does not exist

**Symptom:** the documentation names `hailo-download-resources --model <NAME>`; release 26.10.0 does not know this option.
**Fix:** `hailo-download-resources --group detection --resource-type model --resource-name <NAME> --arch hailo10h`.
**Verification:** `ls /usr/local/hailo/resources/models/hailo10h/` lists `<NAME>.hef`.
**Tested with:** hailo-apps 26.10.0, 22.10.2026.

### T-OD-13 hailortcli monitor shows no data

**Symptom:** `hailortcli monitor` with `HAILO_MONITOR=1` prints `Monitor did not retrieve any files`.
**Cause:** unknown.
**Fix:** none. Use the Hailo time measured in the scripts and Netdata for CPU and temperature.
**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, 22.10.2026.

### T-OD-14 hailortcli run is not supported

**Symptom:** `hailortcli run nanodet.hef` fails with `The "run" command is not supported for this device type! Use "run2" instead.`
**Cause:** the Hailo-10H only supports the newer command.
**Fix:** `hailortcli run2 -t 10 set-net <file>.hef`.
**Verification:** prints the frame rate (NanoDet: 344 fps).
**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, 23.10.2026.

### T-OD-15 Closing the Hailo model hangs with HAILO_TIMEOUT

**Symptom:** `close()` of `picamera2.devices.Hailo` hangs with `Failed to destroy VDevice! HAILO_TIMEOUT(4)`, for example when switching models in the stream. Only models with several raw outputs are affected (NanoDet, pose, segmentation); `yolov11n` (one output, NMS on the chip) closes in 0.21 s.
**Cause:** the program still holds the result arrays returned by `run()`, which point to HailoRT buffers. `hailortcli run2` releases the device cleanly, and `yolov8s_pose_h10` hangs even without our post-processing, so the device and the model are not the cause.
**Fix:** copy the results right after `run()` and drop the originals. Done in `stream_detection.py` v5.
**Verification:** the Hailo is released in 0.22 to 0.39 s for pose, segmentation and NanoDet; 11 model switches across all types without a hang.
**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, Picamera2 0.3.37, 30.10.2026.

### T-OD-16 Loading a model during inference freezes the program

**Symptom:** switching from `yolov8m_h10` to `resnet_v1_50_h10` in the stream froze the program; the log ends at the switch.
**Cause (assumption):** a model was loaded while an inference was running on the same Hailo device. Without a running inference, the same switch works in 0.17 to 0.22 s.
**Fix:** pause inference, close the old model, then load the new one. The switch takes about 0.5 s.
**Verification:** all following switches stable.
**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, Picamera2 0.3.37, 13.10.2026.

---

## 5. Implementation effort, limits and conclusion

### Effort

- Documentation demos and picamera2-examples: the packages are already installed with `hailo-h10-all`, the examples run unchanged. The work was in finding out which demos work on the Hailo-10H (T-OD-01 to T-OD-09).
- hailo-apps: installation about 7 minutes plus the version check beforehand.
- Own extension: browser stream, benchmark and post-processing for pose and segmentation.
- External model: compiling on an x86 host with GPU (compile step 8 min 19 s, see chapter 2) and our own post-processing on the Pi.

Approximate effort of the project team, from our time log (hours are recorded as story points, 1 story point = 2 h). **TODO:** decide whether this section states our effort or the expected effort for a reader who follows this guide.

| Part | Hours |
|---|---|
| Official paths: documentation demos (6 h), picamera2-examples (2 h), hailo-apps (4 h) | 12 |
| Own extension: browser stream v1 to v5, benchmark, pose and segmentation in the stream | 9 |
| External model: research and plan (2 h), DFC environment in Docker (6 h, also used for conversational AI), compilation of NanoDet (3 h), test and integration on the Pi (7 h) | 18 |
| This README (structure, troubleshooting T-OD-01 to T-OD-16) | 3 |
| **Total** | **about 42** |

### Limits

- Only 3 of the 6 documented vision demos work on the Hailo-10H, and the others fail without an error message (T-OD-01 to T-OD-03).
- The official examples are built for a local desktop. For remote work you need your own stream.
- The camera can be opened by one process at a time (`Device or resource busy`). Stop the stream before recording a test video or running a benchmark.
- Pose and segmentation need post-processing on the CPU (about 28 ms per frame), which limits them to 8 to 15 fps in our stream.
- An external model needs an x86 host with the Dataflow Compiler and its own post-processing on the Pi. Transformer-based detectors (DETR family) were not attempted; community reports describe them failing at the parse step on the Hailo-10H ([Hailo Community, 2026](https://community.hailo.ai/t/hailo-10h-on-rpi5-undocumented-api-findings-dfc-conversion-failures-with-transformer-based-models-swinv2-vit-convnext/18979)).
- Accuracy was only assessed qualitatively, without annotated data.

### Conclusion

**TODO** after the benchmark on test videos B and C.

---

## 6. References

Accessed between 12.10. and 30.10.2026.

- Raspberry Pi Ltd.: AI software. https://www.raspberrypi.com/documentation/computers/ai.html
- rpicam-apps. https://github.com/raspberrypi/rpicam-apps
- picamera2. https://github.com/raspberrypi/picamera2
- picamera2-examples (BSD-2-Clause). https://github.com/raspberrypi/picamera2-examples
- hailo-apps. https://github.com/hailo-ai/hailo-apps · Installation guide: https://github.com/hailo-ai/hailo-apps/blob/main/doc/user_guide/installation.md
- Hailo Model Zoo. https://github.com/hailo-ai/hailo_model_zoo
- OpenCV Zoo, NanoDet-Plus. https://huggingface.co/opencv/object_detection_nanodet · original project: https://github.com/RangiLyu/nanodet
- Ultralytics (YOLO). https://github.com/ultralytics/ultralytics
- Sam Meech-Ward: Every Developer Needs a Raspberry Pi (YouTube). https://www.youtube.com/watch?v=Vp4glSVPT8o
- PyTorch Hub ImageNet classes. https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt
