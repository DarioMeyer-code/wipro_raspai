# Object detection (computer vision)

Live object detection on Camera Module 3 video, with the inference running on the Hailo-10H. Also covered: image classification, pose estimation and segmentation with the models shipped by Raspberry Pi.

Prerequisite: the general setup from the [root README](../README.md#3-setup) is complete, and the camera is detected (`rpicam-hello --list-cameras`).

| Folder / file | Purpose |
|---|---|
| [`code/`](code/README.md) | Own scripts: browser stream, test video recording, benchmark |
| [`results/benchmark_testvideo_A/`](results/benchmark_testvideo_A/) | Benchmark summary (CSV) |

Screenshots, raw console output and sample frames ("Belege") are kept in the project's OneDrive folder `04_02_Umsetzung/Object_Detection/Belege/`, grouped by level.

## Use case

The camera image is analysed continuously. Every frame shows bounding boxes with class names and confidence for 80 everyday object classes (COCO), such as person, cup, cell phone or potted plant. You watch the result live in the browser over Tailscale, without a monitor on the Pi. Extra hardware: Camera Module 3.

## Approach

Following the [working method](../README.md#4-working-method-per-capability):

| Level | What we ran | Result |
|---|---|---|
| 1 Documentation demo | `rpicam-hello` with the Hailo JSON configs from the Raspberry Pi docs | Detection runs (yolov8m_h10). Only 3 of the 6 documented demos have a Hailo-10H model ([A1](#deviations-from-the-official-documentation)) |
| 2a Official Python examples | `tests/hailo.py`, `examples/hailo/detect.py`, `examples/hailo/pose.py` from picamera2-examples, unchanged | All 3 pass, including pose |
| 2b Official Hailo apps | hailo-apps | **TODO** (planned; coordinate with the team because it changes the system) |
| 3 Own extension | Browser stream (v1–v3), test video and benchmark | Headless, private via Tailscale, measurable and reproducible |

Level 3 was built before level 2a, because live video over VNC was unusable. Level 2a was run afterwards. Since then the rule is: check and reuse official examples first.

## Official model

### Shipped models

Package `hailo-models` 1.0.0-2 installs HEFs for the Hailo-10H in `/usr/share/hailo-models/`:

| Model | Task | Used by |
|---|---|---|
| `yolov8m_h10.hef` | Object detection, COCO 80 classes | rpicam demo, `detect.py`, our stream (**default**) |
| `yolov11m_h10.hef` | Object detection, COCO 80 classes | no demo; our stream |
| `resnet_v1_50_h10.hef` | Classification, ImageNet 1000 classes | `hailo_classifier.json`; our stream |
| `yolov8m_pose_h10.hef` | Pose | rpicam pose demo |
| `yolov8s_pose_h10.hef` | Pose | `pose.py`, `tests/hailo.py` (official default for H10 since 22.01.2026) |
| `yolov5n_seg_h10.hef` | Segmentation | rpicam segmentation demo |

Default model at a glance (`hailortcli parse-hef`, Hailo Model Zoo):

| Property | Value |
|---|---|
| Architecture | YOLOv8m (Ultralytics), 25.9 M parameters, 78.93 GOPs |
| Training data | COCO, 80 classes |
| Compiled for | HAILO15H, HAILO10H |
| Input | 640×640×3 UINT8 |
| Post-processing in the HEF | NMS on the chip, score 0.2, IoU 0.7, max. 100 boxes per class; output `(80, 5, 100)` FLOAT32 = per class `[y0, x0, y1, x1, score]` |
| Hailo reference | mAP 49.9 (float) / 49.2 (quantised), 76.2 FPS batch 1 on Hailo-10H (measured by Hailo with DFC 5.4.0, so for orientation only) |

### Level 1: documentation demos (rpicam-apps)

Follow [AI software → Run vision AI models](https://www.raspberrypi.com/documentation/computers/ai.html). To work over SSH without a preview window, add `-n` (no preview) and `-v 2` (detections as text):

```bash
timeout 40 rpicam-hello -t 20000 -n -v 2 \
  --post-process-file /usr/share/rpi-camera-assets/hailo_yolov8_inference.json
```

Output per object: `Object: <class>[<COCO id>] (<confidence>) @ x,y WxH`. The demo runs at ~30 fps, which equals the camera frame rate, so the Hailo is not the bottleneck.

How rpicam-apps chooses the model: it checks the chip, loads `hef_file_10` for a `HAILO10H`, otherwise falls back to `hef_file`, otherwise gives up ([source](https://github.com/raspberrypi/rpicam-apps/blob/main/post_processing_stages/hailo/hailo_postprocessing_stage.cpp)). Camera Module 3 has a powered autofocus, so the `acoustic_focus` stage is not needed.

### Level 2a: official Python examples (picamera2-examples)

```bash
cd ~/Documents/Capabilities
git clone --depth 1 https://github.com/raspberrypi/picamera2-examples.git   # tested: commit d25baef
cd picamera2-examples
python3 tests/hailo.py                       # function test: detection + pose, 30/30 frames each
cd examples/hailo
DISPLAY=:0 python3 detect.py                 # boxes in a Qt window on the Pi desktop
DISPLAY=:0 python3 pose.py                   # skeletons (yolov8s_pose_h10 + pose_utils.py)
```

Use the system Python, not a venv. `Ctrl+C` does **not** stop `detect.py` or `pose.py`, because the Qt window holds the event loop. Close the window, or run `pkill -f detect.py` in a second terminal.

`tests/hailo.py` only checks *that* the chip returns results, not *whether* they are correct. The full test suite (`run_tests.py`, 126 tests) is not needed. Only one test concerns the Hailo, and the rest checks camera internals.

### Deviations from the official documentation

Reference: [Raspberry Pi: AI software](https://www.raspberrypi.com/documentation/computers/ai.html), accessed 12.10.2026, `rpicam-apps-hailo-postprocess` 1.13.0-1.

| # | Docs say | Finding on AI HAT+ 2 (Hailo-10H) |
|---|---|---|
| A1 | Demos for YOLOv6, YOLOv8, YOLOX, YOLOv5 (person/face), segmentation, pose | Only YOLOv8 detection, YOLOv8 pose and YOLOv5 segmentation (plus the classifier, which is not in the docs) have a Hailo-10H model (`hef_file_10`) |
| A2 | YOLOv6 demo | No HEF at all → `Unable to use a suitable HEF file.`, then `HailoRT not ready!`. The preview keeps running without detection, **exit code 0** (silent failure) |
| A3 | YOLOX and YOLOv5 person/face demos | Only a Hailo-8L HEF → `HAILO_HEF_NOT_COMPATIBLE_WITH_DEVICE(93)`, then `HailoRT not ready!`, **exit code 0** (silent failure) |
| A4 | Command with `hailo_yolov5_inference.json` | File does not exist; the available file is `hailo_yolov5_personface.json` |
| A5 | Segmentation command | `"show_results": true` opens its own window, even with `-n`. Over SSH it aborts with `could not connect to display … Aborted` (exit 134). Workaround: prefix `DISPLAY=:0` |
| A6 | Text output with `-v 2` | Only detection prints results; segmentation and pose print nothing, so they can only be checked visually |
| A7 | (not in docs) still photo with boxes | `rpicam-still` has no lores stream → `HailoRT not ready!`, no boxes. `rpicam-vid --codec mjpeg` with a Hailo stage **hung the Pi completely** (2 of 2 attempts, cause unknown, T-03) |
| A8 | Pose demo `hailo_yolov8_pose.json` (yolov8m_pose_h10) | Runs without error but shows **no skeletons**. The official `pose.py` (yolov8s_pose_h10) shows them correctly, so the chip works. Whether model m vs. s or the rpicam post-processing is the cause has not been checked |

For T-03, the system log is now persistent ([root README 3.7](../README.md#37-persistent-system-log-deviation-from-the-default)). After the next crash, read it with `journalctl -b -1 -k`.

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, rpicam-apps 1.13.0-1, Picamera2 0.3.37, 12.–15.10.2026.

## Own extension: browser stream and benchmark (level 3)

The official examples (levels 1 and 2a) need a desktop window. Over VNC they stutter heavily, TigerVNC froze once, and they have no measurement function. That is why we built our own tools on the same official building blocks: Picamera2, the `picamera2.devices.Hailo` class, and the principle of `mjpeg_server.py` and `detect.py` from picamera2-examples. The code is not copied from there. The idea comes from Sam Meech-Ward's video (Picamera2 + FastAPI + MJPEG), adapted from Hailo-8L/C++ to Hailo-10H/Python.

Details, setup and usage are in [`code/README.md`](code/README.md). In short:

1. **Camera:** Picamera2 delivers two streams, `main` 1280×720 for display and `lores` 640×640 for the model. The ISP does the scaling, not the CPU. Autofocus is set explicitly (`AfMode=Continuous`), because Picamera2 does not enable it automatically.
2. **Inference:** `lores` → `picamera2.devices.Hailo` → HEF. NMS already runs on the chip.
3. **Drawing:** boxes and labels with OpenCV on `main`.
4. **Delivery:** JPEG → MJPEG via FastAPI/uvicorn, bound **only to the Tailscale IP**. It is not reachable from the LAN (tested) or from the internet.
5. **Extras:** model and source selection in the browser (live camera or test video), threshold, `/snapshot`, `/stats`, measurements every 2 s as CSV.

### Problem: changing the model while inference runs hangs the program

**Symptom:** switching from yolov8m to ResNet in the stream froze the program; the log ends at the switch.
**Cause (assumption):** a model was loaded in parallel to a running inference on the same Hailo device.
**Fix:** pause inference, close the old model, load the new one (~0.5 s pause).
**Verification:** all subsequent switches stable.

## External model

**TODO.** No external model has been integrated yet. Next step, requested by the client: compile a model (for example from Hugging Face) to HEF with a Dataflow Compiler version that matches HailoRT 5.1.x, document every step, and measure the effort. The stream already picks up extra models from `./models/*.hef`.

## Measurements

Benchmark with test video A (30 s, 900 frames, 1280×720, office scene). All models get identical frames; threshold 0.5. File: [`results/benchmark_testvideo_A/`](results/benchmark_testvideo_A/).

| Model | Hailo ms mean / median / p95 | Pre-processing ms | Throughput (frames/s, without decoding) | Results per frame | Temp. °C |
|---|---|---|---|---|---|
| yolov8m_h10 | 26.18 / 26.18 / 26.52 | 3.0 | 34.2 | 2.41 | 50.7 → 52.9 |
| yolov11m_h10 | 27.21 / 27.22 / 27.48 | 3.3 | 32.8 | 3.25 | 52.9 → 50.7 |
| resnet_v1_50_h10 | 4.77 / 4.75 / 4.88 | 5.1 | 101.5 | 3 (top-3) | 52.4 → 52.9 |

Live (stream, camera): ~28 fps at 26 ms per frame with yolov8m. The camera limits this to 30 fps. With a test video as source, the stream reaches ~24 fps, because decoding and scaling happen on the CPU. No throttling (`throttled=0x0`), max. ~53 °C. The official examples use ~5–6 % CPU, so the load is on the Hailo.

Detections over all 900 frames (frames containing the class). There is no ground truth, so these results are **qualitative**:

| Class | yolov8m | yolov11m |
|---|---|---|
| potted plant | 900 | 900 |
| person | 894 | 875 |
| clock (always visible) | 3 | 693 |
| banana | 172 | 160 |
| cup | 126 | 26 |
| vase | 9 | 183 |

Findings:

- **Speed:** yolov8m and yolov11m are practically equal and very stable (p95 only ~0.3 ms above the median).
- **Detection:** there is no clear winner. yolov11m is better on small or static objects (the clock), but confused a phone with a laptop. yolov8m is better on an occluded person and on the cup.
- **ResNet:** it is not a poor model; it solves a different task. It classifies the whole image into ImageNet classes, and ImageNet has no "person" class. A banana held into the camera was classified correctly. Here, CPU pre-processing (5.1 ms) takes longer than the inference itself (4.8 ms).
- **CPU comparison:** not measured yet. As a reference, Sam Meech-Ward reports YOLOv8n on the CPU at ~1 fps. **TODO:** measure it ourselves (picamera2-examples/tensorflow).

## Limits

- Only 3 of the 6 documented vision demos work on the Hailo-10H. The others fail silently with exit code 0 (A1–A3).
- The official examples are built for a local desktop. They are not usable remotely for live video, so use the browser stream instead.
- The camera can only be used by one process at a time (`Device or resource busy`). Stop the stream before recording a test video or running a benchmark (`./stop_stream.sh`).
- Pose and segmentation are not yet supported in our own stream (they need their own post-processing; plan: import `pose_utils.py` from picamera2-examples).
- Open (minor): the official examples use `lores` format `RGB888`, our stream uses `BGR888`. Results are plausible; the effect has not been measured.

## Verdict

**TODO** after level 2b, the external model and the CPU comparison. Interim: object detection with the shipped models works reliably and in real time (camera-limited at ~28 fps). The setup effort is low with the official tools. The official demos are only partly usable on the Hailo-10H, and remote viewing needs your own stream.
