# Building a `.hef` from an External Model: NanoDet on Hailo-10H

This guide documents how we converted an object-detection model that is **not** part of the Hailo Model Zoo into a `.hef` file that runs on the Hailo-10H on our Raspberry Pi. It covers every step we took, why we took it, what to watch out for, and where the information came from.

Example model: **NanoDet-Plus-m-1.5x (416×416)** from the OpenCV Model Zoo on Hugging Face.

> **Prerequisite:** A working Hailo Dataflow Compiler (DFC) environment. We use our own Docker image `hailo-dfc:5.1.0` (Ubuntu 24.04, CUDA 12.5.1, cuDNN 9.10, DFC 5.1.0) with GPU support. See the DFC setup README in this repository for how it was built.

---

## Table of Contents

1. [Model selection](#model-selection)
2. [Overview](#1-overview)
3. [Versions](#2-versions)
4. [Files in this folder](#3-files-in-this-folder)
5. [Step 1: Download the model](#step-1-download-the-model)
6. [Step 2: Inspect the model](#step-2-inspect-the-model)
7. [Step 3: Parse (ONNX → HAR)](#step-3-parse-onnx--har)
8. [Step 4: Create the calibration set](#step-4-create-the-calibration-set)
9. [Step 5: Optimize / quantize](#step-5-optimize--quantize)
10. [Step 6: Compile (HAR → HEF)](#step-6-compile-har--hef)
11. [Step 7: Test on the Raspberry Pi](#step-7-test-on-the-raspberry-pi)
12. [Postprocessing on the Pi](#postprocessing-on-the-pi)
13. [Common questions](#common-questions)
14. [Possible improvements](#possible-improvements)
15. [Sources](#sources)

---

## Model selection

### Research

We were looking for an object-detection model that Hailo does not support on the Hailo-10H. Our criteria (research 22.–23.10.2026):

- not in the [Hailo Model Zoo v5.1.0](https://github.com/hailo-ai/hailo_model_zoo/blob/v5.1.0/docs/public_models/HAILO10H/HAILO10H_object_detection.rst), so there is no Hailo recipe (end nodes, model script, NMS configuration) to copy;
- a convolutional network, because transformer-based models are reported to fail on the Hailo-10H already at the parse step ([Hailo Community, 2026](https://community.hailo.ai/t/hailo-10h-on-rpi5-undocumented-api-findings-dfc-conversion-failures-with-transformer-based-models-swinv2-vit-convnext/18979));
- a float ONNX or TFLite file is available, and the licence allows its use in this project.

| Candidate | Source | What it does | Assessment |
|---|---|---|---|
| NanoDet-Plus-m-1.5x | [OpenCV Zoo on Hugging Face](https://huggingface.co/opencv/object_detection_nanodet) (Apache-2.0); original project [RangiLyu/nanodet](https://github.com/RangiLyu/nanodet) | Detects the 80 COCO classes; small anchor-free CNN, input 416×416 | NanoDet-Plus is not in the Model Zoo v5.1.0; the Zoo only has three NanoDet variants with a RepVGG backbone (`nanodet_repvgg`, `nanodet_repvgg_a12`, `nanodet_repvgg_a1_640`). Float ONNX and reference pre- and post-processing (`nanodet.py`) are available. Same classes as the YOLO models, so results on the same test video are comparable. Also runs with OpenCV on the Pi CPU, which allows a CPU vs. Hailo comparison with the same model. **Chosen** |
| PicoDet-S "SpotPredator" | [JZVince/spotpredator-picodet](https://huggingface.co/JZVince/spotpredator-picodet) (Apache-2.0), based on Baidu [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection) | Detects predators (coyote, fox, bird of prey) to protect chickens; input 640×640 | Not in the Model Zoo, available as TFLite, so it would test the second input format of the DFC. Not chosen: the training images are only partly public, which makes calibration harder, and the classes cannot be tested live in an office |
| YOLOX (original) | [Megvii YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache-2.0), ONNX export | Detects the 80 COCO classes | The Model Zoo only has modified variants (`yolox_tiny`, `yolox_s_leaky`, `yolox_s_wide_leaky`, `yolox_l_leaky`). Not pursued after NanoDet was chosen |
| RF-DETR Nano and other DETR-type detectors | [RF-DETR](https://rfdetr.roboflow.com/latest/) (Apache-2.0) | Transformer-based detectors | Not attempted. Attention and LayerNorm layers fit the Hailo-10H poorly (see the community report above), and the [Ultralytics Hailo export](https://docs.ultralytics.com/integrations/hailo) does not accept RT-DETR |

For every model in the Hailo Model Zoo, Hailo ships a recipe: a configuration with the end nodes, the model script (`.alls`) and the NMS settings used to compile it. A model with a recipe can be compiled by following it. We deliberately chose a model without one: the recipes of the RepVGG variants do not cover NanoDet-Plus, so the end nodes, the model script and the post-processing were worked out from the ONNX graph and the reference implementation (Steps 2 to 5). We had also planned a control run with a model that has a complete recipe (YOLO11n), to compare our toolchain with Hailo's. We left it out because NanoDet compiled and ran on the first attempt, with almost the same detections as the original ONNX model on the CPU (see [Possible improvements](#possible-improvements)).

### Our chosen model

NanoDet-Plus-m-1.5x (416×416) from the OpenCV Zoo, because it detects the same 80 COCO classes as the supported YOLO models but has an architecture for which Hailo provides no recipe.

---

## 1. Overview

```
nanodet.onnx  (float32, from Hugging Face)
     │
     │  [PC, inside Docker container with the DFC]
     ▼
hailo parser    → nanodet.har            (Hailo representation, still float)
hailo optimize  → nanodet_optimized.har  (quantized to 8-bit, using calibration images)
hailo compiler  → nanodet.hef            (binary for the Hailo-10H)
     │
     │  [Raspberry Pi with Hailo-10H, HailoRT 5.1.1]
     ▼
HailoRT runs the network  →  Python postprocessing (decode boxes + NMS)  →  detections
```

All `hailo …` and `python …` commands below are run **inside the container**, in `/work`. The container is started on the host with:

```bash
docker run -it --rm --gpus all -v ~/hailo/work:/work hailo-dfc:5.1.0
```

`~/hailo/work` on the host is the same folder as `/work` in the container. Put all files (model, scripts, images) there. Anything outside `/work` is lost when the container exits (`--rm`).

---

## 2. Versions

| Component | Version |
|---|---|
| Hailo Dataflow Compiler | 5.1.0 (in Docker, x86_64 host with GTX 1070) |
| HailoRT on the Pi | 5.1.1 |
| Target architecture | `hailo10h` |
| Model | `object_detection_nanodet_2022nov.onnx` (float32, ONNX opset 11) |

---

## 3. Files in this folder

| File | Purpose |
|---|---|
| `inspect_onnx.py` | Prints inputs, outputs, operator counts and traces every output back to its last `Conv` node. Used to find the end nodes for the parser. |
| `make_calib.py` | Builds the calibration set (`.npy`) from a folder of images: letterbox to 416×416, BGR, raw 0–255 values. |
| `nanodet.alls` | Model script for `hailo optimize` (normalization + optimization level). |

The model (`.onnx`), calibration data (`.npy`), intermediate `.har` files and the final `.hef` are **not** committed (size; the DFC output is generated).

---

## Step 1: Download the model

```bash
cd ~/hailo/work
wget -O nanodet.onnx "https://huggingface.co/opencv/object_detection_nanodet/resolve/main/object_detection_nanodet_2022nov.onnx"
```

**Why this file:** The repository contains three ONNX files:

| File | Use it? |
|---|---|
| `object_detection_nanodet_2022nov.onnx` (float32, 3.8 MB) | **Yes** |
| `object_detection_nanodet_2022nov_int8.onnx` | No |
| `object_detection_nanodet_2022nov_int8bq.onnx` (block-quantized) | No |

The int8 variants are already quantized for OpenCV DNN. The Hailo DFC performs its own quantization and needs the float model as input.

**What we learned from the model repository** (`nanodet.py` in the Hugging Face repo, i.e. the reference implementation):

| Property | Value | Relevance for Hailo |
|---|---|---|
| Input size | 416 × 416 | Calibration images and runtime input must have this size |
| Channel order | **BGR** (images are read with OpenCV) | Calibration images and runtime input must be BGR (confirmed on the Pi: BGR input gave slightly higher scores than RGB, e.g. bus 0.60 vs. 0.50) |
| Normalization | mean `[103.53, 116.28, 123.675]`, std `[57.375, 57.12, 58.395]` | Moved onto the chip via the model script (Step 5) |
| Classes | 80 (COCO) | – |
| Box regression | Distribution (GFL), `reg_max = 7` → 4 × 8 = 32 values per position | Decoded on the Pi |
| License | Apache 2.0 | OK for our project |

---

## Step 2: Inspect the model

```bash
python inspect_onnx.py nanodet.onnx
```

**Why:** The parser needs to know where the network should end on the chip. Many detection models end with reshaping and activation layers that are pointless or unsupported on the accelerator. We want to cut the graph right after the last convolutions and do the rest on the CPU.

**Our output (shortened):**

```
=== Inputs
input.1: [1, 3, 416, 416]

=== Outputs
792: [1, 2704, 80]     795: [1, 2704, 32]
814: [1, 676, 80]      817: [1, 676, 32]
836: [1, 169, 80]      839: [1, 169, 32]

=== Path output -> last Conv
792 <- Transpose_297 <- Reshape_296 <- Sigmoid_294 <- Split_293 <- Conv_292 [1, 112, 52, 52]
814 <- Transpose_314 <- Reshape_313 <- Sigmoid_311 <- Split_310 <- Conv_309 [1, 112, 26, 26]
836 <- Transpose_331 <- Reshape_330 <- Sigmoid_328 <- Split_327 <- Conv_326 [1, 112, 13, 13]
(box outputs 795/817/839 go through the same Split and Conv nodes)
```

**What this tells us:**

- **Only three detection heads**, not four: 2704 = 52², 676 = 26², 169 = 13² → strides 8, 16 and 32. `nanodet.py` lists stride 64 too, but it is never used (`zip()` stops at the shortest list).
- **Each head is a single `Conv` with 112 channels** = 80 class scores + 32 box values. After that come only `Split → Sigmoid → Reshape → Transpose`.
- Therefore the end nodes are **`Conv_292`, `Conv_309`, `Conv_326`**.

> **Note:** For the box outputs the script shows `Split … [1, 80, …]` because it only prints the shape of the Split's *first* output. The box branch actually uses the second output (32 channels). This does not matter for choosing the end nodes.

> **Tip:** [Netron](https://netron.app) shows the ONNX graph visually and is useful for a first look. For the parser you need the exact node names, which the script prints directly.

---

## Step 3: Parse (ONNX → HAR)

```bash
hailo parser onnx nanodet.onnx \
    --hw-arch hailo10h \
    --start-node-names input.1 \
    --end-node-names Conv_292 Conv_309 Conv_326 \
    --har-path nanodet.har
```

**Why:** The parser translates the ONNX graph into Hailo's internal representation (`.har`). The `--hw-arch` is stored in the HAR and does not need to be repeated in later steps.

**Watch out:**

- The parser asks: *"Would you like to add nms postprocess command to the model script? (y/n)"* → we answered **`n`**.
  - Hailo's built-in NMS expects YOLO-style heads with **separate** box and class convolutions. NanoDet combines both in one 112-channel conv, and computes box centers slightly differently (`x·stride + 0.5·(stride − 1)` instead of `(x + 0.5)·stride`).
  - The remaining postprocessing works on small tensors and is cheap on the Pi CPU. On-chip NMS could be revisited later if it becomes a bottleneck.
- If the parser proposes its own end nodes, decline and use the three above.

**Result:** `nanodet.har`

---

## Step 4: Create the calibration set

### Why do we need images? (We are not training!)

The model keeps all its trained knowledge from Hugging Face. The images are used for **quantization**, not training:

- The model computes in 32-bit floating point. The Hailo chip computes in **8-bit integers**, which is what makes it fast and efficient.
- **Weights** are fixed and can be converted directly.
- **Activations** (intermediate values flowing through the network) depend on the input image. To choose good 8-bit ranges per layer, the DFC must observe the value ranges on real images. Too wide a range loses detail; too narrow a range clips large values.
- No labels or bounding boxes are needed. The images are only passed through the network and measured.
- At optimization level 2 (with GPU), the DFC additionally runs **Quantization-Aware Fine-Tuning**: it slightly adjusts the weights so the 8-bit model's outputs match the original float model's outputs. The original model acts as the "teacher"; the model does not learn anything new.

This is also why calibration images should be **representative** of what the model will see later.

### Images

We used **COCO val2017** (the dataset NanoDet was trained/evaluated on) as a general starting point:

```bash
cd ~/hailo/work            # on the host
wget http://images.cocodataset.org/zips/val2017.zip   # ~800 MB
unzip -q val2017.zip
```

For a real deployment, images from the actual camera and scenes are better.

### Build the `.npy`

`make_calib.py` must be in `~/hailo/work` on the host (= `/work` in the container). Run it **inside the container**:

```bash
python make_calib.py val2017 calib_nanodet.npy --count 512
```

What the script does, and why:

| Processing | Reason |
|---|---|
| Letterbox resize to 416×416 (keep aspect ratio, pad with 0) | Same geometry the model sees at runtime |
| Convert RGB → **BGR** | The model was trained on OpenCV (BGR) images |
| **No** normalization, values stay 0–255 | Normalization is added to the model in Step 5 |
| Layout NHWC, float32: `(N, 416, 416, 3)` | Format expected by `hailo optimize` |

512 images ≈ 1 GB file. This is normal.

> **Watch out:** The preprocessing here must match the preprocessing on the Pi exactly (size, letterbox, BGR, raw 0–255). Otherwise the measured ranges do not fit the real input.

---

## Step 5: Optimize / quantize

### Model script `nanodet.alls`

```
normalization1 = normalization([103.53, 116.28, 123.675], [57.375, 57.12, 58.395])
model_optimization_flavor(optimization_level=2, compression_level=0)
```

- **Line 1** adds the mean/std normalization from `nanodet.py` as the first layer on the chip. The values are in BGR order, matching the original model. Benefit: the Pi only resizes the raw camera image and sends uint8 data; no float math on the CPU.
- **Line 2**: optimization level 2 enables the fine-tuning described above (requires a GPU). `compression_level=0`: no extra weight compression, the model is small enough.

### Run

```bash
hailo optimize nanodet.har \
    --calib-set-path calib_nanodet.npy \
    --model-script nanodet.alls \
    --output-har-path nanodet_optimized.har
```

Took a few minutes on our GTX 1070.

### Reading the log

| Log line | Meaning |
|---|---|
| `Using dataset with 64 entries for calibration` | The statistics collector uses 64 images by default. Normal. |
| `Quantization-Aware Fine-Tuning: Dataset didn't have enough data for dataset_size of 1024. Quantizing using calibration size of 512` | Harmless. Fine-tuning prefers 1024 images and used our 512. The optimization level was **not** reduced. |
| `Starting Quantization-Aware Fine-Tuning … Epoch 1/4` | Fine-tuning is running → **the GPU is being used**. Without a GPU this step would not run. |
| `Bias Correction skipped`, `Adaround skipped`, … | Other algorithms not used at this level. Normal. |
| `Add Normalization Layer skipped` | Refers to an internal step, **not** our model script normalization (verified below). |

**Bad sign (did not happen):** `Reducing optimization level to 0 … there's no available GPU`. Then the GPU fix (`CUDA_VISIBLE_DEVICES=0`, see setup README) is not active. Check with `echo $CUDA_VISIBLE_DEVICES`.

### Verify the normalization is in the model

```bash
python -c "
from hailo_sdk_client import ClientRunner
r = ClientRunner(har='nanodet_optimized.har')
layers = r.get_hn_dict()['layers']
for name, l in list(layers.items())[:6]:
    print(f'{name:40s} {l[\"type\"]}')
print('...')
for name, l in list(layers.items())[-4:]:
    print(f'{name:40s} {l[\"type\"]}')
"
```

Our output:

```
nanodet/input_layer1                     input_layer
nanodet/normalization1                   normalization   <- present
nanodet/conv1                            conv
nanodet/maxpool1                         maxpool
...
nanodet/output_layer3                    output_layer
```

Alternatively: `hailo visualizer nanodet_optimized.har --no-browser` creates an `.svg` of the graph that can be opened in a browser on the host.

**Result:** `nanodet_optimized.har`

---

## Step 6: Compile (HAR → HEF)

```bash
hailo compiler nanodet_optimized.har
```

**Why:** The compiler maps the quantized layers onto the clusters of the Hailo-10H and produces the binary `.hef`.

Took **~8 minutes** on our machine. End of the log:

```
[info] nanodet Successful Partition and Allocation (duration: 8m 14s)
[info] nanodet Successful Compilation (duration: 8m 19s)
[info] Saved HEF to: /work/nanodet.hef
[info] Saved HAR to: /work/nanodet_compiled.har
```

**Observation:** The compiler split the model into **4 contexts** (`nanodet_context_0` … `_3`). Each inference loads these parts one after another. On the Hailo-10H this is supported (it is designed for context switching), but it costs some throughput. Acceptable for a first version; see [Possible improvements](#possible-improvements).

> **Measured on the Pi (29.10.2026):** despite the 4 contexts, NanoDet is fast: 14.5 ms per image via Python (picamera2 `Hailo` class), 62 fps over the 900 frames of our test video A – faster than `yolov11n` from the Hailo Model Zoo (16.6 ms, 51 fps) and fast enough for the 30 fps camera.

**Result:** `nanodet.hef` (the file for the Pi). `nanodet_compiled.har` is not needed on the Pi.

---

## Step 7: Test on the Raspberry Pi

Copy the HEF into the `models/` folder of the object-detection scripts (run on the host, not in the container). The repository already contains our `nanodet.hef` there ([`../code/models/`](../code/models/)), so you only need this step for your own compilation:

```bash
scp ~/hailo/work/nanodet.hef <user>@<pi-address>:<repository>/object-detection/code/models/
```

On the Pi, in `object-detection/code/`:

```bash
hailortcli --version            # should be 5.1.x, matching DFC 5.1.0
hailortcli parse-hef models/nanodet.hef
hailortcli run2 -t 10 set-net models/nanodet.hef   # Hailo-10H: use run2 (run is not supported)
```

Expected:

- `parse-hef`: one input 416×416×3 (UINT8) and three outputs 52×52×112, 26×26×112, 13×13×112.
- `run2`: benchmark with random input, prints FPS.

> **Note (Hailo-10H):** The older `hailortcli run nanodet.hef` fails with *"The "run" command is not supported for this device type! Use "run2" instead."* (HailoRT 5.1.1, tested 23.10.2026).

**Actual output on our Pi (23.10.2026, HailoRT 5.1.1; the HEF was then in `~/objectDetectionExternalModels/`):**

```
$ hailortcli parse-hef ~/objectDetectionExternalModels/nanodet.hef
HEF Compatible for: HAILO15H, HAILO10H
Network group name: nanodet, Multi Context - Number of contexts: 4
    Network name: nanodet/nanodet
        VStream infos:
            Input  nanodet/input_layer1 UINT8, NHWC(416x416x3)
            Output nanodet/conv42 UINT8, NHWC(52x52x112)
            Output nanodet/conv45 UINT8, NHWC(26x26x112)
            Output nanodet/conv48 UINT8, NHWC(13x13x112)

$ hailortcli run2 -t 10 set-net ~/objectDetectionExternalModels/nanodet.hef
nanodet: fps: 344.17
```

- The HEF loads and runs on HailoRT 5.1.1 (compiled with DFC 5.1.0) – inputs and outputs exactly as expected.
- 344 fps is the chip alone with random input (for comparison, `yolov11n` from the Hailo Model Zoo: 221 fps with the same command). Including Python and data transfer it is 14.5 ms per image (see Step 6 note).

---

## Postprocessing on the Pi

Because we cut the graph after the three `Conv` layers, the Pi receives per head a tensor of shape `H × W × 112` and must reproduce what the removed ONNX nodes and `nanodet.py` did:

1. **Preprocess:** read frame (BGR), letterbox to 416×416, send as uint8. (Normalization happens on the chip.)
2. **Split channels:** `[:80]` = class logits, `[80:]` = 32 box values.
3. **Sigmoid** on the class logits (was `Sigmoid_294/311/328` in ONNX).
4. **Box decoding (GFL):** reshape the 32 values to 4 × 8, softmax over the 8 bins, take the expected value with `[0..7]`, multiply by the stride → distances left/top/right/bottom.
5. **Anchor centers:** `cx = x·stride + 0.5·(stride − 1)`, `cy = y·stride + 0.5·(stride − 1)` for strides 8, 16, 32.
6. **Boxes:** `x1 = cx − l`, `y1 = cy − t`, `x2 = cx + r`, `y2 = cy + b`; clip to 416.
7. **NMS** (e.g. `cv2.dnn.NMSBoxes`, score threshold 0.35, IoU 0.6 as in `nanodet.py`).
8. Undo the letterbox to map boxes back to the original image.

Steps 2–7 correspond to `post_process()` in `nanodet.py` and can largely be reused.

**Status (29.10.2026): implemented and tested on the Pi.** The postprocessing above was implemented in our object-detection scripts (`nanodet_preprocess()` and `nanodet_decode()` in [`../code/postprocessing.py`](../code/postprocessing.py), used by `nanodet_check.py`, the video benchmark and the live browser stream). It takes about 2.8 ms per frame on the Pi CPU (plus ~1 ms letterbox). Results on `bus.jpg`: bus 0.73 and three persons with correctly placed boxes.

> **Watch out:** HailoRT returns outputs in **NHWC** order (`H, W, C`), while the ONNX model used NCHW. Also check whether the output is returned quantized (uint8) or already dequantized (float32) and dequantize if needed.
>
> **Answered on the Pi:** outputs arrive as NHWC (`52×52×112` etc.). With the picamera2 `Hailo` class (default output type FLOAT32) HailoRT already dequantizes them, so no manual dequantization is needed.

---

## Common questions

**Are we training the model?**
No. The trained weights from Hugging Face are kept. The calibration images are only used to choose the 8-bit value ranges (and to fine-tune quantization error against the original model). See Step 4.

**Why the float ONNX and not the int8 one?**
The DFC quantizes for the Hailo hardware itself and needs float input.

**Where do the scripts go — in Docker or on the host?**
On the host in `~/hailo/work`. The folder is mounted as `/work` in the container. Execute the scripts in the container.

**Why say `n` to the NMS question?**
See Step 3: NanoDet's head layout does not match Hailo's built-in NMS meta-architectures.

**512 or 1024 calibration images?**
512 worked; the DFC only warned and used 512 for fine-tuning. 1024 may give slightly better accuracy and is a cheap experiment (re-run Steps 4–6).

---

## Possible improvements

- **1024 calibration images** for fine-tuning: `python make_calib.py val2017 calib_nanodet_1024.npy --count 1024`, then re-run optimize and compile and compare detections.
- **Representative calibration images** from the actual camera and environment.
- **Fewer contexts / higher FPS:** add to `nanodet.alls`
  ```
  performance_param(compiler_optimization_level=max)
  ```
  The compiler then searches longer (much longer than 8 minutes) for a better allocation.
- **Accuracy check:** compare detections of the original ONNX (e.g. with `nanodet.py` on the PC) and the HEF on the same test images.
  **Done on the Pi (29.10.2026)**, same preprocessing and postprocessing for both: `bus.jpg` – bus 0.74 (ONNX, CPU) vs. 0.73 (HEF, Hailo), persons within ±0.01 (`bus.jpg` is installed with hailo-apps in `/usr/local/hailo/resources/images/`). Speed: 68.1 ms per image on the CPU (ONNX float32, OpenCV, 4 threads) vs. 14.5 ms on the Hailo – about 4.7× faster, with much lower CPU load.

---

## Sources

| Topic | Source |
|---|---|
| Model, ONNX files, reference pre/postprocessing (`nanodet.py`), license | https://huggingface.co/opencv/object_detection_nanodet |
| Original NanoDet project (training code, architecture) | https://github.com/RangiLyu/nanodet |
| COCO val2017 images (calibration) | https://cocodataset.org/#download |
| Hailo DFC User Guide 5.1.0 (parser, model script commands, optimization, compiler) | https://hailo.ai/developer-zone/documentation/ (login required, select version 5.1.0) |
| DFC wheel / HailoRT downloads | https://hailo.ai/developer-zone/software-downloads/ |
| Hailo Community Forum | https://community.hailo.ai/ |
| ONNX graph viewer | https://netron.app |

Everything else in this document (end-node selection, the NMS decision, log interpretation, the 4-context observation) comes from our own run and the tool output shown above.

**Tested with:** host: Dataflow Compiler 5.1.0 in Docker (Ubuntu 24.04, CUDA 12.5.1, cuDNN 9.10, GTX 1070); Raspberry Pi: kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1; 23.–29.10.2026.
