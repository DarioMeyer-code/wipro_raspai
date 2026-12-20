# Building a `.hef` from an External Model: NanoDet on Hailo-10H

This guide documents how we converted an object-detection model that is not part of the Hailo Model Zoo into a `.hef` file that runs on the Hailo-10H of our Raspberry Pi 5. For each step it gives the command, the reason for it, the problems we ran into and the source of the information.

Example model: NanoDet-Plus-m-1.5x (416×416) from the OpenCV Model Zoo on Hugging Face.

> **Prerequisite:** A working Hailo Dataflow Compiler (DFC) environment. We use our own Docker image `hailo-dfc:5.1.0` (Ubuntu 24.04, CUDA 12.5.1, cuDNN 9.10, DFC 5.1.0) with GPU support. See the [DFC setup README](../../setup/dfc/README.md) for how it was built.

---

## Table of Contents

- [2.1 Research](#21-research)
- [2.2 Our chosen model](#22-our-chosen-model)
- [2.3 Compile to `.hef`](#23-compile-to-hef)
- [2.4 Integration of the compiled `.hef`](#24-integration-of-the-compiled-hef)
- [Common questions](#common-questions)
- [Possible improvements](#possible-improvements)
- [Sources](#sources)

---

## 2.1 Research

We were looking for an object-detection model that Hailo does not support on the Hailo-10H. Our criteria (research 22.–23.10.2026):

- The model is not in the [Hailo Model Zoo v5.1.0](https://github.com/hailo-ai/hailo_model_zoo/blob/v5.1.0/docs/public_models/HAILO10H/HAILO10H_object_detection.rst), so there is no Hailo recipe (end nodes, model script, NMS configuration) to copy.
- It is a convolutional network, so that compiling without a Hailo recipe has a good chance to work. A community report describes transformer-based models failing on the Hailo-10H already at the parse step ([Hailo Community, 2026](https://community.hailo.ai/t/hailo-10h-on-rpi5-undocumented-api-findings-dfc-conversion-failures-with-transformer-based-models-swinv2-vit-convnext/18979)). Hailo itself ships transformer models such as DETR and ViT with recipes, partly with LayerNorm replaced (Hailo Model Zoo User Guide v5.1.0, changelog, pp. 5–8), and the DFC lists LayerNorm and attention layers for ONNX (DFC User Guide 5.1.0, p. 74).
- A float ONNX or TFLite file is available, and the license allows its use in this project.

| Candidate | Source | What it does | Assessment |
|---|---|---|---|
| NanoDet-Plus-m-1.5x | [OpenCV Zoo on Hugging Face](https://huggingface.co/opencv/object_detection_nanodet) (Apache-2.0), original project [RangiLyu/nanodet](https://github.com/RangiLyu/nanodet) | Detects the 80 COCO classes, small anchor-free CNN, input 416×416 | NanoDet-Plus is not in the Model Zoo v5.1.0. The Zoo only has three NanoDet variants with a RepVGG backbone (`nanodet_repvgg`, `nanodet_repvgg_a12`, `nanodet_repvgg_a1_640`). Float ONNX and reference pre- and post-processing (`nanodet.py`) are available. Same classes as the YOLO models, so results on the same test video are comparable. Also runs with OpenCV on the Pi CPU, which allows a CPU vs. Hailo comparison with the same model. Chosen |
| PicoDet-S "SpotPredator" | [JZVince/spotpredator-picodet](https://huggingface.co/JZVince/spotpredator-picodet) (Apache-2.0), based on Baidu [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection) | Detects predators (coyote, fox, bird of prey) to protect chickens, input 640×640 | Not in the Model Zoo, available as TFLite, so it would test the second input format of the DFC. Not chosen, because the training images are only partly public, which makes calibration harder, and the classes cannot be tested live in an office |
| YOLOX (original) | [Megvii YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache-2.0), ONNX export | Detects the 80 COCO classes | The Model Zoo only has modified variants (`yolox_tiny`, `yolox_s_leaky`, `yolox_s_wide_leaky`, `yolox_l_leaky`). Not chosen, because the officially supported models are already YOLO models and we wanted a model from a different family |
| RF-DETR Nano and other DETR-type detectors | [RF-DETR](https://rfdetr.roboflow.com/latest/) (Apache-2.0) | Transformer-based detectors | Not attempted. There is no Hailo recipe for these models, the community report above describes transformer models failing at the parse step, and the [Ultralytics Hailo export](https://docs.ultralytics.com/integrations/hailo) does not accept RT-DETR |

For every model in the Hailo Model Zoo, Hailo ships a recipe, a configuration with the end nodes, the model script (`.alls`) and the NMS settings used to compile it. A model with a recipe can be compiled by following it. We chose a model without one on purpose. The recipes of the RepVGG variants do not cover NanoDet-Plus, so we worked out the end nodes, the model script and the post-processing from the ONNX graph and the reference implementation (Steps 2 to 5). We had also planned a control run with a model that has a complete recipe (YOLO11n), to compare our toolchain with Hailo's. We left it out because NanoDet compiled and ran on the first attempt, with almost the same detections as the original ONNX model on the CPU (see [Possible improvements](#possible-improvements)).

## 2.2 Our chosen model

NanoDet-Plus-m-1.5x (416×416) from the OpenCV Zoo, because it detects the same 80 COCO classes as the supported YOLO models but has an architecture for which Hailo provides no recipe.

---

## 2.3 Compile to `.hef`

### Overview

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

Run all `hailo …` and `python …` commands below inside the container, in `/work`. Start the container on the host with:

```bash
docker run -it --rm --gpus all -v ~/hailo/work:/work hailo-dfc:5.1.0
```

`~/hailo/work` on the host is the same folder as `/work` in the container. Put all files (model, scripts, images) there. Anything outside `/work` is lost when the container exits (`--rm`).

### Versions

| Component | Version |
|---|---|
| Hailo Dataflow Compiler | 5.1.0 (in Docker, x86_64 host with GTX 1070) |
| HailoRT on the Pi | 5.1.1 |
| Target architecture | `hailo10h` |
| Model | `object_detection_nanodet_2022nov.onnx` (float32, ONNX opset 11) |

### Files in this folder

| File | Purpose |
|---|---|
| `inspect_onnx.py` | Prints inputs, outputs, operator counts and traces every output back to its last `Conv` node. Used to find the end nodes for the parser. |
| `make_calib.py` | Builds the calibration set (`.npy`) from a folder of images: letterbox to 416×416, BGR, raw 0–255 values. |
| `nanodet.alls` | Model script for `hailo optimize` (normalization + optimization level). |

The model (`.onnx`), the calibration data (`.npy`) and the intermediate `.har` files are not in this folder, because they are large or generated by the DFC. The compiled `nanodet.hef` is in [`../code/models/`](../code/models/).

Before Step 1, copy the three files to `~/hailo/work` on the host (`/work` in the container). Steps 2, 4 and 5 run them from there:

```bash
git clone https://github.com/DarioMeyer-code/wipro_raspai.git ~/wipro_raspai
cp ~/wipro_raspai/object-detection/build_hef/{inspect_onnx.py,make_calib.py,nanodet.alls} ~/hailo/work/
```

### Step 1: Download the model

```bash
cd ~/hailo/work
wget -O nanodet.onnx "https://huggingface.co/opencv/object_detection_nanodet/resolve/main/object_detection_nanodet_2022nov.onnx"
```

**Why this file:** The Hugging Face repository contains three ONNX files:

| File | Use it? |
|---|---|
| `object_detection_nanodet_2022nov.onnx` (float32, 3.8 MB) | Yes |
| `object_detection_nanodet_2022nov_int8.onnx` | No |
| `object_detection_nanodet_2022nov_int8bq.onnx` (block-quantized) | No |

The int8 variants are already quantized for OpenCV DNN. The Hailo DFC performs its own quantization and needs the float model as input.

What the reference implementation `nanodet.py` in the Hugging Face repository tells us:

| Property | Value | Relevance for Hailo |
|---|---|---|
| Input size | 416 × 416 | Calibration images and runtime input must have this size |
| Channel order | BGR (images are read with OpenCV) | Calibration images and runtime input must be BGR (confirmed on the Pi with `bus.jpg`, where the bus scored 0.73 with BGR and 0.65 with RGB on the letterboxed input, and 0.60 and 0.50 on a stretched input) |
| Normalization | mean `[103.53, 116.28, 123.675]`, std `[57.375, 57.12, 58.395]` | Moved onto the chip via the model script (Step 5) |
| Classes | 80 (COCO) | – |
| Box regression | Distribution (GFL), `reg_max = 7` → 4 × 8 = 32 values per position | Decoded on the Pi |
| License | Apache 2.0 | Allows use in this project |

### Step 2: Inspect the model

```bash
python inspect_onnx.py nanodet.onnx
```

**Why:** The parser needs to know where the network ends on the chip. Many detection models end with reshaping and activation layers that bring no benefit on the accelerator or are not supported there. We cut the graph right after the last convolutions and do the rest on the CPU. Hailo's Dataflow Compiler Studio (preview) suggests start and end nodes graphically (DFC User Guide 5.1.0, section 1.2.6, p. 5); we did not use it.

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

- There are three detection heads (2704 = 52², 676 = 26², 169 = 13², so strides 8, 16 and 32). `nanodet.py` also lists stride 64 but never uses it, because `zip()` stops at the shortest list.
- Each head is a single `Conv` with 112 channels, 80 class scores and 32 box values. After it come only `Split`, `Sigmoid`, `Reshape` and `Transpose`.
- The end nodes are therefore `Conv_292`, `Conv_309` and `Conv_326`.

> **Note:** For the box outputs the script shows `Split … [1, 80, …]` because it prints only the shape of the first output of `Split`. The box branch uses the second output (32 channels). For choosing the end nodes this makes no difference.

> **Tip:** [Netron](https://netron.app) shows the ONNX graph visually and is useful for a first look. For the parser you need the exact node names, which the script prints directly.

### Step 3: Parse (ONNX → HAR)

```bash
hailo parser onnx nanodet.onnx \
    --hw-arch hailo10h \
    --start-node-names input.1 \
    --end-node-names Conv_292 Conv_309 Conv_326 \
    --har-path nanodet.har
```

**Why:** The parser translates the ONNX graph into Hailo's internal representation (`.har`). The `--hw-arch` is stored in the HAR and does not need to be repeated in later steps.

**Watch out:**

- The parser asks: *"Would you like to add nms postprocess command to the model script? (y/n)"*. We answered `n`.
  - The DFC User Guide 5.1.0 lists NanoDet as compatible with the YOLOv8 NMS post-processing (section 5.1.5, p. 78). We did not try it. **Assumption:** the built-in NMS would not decode our heads correctly, because NanoDet-Plus puts box and class values in one 112-channel conv, uses `reg_max = 7`, and computes box centers as `x·stride + 0.5·(stride − 1)` instead of `(x + 0.5)·stride`.
  - The remaining post-processing works on small tensors and takes about 2.8 ms per frame on the Pi CPU (see [Postprocessing on the Pi](#postprocessing-on-the-pi)). Hailo's NMS post-processing (which runs on a CPU, not in the neural network core; DFC User Guide, p. 78) could be tried if this becomes a bottleneck.
- If the parser proposes its own end nodes, decline and use the three above.

**Result:** `nanodet.har`

### Step 4: Create the calibration set

#### Why the DFC needs images (no training)

The model keeps its trained weights from Hugging Face. The DFC uses the images for quantization only:

- The model computes in 32-bit floating point, the Hailo-10H here in 8-bit integers (`compression_level=0`, see Step 5).
- Weights are fixed and can be converted directly.
- Activations (the intermediate values in the network) depend on the input image. To choose the 8-bit range per layer, the DFC observes the values on real images. A range that is too wide loses detail, a range that is too narrow clips large values.
- No labels or bounding boxes are needed. The images are only passed through the network and measured.
- At optimization level 2 (with GPU), the DFC also runs quantization-aware fine-tuning. It adjusts the weights slightly so that the outputs of the 8-bit model match those of the original float model, which acts as the teacher. The model learns nothing new.

For this reason the calibration images should resemble what the model sees later.

#### Images

We used COCO val2017 (part of COCO, the dataset NanoDet was trained and evaluated on) as a general starting point:

```bash
cd ~/hailo/work            # on the host
wget http://images.cocodataset.org/zips/val2017.zip   # ~800 MB
unzip -q val2017.zip
```

For a real deployment, use images from the actual camera and scenes.

#### Build the `.npy`

Run `make_calib.py` inside the container (it is in `~/hailo/work` on the host, see [Files in this folder](#files-in-this-folder)):

```bash
python make_calib.py val2017 calib_nanodet.npy --count 512
```

What the script does, and why:

| Processing | Reason |
|---|---|
| Letterbox resize to 416×416 (keep aspect ratio, pad with 0) | Same geometry the model sees at runtime |
| Convert RGB to BGR | The model was trained on OpenCV (BGR) images |
| No normalization, values stay 0 to 255 | Normalization is added to the model in Step 5 |
| Layout NHWC, float32: `(N, 416, 416, 3)` | Format expected by `hailo optimize` |

With 512 images the file is about 1 GB.

> **Watch out:** The preprocessing here must match the preprocessing on the Pi (size, letterbox, BGR, raw values 0 to 255). Otherwise the measured ranges do not fit the real input.

### Step 5: Optimize / quantize

#### Model script `nanodet.alls`

```
normalization1 = normalization([103.53, 116.28, 123.675], [57.375, 57.12, 58.395])
model_optimization_flavor(optimization_level=2, compression_level=0)
```

- Line 1 adds the mean/std normalization from `nanodet.py` as the first layer on the chip. The values are in BGR order, as in the original model. The Pi then only resizes the raw camera image and sends uint8 data, without floating-point arithmetic on the CPU.
- Line 2 sets optimization level 2, which enables the fine-tuning described in Step 4 and requires a GPU. `compression_level=0` keeps all weights at 8 bit, because the model is small enough without compression (level 1, the default, would store part of the weights in 4 bit; DFC User Guide 5.1.0, p. 94).

#### Run

```bash
hailo optimize nanodet.har \
    --calib-set-path calib_nanodet.npy \
    --model-script nanodet.alls \
    --output-har-path nanodet_optimized.har
```

This took a few minutes on our GTX 1070.

#### Reading the log

| Log line | Meaning |
|---|---|
| `Using dataset with 64 entries for calibration` | The statistics collector uses 64 images by default. |
| `Quantization-Aware Fine-Tuning: Dataset didn't have enough data for dataset_size of 1024. Quantizing using calibration size of 512` | The DFC User Guide 5.1.0 says levels 2 and 4 require at least 1024 images (p. 84). With 512 the DFC only warned and ran the fine-tuning on 512 images. Without an explicit level it would have chosen level 1 (p. 94); we set level 2 in the model script. |
| `Starting Quantization-Aware Fine-Tuning … Epoch 1/4` | Fine-tuning is running, so the GPU is in use. Without a GPU this step does not run. |
| `Bias Correction skipped`, `Adaround skipped`, … | Other algorithms that this level does not use. |
| `Add Normalization Layer skipped` | Refers to an internal step. The normalization from our model script is in the model (checked below). |

**Bad sign (did not happen for us):** `Reducing optimization level to 0 … there's no available GPU`. In that case the GPU fix (`CUDA_VISIBLE_DEVICES=0`, see the [DFC setup README](../../setup/dfc/README.md)) is not active. Check it with `echo $CUDA_VISIBLE_DEVICES`. Without a GPU the DFC defaults to level 0 (DFC User Guide 5.1.0, p. 94).

#### Verify the normalization is in the model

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

Alternatively, `hailo visualizer nanodet_optimized.har --no-browser` creates an `.svg` of the graph, which you can open in a browser on the host.

**Result:** `nanodet_optimized.har`

### Step 6: Compile (HAR → HEF)

```bash
hailo compiler nanodet_optimized.har
```

**Why:** The compiler maps the quantized layers onto the clusters of the Hailo-10H and produces the binary `.hef`.

> **Expected error message:** Early in the log the compiler reports `[error] nanodet  Single Context Partition Failed` (`Resources presolve failed: lcus=(134/80)`). The model does not fit into a single context, so the compiler continues and splits it into several contexts (see the observation below). The compilation succeeded if the log ends with `Successful Compilation` and `Saved HEF`.

This took about 8 minutes on our machine. End of the log:

```
[info] nanodet Successful Partition and Allocation (duration: 8m 14s)
[info] nanodet Successful Compilation (duration: 8m 19s)
[info] Saved HEF to: /work/nanodet.hef
[info] Saved HAR to: /work/nanodet_compiled.har
```

**Observation:** The compiler split the model into 4 contexts (`nanodet_context_0` … `_3`), which every inference loads one after another. The Hailo-10H supports this, but it costs throughput. For a first version we accepted it (see [Possible improvements](#possible-improvements)).

> **Measured on the Pi (29.10.2026):** despite the 4 contexts, NanoDet needs 14.5 ms per image via Python (picamera2 `Hailo` class) and reaches 62 fps over the 900 frames of our test video A (resize and Hailo call only, without post-processing). This is faster than `yolov11n` from the Hailo Model Zoo (16.6 ms, 51 fps) and enough for the 30 fps of the camera.

**Result:** `nanodet.hef` (the file for the Pi). `nanodet_compiled.har` is not needed on the Pi.

---

## 2.4 Integration of the compiled `.hef`

### Step 7: Test on the Raspberry Pi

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
- `run2`: throughput benchmark with random input sent over PCIe, prints FPS (HailoRT User Guide 5.1.0, p. 103).

> **Note (Hailo-10H):** The older `hailortcli run nanodet.hef` fails with *"The "run" command is not supported for this device type! Use "run2" instead."* (HailoRT 5.1.1, tested 23.10.2026). The HailoRT User Guide 5.1.0 lists `run` for the Hailo-15 only and `run2` for the Hailo-10H in `full_async` mode only (p. 103).

**Output on our Pi (23.10.2026, HailoRT 5.1.1, HEF at that time in `~/objectDetectionExternalModels/`):**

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

- The HEF compiled with DFC 5.1.0 loads and runs on HailoRT 5.1.1, with the expected inputs and outputs.
- 344 fps is the throughput of `run2` with random input and several frames in flight, not the speed of our Python loop (for comparison, `yolov11n` from the Hailo Model Zoo reached 221 to 228 fps with the same command over several runs, 27.11.2026). Our Python loop, which processes one image at a time, needs 14.5 ms per image (see Step 6 note).

### Postprocessing on the Pi

Because we cut the graph after the three `Conv` layers, the Pi receives per head a tensor of shape `H × W × 112` and must reproduce what the removed ONNX nodes and `nanodet.py` did:

1. **Preprocess:** read frame (BGR), letterbox to 416×416, send as uint8. (Normalization happens on the chip.)
2. **Split channels:** `[:80]` = class logits, `[80:]` = 32 box values.
3. **Sigmoid** on the class logits (was `Sigmoid_294/311/328` in ONNX).
4. **Box decoding (GFL):** reshape the 32 values to 4 × 8, softmax over the 8 bins, take the expected value with `[0..7]`, multiply by the stride → distances left/top/right/bottom.
5. **Anchor centers:** `cx = x·stride + 0.5·(stride − 1)`, `cy = y·stride + 0.5·(stride − 1)` for strides 8, 16, 32.
6. **Boxes:** `x1 = cx − l`, `y1 = cy − t`, `x2 = cx + r`, `y2 = cy + b`, then clip to 416.
7. **NMS** (e.g. `cv2.dnn.NMSBoxes`, score threshold 0.35, IoU 0.6 as in `nanodet.py`).
8. Undo the letterbox to map boxes back to the original image.

Steps 2–7 correspond to `post_process()` in `nanodet.py` and can largely be reused.

**Status (29.10.2026):** implemented and tested on the Pi. The post-processing above is implemented in our object-detection scripts (`nanodet_preprocess()` and `nanodet_decode()` in [`../code/postprocessing.py`](../code/postprocessing.py), used by `nanodet_check.py`, the video benchmark and the live browser stream). It takes about 2.8 ms per frame on the Pi CPU, plus about 1 ms for the letterbox. On `bus.jpg` it finds the bus (0.73) and three persons with correctly placed boxes.

> **Watch out:** HailoRT returns outputs in NHWC order (`H, W, C`), while the ONNX model used NCHW. Also check whether the output is returned quantized (uint8) or already dequantized (float32) and dequantize if needed.
>
> **Checked on the Pi:** the outputs arrive as NHWC (`52×52×112` etc.). With the picamera2 `Hailo` class (default output type FLOAT32), HailoRT already dequantizes them, so no manual dequantization is needed.

---

## Common questions

**Are we training the model?**
No. The trained weights from Hugging Face stay as they are. The calibration images only serve to choose the 8-bit value ranges and to reduce the quantization error against the original model (see Step 4).

**Why the float ONNX and not the int8 one?**
The DFC quantizes for the Hailo hardware itself and needs float input.

**Where do the scripts go, in Docker or on the host?**
On the host in `~/hailo/work`. The folder is mounted as `/work` in the container. Run the scripts in the container.

**Why say `n` to the NMS question?**
See Step 3: the DFC lists NanoDet as compatible with its YOLOv8 NMS, but we did not test it with our head layout and kept our own post-processing, which we could check against the ONNX reference.

**512 or 1024 calibration images?**
512 worked, although the DFC User Guide 5.1.0 asks for at least 1024 images at level 2 (p. 84). The DFC only warned and used 512 for fine-tuning. 1024 images would follow the documentation and may improve accuracy slightly. To try it, repeat Steps 4 to 6.

---

## Possible improvements

- 1024 calibration images for fine-tuning: run `python make_calib.py val2017 calib_nanodet_1024.npy --count 1024`, then optimize and compile again and compare the detections.
- Calibration images from the actual camera and environment.
- Fewer contexts and higher fps: add to `nanodet.alls`
  ```
  performance_param(compiler_optimization_level=max)
  ```
  The compiler then tries to fit the model in one context with the highest performance and searches longer than the 8 minutes above (DFC User Guide 5.1.0, p. 141).
- Accuracy check: compare the detections of the original ONNX model (e.g. with `nanodet.py` on the PC) and of the HEF on the same test images.
  Done on the Pi (29.10.2026) with the same pre- and post-processing for both. On `bus.jpg` the bus scored 0.74 (ONNX, CPU) and 0.73 (HEF, Hailo-10H), the persons differed by 0.01 at most (`bus.jpg` is installed with hailo-apps in `/usr/local/hailo/resources/images/`). One call took 68.1 ms on the CPU (ONNX float32, OpenCV, 4 threads) and 14.5 ms on the Hailo-10H, about 4.7 times faster, with a lower CPU load (see [README 3.2](../README.md#external-model-nanodet-cpu-vs-hailo)).

---

## Sources

| Topic | Source |
|---|---|
| Model, ONNX files, reference pre/postprocessing (`nanodet.py`), license | https://huggingface.co/opencv/object_detection_nanodet |
| Original NanoDet project (training code, architecture) | https://github.com/RangiLyu/nanodet |
| COCO val2017 images (calibration) | https://cocodataset.org/#download |
| Hailo DFC User Guide 5.1.0 (parser, model script commands, optimization, compiler; NMS p. 78, supported ONNX layers p. 74) | https://hailo.ai/developer-zone/documentation/ (login required, select version 5.1.0) |
| Hailo Model Zoo User Guide v5.1.0 (changelog with transformer models) | https://hailo.ai/developer-zone/documentation/ (login required, select version 5.1.0) |
| DFC wheel / HailoRT downloads | https://hailo.ai/developer-zone/software-downloads/ |
| Hailo Community Forum | https://community.hailo.ai/ |
| ONNX graph viewer | https://netron.app |

Everything else in this document (end-node selection, the NMS decision, log interpretation, the 4-context observation) comes from our own run and the tool output shown above.

**Tested with:** host: Dataflow Compiler 5.1.0 in Docker (Ubuntu 24.04, CUDA 12.5.1, cuDNN 9.10, GTX 1070). Raspberry Pi: kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1. Dates: 23.–29.10.2026. `nanodet_check.py` retested with kernel 6.18.65+rpt-rpi-2712 on 06.12.2026 (bus.jpg: median 14.94 ms, same detections). Steps 1 to 7 repeated on 20.12.2026 with a rebuilt Docker image (reproduction test): same `parse-hef` output, `run2` 344.68 fps, kernel 6.18.65+rpt-rpi-2712, HailoRT 5.1.1.
