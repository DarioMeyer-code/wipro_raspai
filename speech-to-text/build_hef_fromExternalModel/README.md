# Speech-to-text: integration of unsupported models (chapter 2)

This folder holds chapter 2 of the [speech-to-text README](../README.md). It documents whether a speech recognition model that Hailo has **not** prepared, neither the architecture nor the weights, can be compiled for the Hailo-10H with our setup (HailoRT 5.1.1, DFC 5.1.0). Problems are explained in detail in [chapter 4 of the capability README](../README.md#4-troubleshooting-for-chapters-1-and-2).

**Status (24.11.2026): parsing works, compiling the whole model fails.** The German QuartzNet 15x5 parses after converting its 1D convolutions to 2D. The compile test with random calibration data found no partition into contexts: the first run was stopped after about 5 hours, the second run crashed with an internal compiler error after about 12 hours of partition search ([T-STT-03](../README.md#t-stt-03-compiler-finds-no-partition-into-contexts-and-crashes)).

> **Prerequisite:** the DFC Docker environment from [setup_dataflow_compiler_external_models](../../setup_dataflow_compiler_external_models/README.md) (`hailo-dfc:5.1.0`).

| File | Purpose |
|---|---|
| [`to_conv2d.py`](to_conv2d.py) | Rewrites the 1D QuartzNet ONNX into an equivalent 2D model the parser accepts, removes `Transpose` and `LogSoftmax` after the last Conv, and checks the result against the original with ONNX Runtime |

Model files and logs are not committed. They stay in `~/hailo/work/quartznet_de/` on the PC.

---

## 2.1 Research

There are four ways to bring a model onto the Hailo-10H. Only the first two apply to speech-to-text:

| Way | Documentation | Speech-to-text |
|---|---|---|
| 1 Dataflow Compiler directly (any ONNX/TFLite model) | DFC User Guide 5.1.0, [Hailo Developer Zone](https://hailo.ai/developer-zone/documentation/) (login). The Hailo Model Zoo states: "If you wish to use your custom model, use the Dataflow Compiler directly" ([GETTING_STARTED.rst](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/GETTING_STARTED.rst)) | Possible for models whose layers the DFC supports; no recipe |
| 2 Model-specific recipe [hailocs/hailo-whisper](https://github.com/hailocs/hailo-whisper) | [docs/Conversion.md](https://github.com/hailocs/hailo-whisper/blob/main/docs/Conversion.md) | Whisper tiny/base only, also with fine-tuned weights of the same architecture (shown by a community user, not documented by Hailo) |
| 3 Hailo Model Zoo retraining (`hailomz`) | [RETRAIN_ON_CUSTOM_DATASET.rst](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/RETRAIN_ON_CUSTOM_DATASET.rst) | No speech models in the list |
| 4 Gen-AI format (`Speech2Text`, hailo-ollama) | No public guide for own models | Not usable |

Candidates we looked at:

| Model | Way | Assessment |
|---|---|---|
| **QuartzNet 15x5, German** (NVIDIA NeMo, ONNX export [OpenVoiceOS/stt_de_quartznet15x5_onnx](https://huggingface.co/OpenVoiceOS/stt_de_quartznet15x5_onnx), CC-BY-4.0) | 1 | Chosen, see 2.2 |
| Whisper-Tiny German ([primeline/whisper-tiny-german-1224](https://huggingface.co/primeline/whisper-tiny-german-1224), Apache-2.0) | 2 | Feasible with the recipe; Hailo knows the architecture, only the weights are new |
| Whisper-Small, distil-whisper | 1 | Compile failures reported in the Hailo Community, no fix posted |
| Conformer, Parakeet (German) | 1 | 120 to 600 M parameters, attention, no recipe |

## 2.2 Our chosen model

QuartzNet 15x5 German, because it is a model whose architecture Hailo has not prepared, it is small (18.9 M parameters, NVIDIA), consists of convolutions only and needs no decoder loop (CTC output, decoded on the CPU).

NVIDIA reports a word error rate of 11.78 % on the Mozilla Common Voice (MCV) German dev set ([NGC model card](https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/stt_de_quartznet15x5)). This is the vendor's figure, not our measurement.

## 2.3 Compile to `.hef`

### Step 1: Download the model

On the PC, outside the container:

```bash
mkdir -p ~/hailo/work/quartznet_de && cd ~/hailo/work/quartznet_de
BASE=https://huggingface.co/OpenVoiceOS/stt_de_quartznet15x5_onnx/resolve/main
wget $BASE/model.onnx $BASE/vocab.txt $BASE/config.json
```

`model.onnx` has 76 MB. `config.json` lists `features_size: 64` and `subsampling_factor: 2`. `vocab.txt` holds the characters, one per line (`▁` is the space).

### Step 2: Inspect the model

In the container (`docker run -it --rm --gpus all -v ~/hailo/work:/work hailo-dfc:5.1.0`) we printed inputs, outputs, operators and the attributes of every Conv with a short Python script based on `onnx`. Result:

| Property | Value |
|---|---|
| Opset | 17 |
| Input `audio_signal` | `[batch, 64, time]`, batch and time dynamic. 64 mel bands per 10 ms frame |
| Output `logprobs` | `[batch, time / 2, 32]`, 32 classes (characters and CTC blank) |
| Operators | 171 `Conv`, 78 `Relu`, 15 `Add`, 1 `Transpose`, 1 `LogSoftmax` |
| Conv layers | 94 with kernel 1; 77 depthwise (groups = channels) with kernels 33, 39, 51, 63, 75 and 87; one with stride 2, one with dilation 2 |

Batch normalisation and dropout are already folded into the convolutions by the export.

### Step 3: Fix the input length and parse (failed)

The parser needs fixed shapes. We set batch 1 and 1000 frames (10 s, the same window as Whisper on the Hailo-10H), checked the model with ONNX Runtime (output `(1, 500, 32)`) and saved it as `quartznet_de_10s.onnx`. Parsing up to the last Conv:

```bash
hailo parser onnx quartznet_de_10s.onnx --hw-arch hailo10h \
  --end-node-names /decoder_layers/decoder_layers.0/Conv --har-path quartznet_de.har
```

The parser stops at the first convolution because it reads the 3D input with the time axis as channels: [T-STT-02](../README.md#t-stt-02-parser-invalid-kernel-shape-for-base-dw-layer-on-1d-convolutions).

### Step 4: Convert 1D to 2D and parse (successful)

[`to_conv2d.py`](to_conv2d.py) turns the input `[1, 64, 1000]` into `[1, 64, 1, 1000]` and every Conv1d with kernel *k* into a Conv2d with kernel 1 × *k*; the weights only get an extra axis. `Transpose` and `LogSoftmax` are removed; the Pi does them on the CPU. The same principle is used by hailo-whisper for the 1D convolutions of Whisper.

```bash
python3 to_conv2d.py quartznet_de_10s.onnx quartznet_de_10s_2d.onnx
```

```
converted 171 Conv layers, removed after last Conv: ['Transpose', 'LogSoftmax']
input  audio_signal: [1, 64, 1, 1000]
output /decoder_layers/decoder_layers.0/Conv_output_0: [1, 32, 1, 500]
max abs difference to original: 1.91e-05
same best character per time step: 100.0 %
```

The last two lines compare both models on the same random input: the converted model computes the same result. Then:

```bash
hailo parser onnx quartznet_de_10s_2d.onnx --hw-arch hailo10h --har-path quartznet_de.har
```

```
[info] Start nodes mapped from original model: 'audio_signal': 'quartznet_de_10s_2d/input_layer1'.
[info] End nodes mapped from original model: '/decoder_layers/decoder_layers.0/Conv'.
[info] Saved HAR to: /work/quartznet_de/quartznet_de.har
```

All convolutions are accepted, including the depthwise kernels of width 33 to 87.

### Step 5: Quick compile test with random calibration data (failed)

Before preparing real calibration data (mel spectrograms computed exactly like NeMo, from German speech), we tested whether the model compiles at all. Random calibration data is enough for that; the resulting `.hef` would not recognise speech.

```bash
echo "model_optimization_flavor(optimization_level=0, compression_level=0)" > quick.alls
hailo optimize quartznet_de.har --use-random-calib-set --model-script quick.alls \
  --output-har-path quartznet_de_random_opt.har
hailo compiler quartznet_de_random_opt.har
```

| Phase | Duration | Log |
|---|---|---|
| Optimize (64 random entries) | about 6 min | `Using dataset with 64 entries for calibration`, finished |
| Compiler: pre-partition | 21 min | `Successful Pre Partition (duration: 21m 1s)` |
| Compiler: single context | – | `Resources presolve failed: lcus=(357/80)`, so the compiler switches to `Multi-context flow` |
| Compiler: partition into contexts | stopped after about 5 h | `Finding the best partition to contexts...`, no further output; CPU about 450 % and 7.2 GiB RAM in the container |

We repeated the compiler step with the same `quartznet_de_random_opt.har` on a machine that can run day and night (Intel Core i5-9500T, 6 cores, 11.7 GiB RAM for the container, same Docker image):

| Phase | Duration | Log |
|---|---|---|
| Compiler: pre-partition | 23 min | `Successful Pre Partition (duration: 22m 54s)` |
| Compiler: single context | – | `Resources presolve failed: lcus=(357/80)`, same as on the first machine |
| Compiler: partition into contexts | about 12 h 15 min, then crash (23.11.2026, 23:07 to 24.11.2026, 11:22) | `Finding the best partition to contexts...`; after 9 h `docker stats` showed about 100 % CPU and 6.5 GiB RAM |
| Result | 12 h 38 min in total, exit code 1, no `.hef` | `BackendAllocatorException: Compilation failed with unexpected crash`; not out of memory (`docker inspect`: `OOMKilled` false) |

Details and options: [T-STT-03](../README.md#t-stt-03-compiler-finds-no-partition-into-contexts-and-crashes).

**Tested with:** DFC 5.1.0 in `hailo-dfc:5.1.0` (Ubuntu 24.04, Python 3.12, CUDA 12.5.1). Parsing, optimization and the first compile run on a Garuda Linux host (i7-4790, 31 GB RAM, GTX 1070), 22.11.2026; second compile run on an Intel Core i5-9500T (6 cores, 11.7 GiB RAM), 23./24.11.2026.

### Next steps (TODO)

- Compile only the first blocks of the model (`--end-node-names`) to see whether the wide depthwise kernels fit on the chip and how the compile time grows with the model size.
- If parts compile: split the model into several parts, compile each part to its own `.hef` and run them one after another on the Pi (**assumption**: this avoids the partition search that crashes).
- Shorter window (for example 5 s instead of 10 s) and compare.
- Read the DFC User Guide 5.1.0 on context partitioning and compiler options.
- Report the crash in the Hailo Community.
- Then: preprocessing (64 mel bands as in NeMo) and CTC decoding, test on the CPU with a German recording, real calibration data.

## 2.4 Integration of the compiled `.hef`

Not reached yet.
