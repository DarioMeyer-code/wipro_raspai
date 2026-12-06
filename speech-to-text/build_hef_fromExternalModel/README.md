# Building a `.hef` from an External Model: QuartzNet 15x5 German on Hailo-10H

This folder holds chapter 2 of the [speech-to-text README](../README.md). It documents whether a speech recognition model that Hailo has **not** prepared, neither the architecture nor the weights, can be compiled for the Hailo-10H with our setup (HailoRT 5.1.1, DFC 5.1.0). Problems are explained in detail in [chapter 4 of the capability README](../README.md#4-troubleshooting-for-chapters-1-and-2).

**Status (26.11.2026): not reached.** The German QuartzNet 15x5 cannot be compiled completely for the Hailo-10H with DFC 5.1.0.

- The whole model is too large; the compiler crashes ([why](#why-the-compiler-fails), [T-STT-02](../README.md#t-stt-02-compiler-finds-no-partition-into-contexts-and-crashes)).
- Cut into parts, blocks 1 to 12 and the output stage compile: 138 of 171 convolutions.
- Blocks 13 to 15 (512 channels, depthwise kernel 75) crash the compiler even one by one. A single layer with kernel 75 compiles on its own (step 13), so the cause lies in the combination within a block.
- On the CPU, the model and our preprocessing recognize German, and the parts in a row give exactly the same result as the whole model.
- Our goal was the complete model on the Hailo, so we stop here ([why we stop here](#why-we-stop-here)). Running blocks 13 to 15 on the CPU of the Pi would be a possible way around, which we do not pursue.

> **Prerequisite:** the DFC Docker environment from [setup_dataflow_compiler_external_models](../../setup_dataflow_compiler_external_models/README.md) (`hailo-dfc:5.1.0`).

| File | Purpose |
|---|---|
| [`to_conv2d.py`](to_conv2d.py) | Rewrites the 1D QuartzNet ONNX into an equivalent 2D model the parser accepts and checks it against the original (step 4); for parsing alone, the parser option `--input-format` does the same (step 4) |
| [`quartznet_cpu.py`](quartznet_cpu.py) | Preprocessing (64 mel bands as in NeMo, NumPy only), [CTC](https://www.cs.toronto.edu/~graves/icml_2006.pdf) decoding and a CPU test of the ONNX models with a WAV file (step 7) |
| [`split_parts.py`](split_parts.py) | Cuts the 10 s 2D model into parts, writes the calibration data for each part and checks the parts against the whole model (steps 8, 11 and 12) |
| [`make_mini_tests.py`](make_mini_tests.py) | Small test models (single layers with the shapes of QuartzNet) to find the layer that crashes the compiler (step 13) |

Model files, calibration data and logs are not committed. They stay in `~/hailo/work/quartznet_de/` on the PC.

---

## Table of Contents

- [2.1 Research](#21-research)
- [2.2 Our chosen model](#22-our-chosen-model)
- [2.3 Compile to `.hef`](#23-compile-to-hef)
- [2.4 Integration of the compiled `.hef`](#24-integration-of-the-compiled-hef)
- [Possible improvements](#possible-improvements)
- [Sources](#sources)

---

## 2.1 Research

There are four ways to bring a model onto the Hailo-10H. Only the first two apply to speech-to-text:

| Way | Documentation | Speech-to-text |
|---|---|---|
| 1 Dataflow Compiler directly (any ONNX/TFLite model) | DFC User Guide 5.1.0, [Hailo Developer Zone](https://hailo.ai/developer-zone/documentation/) (login). The Hailo Model Zoo states: "If you wish to use your custom model, use the Dataflow Compiler directly" ([GETTING_STARTED.rst](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/GETTING_STARTED.rst); same sentence in the Model Zoo User Guide v5.1.0, pp. 16, 21) | Possible for models whose layers the DFC supports; no recipe |
| 2 Model-specific recipe [hailocs/hailo-whisper](https://github.com/hailocs/hailo-whisper) | [docs/Conversion.md](https://github.com/hailocs/hailo-whisper/blob/main/docs/Conversion.md) | Whisper tiny/base only, also with fine-tuned weights of the same architecture (shown by a community user, not documented by Hailo) |
| 3 Hailo Model Zoo retraining (`hailomz`) | [RETRAIN_ON_CUSTOM_DATASET.rst](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/RETRAIN_ON_CUSTOM_DATASET.rst) | No speech models in the list (also in the Model Zoo User Guide v5.1.0, p. 67) |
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

We used two machines with the same Docker image `hailo-dfc:5.1.0`:

| Machine | Used for |
|---|---|
| PC with GPU: Intel Core i7-4790, 31 GB RAM, NVIDIA GTX 1070 | Parsing, optimizing (needs the GPU), CPU tests |
| Always-on machine: Intel Core i5-9500T, 6 cores, 11.7 GiB RAM for the container, no GPU | Long compile runs (the compiler needs no GPU) |

### Step 1: Download the model

On the PC, outside the container:

```bash
mkdir -p ~/hailo/work/quartznet_de && cd ~/hailo/work/quartznet_de
BASE=https://huggingface.co/OpenVoiceOS/stt_de_quartznet15x5_onnx/resolve/main
wget $BASE/model.onnx $BASE/vocab.txt $BASE/config.json
```

`model.onnx` has 76 MB. `config.json` lists `features_size: 64` and `subsampling_factor: 2`. `vocab.txt` holds the output characters, one per line (`▁` is the space).

### Step 2: Inspect the model

In the container (`docker run -it --rm --gpus all -v ~/hailo/work:/work hailo-dfc:5.1.0`) we printed inputs, outputs, operators and the attributes of every Conv with a short Python script based on `onnx`:

| Property | Value |
|---|---|
| Opset | 17 |
| Input `audio_signal` | `[batch, 64, time]`, batch and time dynamic: 64 mel bands per 10 ms frame |
| Output `logprobs` | `[batch, time / 2, 32]`: 32 classes (characters and CTC blank) |
| Operators | 171 `Conv`, 78 `Relu`, 15 `Add`, 1 `Transpose`, 1 `LogSoftmax` |
| Conv layers | 94 with kernel 1; 77 depthwise (groups = channels) with kernels 33, 39, 51, 63, 75 and 87; one with stride 2, one with dilation 2 |

The model is a chain of 15 residual blocks between an input and an output stage. Batch normalization and dropout are already folded into the convolutions by the export.

### Step 3: Fix the input length and parse (failed)

The parser needs fixed shapes. We set batch 1 and 1000 frames (10 s, the same window as Whisper on the Hailo-10H) and saved the model as `quartznet_de_10s.onnx`. Parsing it stops at the first convolution, because the parser reads the time axis of the 3D input as channels: [T-STT-01](../README.md#t-stt-01-parser-rejects-the-1d-convolutions).

### Step 4: Convert 1D to 2D and parse (successful)

[`to_conv2d.py`](to_conv2d.py) turns the input `[1, 64, 1000]` into an "image" of height 1, `[1, 64, 1, 1000]`, and every Conv1d with kernel *k* into a Conv2d with kernel 1 × *k*; the weights only get an extra axis. `Transpose` and `LogSoftmax` at the end are removed; the Pi does them on the CPU. hailo-whisper uses the same principle for the 1D convolutions of Whisper.

```bash
python3 to_conv2d.py quartznet_de_10s.onnx quartznet_de_10s_2d.onnx
hailo parser onnx quartznet_de_10s_2d.onnx --hw-arch hailo10h --har-path quartznet_de.har
```

The script compares both models on the same random input (`max abs difference to original: 1.91e-05`, `same best character per time step: 100.0 %`), so the conversion does not change the result. The parser then accepts all 171 convolutions, including the depthwise kernels of width 33 to 87 (`Saved HAR to: /work/quartznet_de/quartznet_de.har`).

Official alternative: the parser option `--input-format BCW` parses the unchanged 1D model without `to_conv2d.py` ([T-STT-01](../README.md#t-stt-01-parser-rejects-the-1d-convolutions), tested 06.12.2026). We compared both HAR files layer by layer: all 171 convolutions have the same type, kernel size and output shape. The only difference is that the option keeps the final `LogSoftmax` (5 extra layers). **Assumption:** the compiler therefore behaves as in steps 5 to 13, so we did not repeat them with this model. For a new 1D model, try `--input-format` first; the conversion script is only needed if the option does not work.

### Step 5: Compile the whole model (failed)

To see whether the model compiles at all before preparing real calibration data, we optimized it with random calibration data (`--use-random-calib-set`, optimization level 0) and compiled it. Such a `.hef` would not recognize speech, but it shows whether the compiler gets through.

```bash
echo "model_optimization_flavor(optimization_level=0, compression_level=0)" > quick.alls
hailo optimize quartznet_de.har --use-random-calib-set --model-script quick.alls \
  --output-har-path quartznet_de_random_opt.har
hailo compiler quartznet_de_random_opt.har
```

| Run | Machine | Result |
|---|---|---|
| 1 (22.11.2026) | PC with GPU | Still searching a partition into contexts after about 5 h, stopped by us |
| 2 (23./24.11.2026) | Always-on machine | Compiler crash after 12 h 38 min, no `.hef` |

What happened and why: [Why the compiler fails](#why-the-compiler-fails). The log lines: [T-STT-02](../README.md#t-stt-02-compiler-finds-no-partition-into-contexts-and-crashes).

### Step 6: Compile only the first three blocks (successful)

To find out whether a smaller piece compiles, and whether the wide depthwise kernels fit on the chip at all, we compiled only the beginning of the model: the input stage and residual blocks 1 to 3. Every block ends with an `Add` (the residual connection) and no connection crosses a block boundary, so the end of a block is a clean place to cut.

```bash
END=$(python3 -c "import onnx; m=onnx.load('quartznet_de_10s_2d.onnx'); print([n.name for n in m.graph.node if n.op_type=='Add'][2])")
hailo parser onnx quartznet_de_10s_2d.onnx --hw-arch hailo10h --end-node-names "$END" --har-path part_b3.har
hailo optimize part_b3.har --use-random-calib-set --model-script quick.alls --output-har-path part_b3_random_opt.har
time hailo compiler part_b3_random_opt.har
```

The part compiled in 1 h 35 min (`real 94m40s`) into 8 contexts (3.4 MiB). Compute was used to about 30 % per context, while the control resources of single clusters reached 100 %. So the wide kernels fit; **assumption:** the number of layers limits a context, not the amount of computation.

On the Pi (HailoRT 5.1.1), tested the same way as NanoDet ([object detection, step 7](../../object-detection/build_hef_fromExternalModel/README.md#step-7-test-on-the-raspberry-pi)):

```
$ hailortcli parse-hef ~/speechToTextExternalModels/part_b3_random.hef
Network group name: quartznet_de_10s_2d, Multi Context - Number of contexts: 8
            Input  quartznet_de_10s_2d/input_layer1 UINT8, NHWC(1x1000x64)
            Output quartznet_de_10s_2d/conv19 UINT8, NHWC(1x500x256)
$ hailortcli run2 -t 10 set-net ~/speechToTextExternalModels/part_b3_random.hef
quartznet_de_10s_2d: fps: 55.85
```

The part processes about 56 windows of 10 s per second, about 18 ms per window. `run2` measures throughput with random input; it does not recognize speech.

### Why the compiler fails

**How the compiler places a model.** The Hailo-10H has a fixed amount of resources; the compile log reports them per cluster as control, compute and memory utilization. The compiler first tries to place the whole network at once ("single context"). If it does not fit, it splits the network into several contexts that the chip loads one after another, and searches for a good split ("Finding the best partition to contexts").

**How we noticed that the model is too large.** The log says it directly when the single-context attempt fails:

- Whole model: `Resources presolve failed: lcus=(357/80)`. The model needs 357 units of one resource (LCUs, Layer Controller Units, which control the layers; DFC User Guide 5.1.0, p. 163) where 80 are available, about 4.5 times as many.
- Blocks 13 to 15 with the output stage (step 10): `SCs: 238/180`, `LCUs: 91/60`, `L3 ios: 1357/480`. Several resources are exceeded (SCs: sub-clusters for computing; L3: cluster memory; DFC User Guide 5.1.0, p. 163), `L3 ios` almost three times. **Assumption:** `L3 ios` is the memory for intermediate results; the DFC User Guide does not define the term.
- The DFC supports depthwise kernels of any size, but lists optimized parameters only up to 9×9 (DFC User Guide 5.1.0, p. 146); QuartzNet uses 1×33 to 1×87.

**What then went wrong.** For these pieces the search for a split did not end with a result: after 5 h (stopped by us), after 12 h and after about 5 h the compiler crashed with a failed internal check (an assertion). This is a crash of the compiler itself, not a setting on our side and not a lack of memory ([T-STT-02](../README.md#t-stt-02-compiler-finds-no-partition-into-contexts-and-crashes)).

**What worked, and what not.** Pieces of three residual blocks with kernels 33 to 63 compiled in 1.5 to 5 hours each, and so did the output stage with kernel 87. So we cut the model ourselves into parts small enough for the compiler. This worked for 138 of 171 convolutions. The blocks with kernel 75 crash even one by one, already in the single-context attempt (step 12), so for them the size of the piece is not the cause. **Assumption:** a specific combination in these blocks (512 channels, depthwise kernel 75, five layers in a row) triggers the error. Step 13 rules out the kernel width alone: a single layer with kernel 75 compiles.

### Step 7: Test the model on the CPU (successful)

Compiling all parts takes a night. Before that we checked on the CPU that the model recognizes German and that our preprocessing matches the one the model was trained with; if not, compiling would not help.

The model expects 64 mel bands per 10 ms, computed as in NVIDIA NeMo. [`quartznet_cpu.py`](quartznet_cpu.py) does this with NumPy only, so the same code can run on the Pi. Compared with `FilterbankFeatures` from NeMo 3.0.0 on test signals of 7.7 s, 9 s and 10 s, the maximum difference is 5e-5. The settings (20 ms Hann window, 10 ms hop, FFT size 512, Slaney mel filters, per-feature normalization) are the QuartzNet defaults in NeMo; the result below confirms them.

```bash
python3 quartznet_cpu.py test_de.wav --reference "Hallo, ich heisse Fabio und wohne in Rothenburg."
```

| | Text |
|---|---|
| Reference | Hallo, ich heisse Fabio und wohne in Rothenburg. |
| Original `model.onnx` | hallo ich heiße fadio und ich wohne in rotenburg |
| 10 s 2D model | hallo ich heiße fadio und ich wohne in rotenburg |
| Whisper-Base on the Hailo-10H, for comparison ([capability README, step 5](../README.md#13-setup-example-with-one-model)) | Hallo, ich heiße Fabio und ich wohne in Rotenburg. |

The model recognizes German, and the 10 s 2D model gives the same text as the original. QuartzNet writes lower case without punctuation; its vocabulary has 32 entries. Both models insert "ich"; the reference sentence was written before the recording, so this may be a wrong reference rather than an error. One sentence is not a comparison; that follows in step 12.

### Step 8: Cut the model into parts and create calibration data

[`split_parts.py`](split_parts.py) cuts the 2D model after the end of blocks 3, 6, 9 and 12 into 5 parts. It cuts after the ReLU that follows each residual `Add`, so the values passed between the parts are never negative and the 8-bit range of the part inputs is not spent on negative values (**assumption**: better quantization).

Each part needs its own calibration data: part 1 gets mel features, part 2 the output of part 1, and so on. The script cuts German speech into 10 s windows, runs the whole model on the CPU and stores the input of every part. Speech: five chapters of [LibriVox, Sammlung kurzer deutscher Prosa 060](https://archive.org/details/sammlung_kurzer_deutscher_prosa_060_2311_librivox) (public domain, read by several people), converted on the host with `ffmpeg -i in.mp3 -ar 16000 -ac 1 -c:a pcm_s16le out.wav` (the container has no `ffmpeg`). At most 150 windows per file, so that the longest chapter (one reader, about 33 min) does not dominate.

```bash
python3 split_parts.py --calib-dir calib_wav --test test_de.wav
```

| Result | Value |
|---|---|
| Parts | 35, 33, 33, 33 and 37 Conv = 171 |
| Calibration windows | 352 from 5 files |
| Calibration data | `calib_part1.npy` `(352, 1, 1000, 64)`, the others `(352, 1, 500, 256)` or `(352, 1, 500, 512)`, 1.2 GB in total |
| Check with `test_de.wav` | parts in a row vs. whole model: maximum difference 0; same text |

### Step 9: Optimize the parts (PC with GPU)

This time with real calibration data and optimization level 2: after the 8-bit quantization the DFC fine-tunes the part briefly so it loses as little accuracy as possible (needs the GPU; same setting as for NanoDet). The DFC User Guide 5.1.0 asks for at least 1024 samples at level 2 (p. 84); we had 352 windows.

```bash
echo "model_optimization_flavor(optimization_level=2, compression_level=0)" > parts/opt.alls
for k in 1 2 3 4 5; do
  hailo parser onnx parts/part$k.onnx --hw-arch hailo10h --har-path parts/part$k.har
  hailo optimize parts/part$k.har --calib-set-path parts/calib_part$k.npy \
    --model-script parts/opt.alls --output-har-path parts/part${k}_opt.har
done
```

All parts parsed and optimized. Every optimize log contains `Starting Quantization-Aware Fine-Tuning`, so the fine-tuning ran on the GPU.

### Step 10: Compile the parts (always-on machine)

The optimized `part1_opt.har` to `part5_opt.har` are copied to the always-on machine and compiled one after another in a container that keeps running without a terminal (`docker run -d`):

```bash
cd /work/quartznet_de/parts
for k in 1 2 3 4 5; do hailo compiler part${k}_opt.har > compile_part$k.log 2>&1; done
```

| Part | Content | Compile time | Result |
|---|---|---|---|
| 1 | Input stage, blocks 1 to 3 (256 channels, kernel 33) | 1 h 38 min | `part1.hef`, 3.5 MiB |
| 2 | Blocks 4 to 6 (256 channels, kernel 39) | 1 h 45 min | `part2.hef`, 3.6 MiB |
| 3 | Blocks 7 to 9 (512 channels, kernel 51) | 3 h 55 min | `part3.hef`, 5.4 MiB |
| 4 | Blocks 10 to 12 (512 channels, kernel 63) | 4 h 54 min | `part4.hef`, 6.0 MiB |
| 5 | Blocks 13 to 15 (kernel 75) and output stage (kernel 87 with dilation 2, 1024 channels) | crash after 5 h 12 min | no `.hef` |

Parts with 512 channels take about twice as long as parts with 256. Part 5 failed in the same way as the whole model ([Why the compiler fails](#why-the-compiler-fails)).

### Step 11: Cut part 5 again

Part 5 contained the three blocks with kernel 75 and the whole output stage, which has the widest kernel and the only layer with 1024 channels. We cut it after block 15, which gives 6 parts:

```bash
python3 split_parts.py --blocks 3 6 9 12 15 --out parts6 --test test_de.wav
cmp parts/calib_part4.npy parts6/calib_part4.npy && echo "parts 1-4 identical"
```

Parts 1 to 4 and their calibration data come out identical (same cuts, same calibration windows; `cmp` confirms it), so the compiled `part1.hef` to `part4.hef` stay valid. Only the new parts are parsed and optimized as in step 9 and compiled on the always-on machine:

| Part | Content | Compile time | Result |
|---|---|---|---|
| 5 | Blocks 13 to 15 (512 channels, kernel 75), 33 Conv | 4 h 48 min | Crash: single context fails (`SCs: 193/180`, `LCUs: 70/60`, `L3 ios: 995/480`), then the same assertion during the partition search |
| 6 | Output stage (kernel 87 with dilation 2, 1024 channels, output), 4 Conv | 29 min | `part6.hef` |

### Step 12: Blocks 13, 14 and 15 one by one (failed)

We cut once more, after every block from 13 on (`--blocks 3 6 9 12 13 14 15`, 8 parts). Parts 1 to 4 and the output stage (now part 8) come out identical again (`cmp`), so only the three single blocks are new:

| Part | Content | Compile time | Result |
|---|---|---|---|
| 5 | Block 13 (11 Conv) | 50 min | Crash with the same assertion, already during `Trying to compile the network in a single context` |
| 6 | Block 14 (11 Conv) | 51 min | Crash |
| 7 | Block 15 (11 Conv) | 51 min | Crash |

Unlike before, block 13 crashes in the single-context attempt, without a partition search. A single block is therefore not too large; something in these blocks makes the compiler fail.

### Step 13: Mini test with single layers

[`make_mini_tests.py`](make_mini_tests.py) writes small models with the shapes of QuartzNet (512 channels, width 500, random weights): a single depthwise layer with kernel 63, 67, 71, 75 and 87 (dilation 2), and one sub-block (depthwise, pointwise, ReLU) with kernel 63 and 75. Each one is parsed, optimized with random data and compiled. If the layer with kernel 75 alone crashes and the one with 63 does not, the kernel width is the trigger.

To keep the test short, we used optimization level 0 (no fine-tuning) and stopped each case after one hour (`timeout 3600`). All seven compile on the Garuda PC:

| Test model | Content | Result | Time (parse, optimize, compile) |
|---|---|---|---|
| `dw_k63` | depthwise, kernel 63 | OK | 16 min 44 s |
| `dw_k67` | depthwise, kernel 67 | OK | 18 min 13 s |
| `dw_k71` | depthwise, kernel 71 | OK | 19 min 3 s |
| `dw_k75` | depthwise, kernel 75 | OK | 19 min 48 s |
| `dw_k87_dil2` | depthwise, kernel 87, dilation 2 | OK | 23 min 6 s |
| `sub_k63` | depthwise kernel 63, pointwise, ReLU | OK | 19 min 18 s |
| `sub_k75` | depthwise kernel 75, pointwise, ReLU | OK | 23 min 12 s |

The kernel width alone is therefore not the trigger, and neither is one sub-block with kernel 75. In our tests the crash appears only with a whole block. **Assumption:** the cause is either the five sub-blocks of a block together with the residual connection, or a difference between the test and the real parts: the parts use the real weights, real calibration data and optimization level 2, the test models random weights and level 0. We did not test this further.

**Tested with (steps 1 to 13):** DFC 5.1.0 in `hailo-dfc:5.1.0` (Ubuntu 24.04, Python 3.12, CUDA 12.5.1), 22. to 26.11.2026 (mini test 26.11.2026); Raspberry Pi 5 with HailoRT 5.1.1, kernel 6.18.50+rpt-rpi-2712, 24.11.2026.

### Why we stop here

Our goal for this capability was to run an unsupported model **completely** on the Hailo-10H. With DFC 5.1.0 this is not possible for QuartzNet: 33 of 171 convolutions (blocks 13 to 15) cannot be compiled, neither together nor one by one.

**Possible way around, not pursued:** run blocks 13 to 15 on the CPU of the Pi with ONNX Runtime and everything else on the Hailo. `split_parts.py` already writes these blocks as separate ONNX files. **Assumption, not measured:** the three blocks need about 2.3 billion multiply-accumulate operations per 10 s window, which the CPU of the Pi 5 should handle in well under a second. We do not follow this, because then the model would no longer run completely on the Hailo.

## 2.4 Integration of the compiled `.hef`

Not reached: the model does not compile completely ([why we stop here](#why-we-stop-here)). Only the test part from step 6 has run on the Pi, with random input (about 18 ms per 10 s window).

## Possible improvements

- Report the compiler crash in the Hailo Community. The smallest model that reproduces it is a single block with kernel 75 (part 5 of step 12).
- Run blocks 13 to 15 on the CPU of the Pi, see [why we stop here](#why-we-stop-here).
- Shorten the partition search with `performance_param(compiler_optimization_level=0)` (returns the first feasible solution, DFC User Guide 5.1.0, p. 141) or `allocator_param(timeout=…)` (p. 133) instead of `timeout 3600`; not tested, and it may not avoid the crash.

## Sources

| Topic | Source |
|---|---|
| Hailo DFC User Guide 5.1.0 | https://hailo.ai/developer-zone/documentation/ (login required, select version 5.1.0) |
| Hailo Model Zoo: custom models with the DFC | https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/GETTING_STARTED.rst |
| Hailo Model Zoo: retraining (no speech models) | https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/RETRAIN_ON_CUSTOM_DATASET.rst |
| Whisper recipe for the Hailo | https://github.com/hailocs/hailo-whisper, https://github.com/hailocs/hailo-whisper/blob/main/docs/Conversion.md |
| QuartzNet 15x5 German, ONNX export (CC-BY-4.0) | https://huggingface.co/OpenVoiceOS/stt_de_quartznet15x5_onnx |
| QuartzNet 15x5 German, NVIDIA model card (WER 11.78 %) | https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/stt_de_quartznet15x5 |
| Whisper-Tiny German (candidate) | https://huggingface.co/primeline/whisper-tiny-german-1224 |
| German speech for calibration (LibriVox) | https://archive.org/details/sammlung_kurzer_deutscher_prosa_060_2311_librivox |
