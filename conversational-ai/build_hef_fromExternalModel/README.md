# External Models for Conversational AI (LLM on Hailo-10H)

This guide documents whether, and how, a language model that is **not** part of the Hailo Gen-AI Model Zoo can run on the Hailo-10H. It covers why the approach that worked for object detection ([NanoDet](../../object-detection/build_hef_fromExternalModel/README.md)) does not carry over to LLMs, the experiment that shows this, and the options that remain.

**Short answer:**

- The standard Dataflow Compiler (DFC) flow (`hailo parser` → `hailo optimize` → `hailo compiler`) **does not work for LLMs**. We tested it with DistilGPT2 (TFLite) and the parser fails on the attention layers ([Section 4](#4-experiment-standard-dfc-flow-with-distilgpt2)).
- LLMs need the **LLM flow of the DFC** (prefill and token-by-token network groups, KV-cache). Hailo uses it internally for the Model Zoo, but does not document how to bring your own model through it.
- A community project, [hailo-10h-llm-compiler](https://github.com/l-nmch/hailo-10h-llm-compiler), packages that flow. It takes a Hugging Face model ID and produces a self-contained HEF that hailo-ollama serves like an official model. This is our planned path ([Section 6](#6-plan-community-pipeline-with-tinystories)).
- Open WebUI shows every model that hailo-ollama has registered. **No own Python program is needed** for the UI.

> **Prerequisite:** the DFC Docker environment from [setup_dataflow_compiler_external_models](../../setup_dataflow_compiler_external_models/README.md) (`hailo-dfc:5.1.0`).

---

## Table of Contents

1. [Why LLMs are different from NanoDet](#1-why-llms-are-different-from-nanodet)
2. [Model file formats](#2-model-file-formats)
3. [Files in this folder](#3-files-in-this-folder)
4. [Experiment: standard DFC flow with DistilGPT2](#4-experiment-standard-dfc-flow-with-distilgpt2)
5. [Options for an external LLM](#5-options-for-an-external-llm)
6. [Plan: community pipeline with TinyStories](#6-plan-community-pipeline-with-tinystories)
7. [Sources](#7-sources)

---

## 1. Why LLMs are different from NanoDet

| | NanoDet (object detection) | LLM |
|---|---|---|
| Input | Image `[1, 416, 416, 3]` | Token IDs (integers), e.g. `[1, 64]` |
| Core operations | Convolutions with trained weights | Attention: matrix multiplications between **two computed tensors** (Q·Kᵀ, attention·V) |
| State | None, every frame is independent | **KV-cache**: keys/values of all earlier tokens are kept and reused for every new token |
| Runs as | One network, one pass per frame | Two network groups: **prefill** (whole prompt at once) and **token-by-token** (one new token per pass, reading and writing the KV-cache) |
| Calibration data | Images | Text |
| Post-processing on the Pi | Box decoding + NMS in Python | Tokenizer, sampling, generation loop (done by hailo-ollama when the HEF follows its format) |
| DFC flow | Documented standard flow | LLM flow, not documented for own models |

The KV-cache and the split into prefill and token-by-token are the reason a plain ONNX or TFLite export of an LLM is not enough.

---

## 2. Model file formats

What you find on Hugging Face and what the DFC can use:

| Format | Extension | Typical for | DFC input? |
|---|---|---|---|
| Safetensors | `.safetensors` (+ `config.json`, `tokenizer.json`) | Current Hugging Face standard, LLMs and vision | No, export to ONNX first |
| PyTorch pickle | `.bin`, `.pt`, `.pth` | Older repositories, YOLO | No, export to ONNX first |
| TensorFlow / Keras | `saved_model.pb`, `.h5`, `.keras` | Older TF models | No, convert to TFLite first |
| **ONNX** | `.onnx` | Vision, smaller models | **Yes** (`hailo parser onnx`) |
| **TFLite** | `.tflite` | Mobile and edge | **Yes** (`hailo parser tf`) |
| GGUF | `.gguf` | LLMs for llama.cpp / Ollama on CPU | No. Already quantized, CPU only |
| Hailo Archive | `.har` | Output of parser / optimizer (PC only) | – |
| Hailo Executable | `.hef` | Binary for the chip | – (output) |

Rules of thumb:

- Use the **float32** file. Variants named `int8`, `uint8`, `q4`, `fp16`, `bnb4`, `quantized` are already quantized for other runtimes. The DFC quantizes itself.
- An ONNX file for an LLM (e.g. from `onnx-community`) is usually exported for the browser or CPU: dynamic shapes, KV-cache as extra inputs/outputs and an `If` node for prefill vs. generation. That is not what the Hailo chip needs.
- Check which formats a repository contains under *Files and versions* on Hugging Face.

---

## 3. Files in this folder

| File | Purpose |
|---|---|
| `inspect_tflite.py` | Prints inputs, outputs and operator counts of a `.tflite` file. Combines steps 4 and 5 below into one script. |
| `check_fc.py` | Counts `FULLY_CONNECTED` operators with constant weights vs. a computed second input. Shows why the parser fails. |

Model files and logs are **not** committed (size). They stay in `~/hailo/work` on the PC.

---

## 4. Experiment: standard DFC flow with DistilGPT2

**Goal:** check whether the flow that worked for NanoDet also works for a small LLM.

**Model:** [distilbert/distilgpt2](https://huggingface.co/distilbert/distilgpt2), the 6-layer distilled version of GPT-2 (82M parameters, Apache 2.0). We chose it because the repository contains a **TFLite file with a fixed input length** (`64.tflite`, 64 tokens). Fixed shapes are what the Hailo chip needs, so this is the most favorable starting point for the standard flow.

**Where the commands run:**

- 🖥️ **Garuda** = terminal on the PC (host)
- 🐳 **Container** = terminal inside `hailo-dfc:5.1.0` (prompt `root@…:/work#`)

The Raspberry Pi is not needed for this experiment, because no HEF is produced.

### Step 1: Download the model · 🖥️ Garuda

```bash
cd ~/hailo/work
wget -O distilgpt2_64.tflite "https://huggingface.co/distilbert/distilgpt2/resolve/main/64.tflite"
ls -lh distilgpt2_64.tflite      # about 325 MB
```

- Download on the host, because `wget` is not installed in the container image, and `~/hailo/work` is mounted into the container as `/work`.
- Use `/resolve/main/` in the URL. `/blob/main/` and `/tree/main/` return an HTML page, not the file.

### Step 2: Start the container · 🖥️ Garuda

```bash
docker run -it --rm --gpus all -v ~/hailo/work:/work hailo-dfc:5.1.0
```

### Step 3: Inputs and outputs · 🐳 Container

```bash
python -c "
import tensorflow as tf
i = tf.lite.Interpreter('distilgpt2_64.tflite')
for d in i.get_input_details():  print('INPUT ', d['name'], d['shape'], d['dtype'])
for d in i.get_output_details(): print('OUTPUT', d['name'], d['shape'], d['dtype'])
"
```

Why: like `inspect_onnx.py` for NanoDet, this shows what goes in and out before the parser runs. TensorFlow is already installed in the container because the DFC depends on it.

Our output (TensorFlow log lines removed):

```
INPUT  input_1 [ 1 64] <class 'numpy.int32'>
OUTPUT Identity [    1    64 50257] <class 'numpy.float32'>
OUTPUT Identity_1 [ 1  2 12 64 64] <class 'numpy.float32'>
OUTPUT Identity_2 [ 1  2 12 64 64] <class 'numpy.float32'>
OUTPUT Identity_3 [ 1  2 12 64 64] <class 'numpy.float32'>
OUTPUT Identity_4 [ 1  2 12 64 64] <class 'numpy.float32'>
OUTPUT Identity_5 [ 1  2 12 64 64] <class 'numpy.float32'>
OUTPUT Identity_6 [ 1  2 12 64 64] <class 'numpy.float32'>
```

What this tells us:

- **Input:** 64 token IDs as `int32`, not an image.
- **`Identity`:** the logits, one score per vocabulary entry (50,257) for each of the 64 positions. The highest score at the last position is the next token. This is the only output needed for generation.
- **`Identity_1` … `Identity_6`:** one per layer, shape `[1, 2 (key + value), 12 heads, 64 positions, 64 dims per head]`. This is the **KV-cache**. The model outputs it, but has **no input** for it. Every new token therefore recomputes all 64 positions from scratch.
- Hidden size: 12 heads × 64 = **768**.

### Step 4: Operators in the model · 🐳 Container

```bash
python -c "
import tensorflow as tf
tf.lite.experimental.Analyzer.analyze(model_path='distilgpt2_64.tflite')
" > distilgpt2_ops.txt 2>&1

grep -oE 'Op#[0-9]+ [A-Z_0-9]+' distilgpt2_ops.txt | awk '{print $2}' | sort | uniq -c | sort -rn
```

Why: the Hailo chip only supports certain layer types (DFC User Guide, *Supported Layers*). Knowing the operators makes a parser error easier to interpret. The full list stays in `distilgpt2_ops.txt`.

Our output, with our interpretation:

| Operator | Count | Purpose in GPT-2 |
|---|---|---|
| `SLICE` | 288 | Splitting Q/K/V and the 12 heads (6 layers × 12 heads × 4) |
| `RESHAPE` | 223 | Shape changes for multi-head attention |
| `TRANSPOSE` | 174 | Shape changes for multi-head attention |
| `FULLY_CONNECTED` | 169 | Matrix multiplications (see step 6) |
| `MUL` | 69 | Part of LayerNorm, GELU, attention scaling |
| `ADD` | 51 | Residual connections, bias, LayerNorm, GELU |
| `MEAN` | 26 | LayerNorm (mean and variance), 13 LayerNorms × 2 |
| `SUB` | 19 | LayerNorm |
| `PACK` | 18 | Assembling the KV-cache outputs |
| `SQUARED_DIFFERENCE` | 13 | LayerNorm variance (6 layers × 2 + final norm) |
| `RSQRT` | 13 | LayerNorm |
| `TANH` | 6 | GELU (tanh approximation), one per layer |
| `SPLIT` | 6 | Splitting fused QKV, one per layer |
| `SOFTMAX` | 6 | Attention, one per layer |
| `POW` | 6 | GELU (x³ term), one per layer |
| `DIV` | 6 | Attention scaling, one per layer |
| `GATHER` | 1 | Embedding lookup: token ID → vector |

`inspect_tflite.py` prints steps 3 and 4 in one go: `python inspect_tflite.py distilgpt2_64.tflite`.

### Step 5: Run the parser · 🐳 Container

```bash
hailo parser tf distilgpt2_64.tflite \
    --hw-arch hailo10h \
    --har-path distilgpt2.har 2>&1 | tee parser_log.txt
```

- `parser tf` is the parser for TFLite (NanoDet used `parser onnx`).
- `2>&1 | tee parser_log.txt` shows the output and saves it, including errors.

**Result: the parser crashes.** End of the traceback:

```
[info] Translation started on Tensorflow model distilgpt2_64
...
  File ".../tflite_translator/tflite_translator.py", line 164, in _layer_callback_from_vertex
    layer, consumed_vertices, activation = create_layer_from_vertex(LayerType.dense, vertex)
  File ".../tflite_translator/tflite_layer_creator.py", line 389, in _create_dense_layer
    kernel = np.transpose(vertex_kernel, [1, 0])
...
ValueError: axes don't match array
```

The parser maps every TFLite `FULLY_CONNECTED` to a Hailo **`dense` layer** and reads its weight matrix (`kernel`) as a constant from the file. For this operator there is no constant to read, so the transpose fails. There is no clean "unsupported layer" message.

### Step 6: Find the cause · 🐳 Container

`check_fc.py` (in this folder; copy it to `~/hailo/work` on the host) reads the TFLite file directly and checks for every `FULLY_CONNECTED` whether its second input is a constant stored in the file.

```bash
python check_fc.py distilgpt2_64.tflite 2>/dev/null | tee check_fc_log.txt
```

Why a separate script: the analyzer from step 4 only lists operator types. Whether the weights are stored as constants is only visible in the file itself (TFLite is a FlatBuffer; TensorFlow ships the reader).

Our output:

```
FULLY_CONNECTED with constant weights:  25
FULLY_CONNECTED with computed input:    144
Examples constant: [(12, '.../h_._0/attn/c_attn/MatMul/ReadVariableOp/transpose', [2304, 768]),
                    (156, '.../h_._0/attn/c_proj/MatMul/ReadVariableOp/transpose', [768, 768]),
                    (169, '.../h_._0/mlp/c_fc/MatMul/ReadVariableOp/transpose', [3072, 768])]
Examples computed: [(61, '.../h_._0/attn/MatMul_b0/slice_b/reshape', [64, 64]),
                    (63, '.../h_._0/attn/MatMul_b1/slice_b/reshape', [64, 64]),
                    (65, '.../h_._0/attn/MatMul_b2/slice_b/reshape', [64, 64])]
```

(Printed with German labels in our run; the script in this folder uses English labels.)

Interpretation:

- **25 constant:** the trained matrix multiplications, 4 per layer (`attn/c_attn` = QKV `[2304, 768]`, `attn/c_proj`, `mlp/c_fc`, `mlp/c_proj`) × 6 layers + `lm_head`.
- **144 computed:** `attn/MatMul_b0` … `_b11` are the 12 heads. The TFLite converter unrolled the attention matrix multiplication per head: 6 layers × 12 heads × 2 (Q·Kᵀ and attention·V) = 144. Their second input has a 2D shape (`[64, 64]`) but **no values in the file**, because it is computed at runtime.
- The first computed one is operator 61 (layer 0, head 0). The constant ones before it (e.g. operator 12) are translated without error. The crash therefore almost certainly happens at the first attention multiplication. The log does not print the layer name, so this is strongly indicated, not proven.

### Step 7: Leave the container · 🐳 Container

```bash
exit
```

Evidence in `~/hailo/work` on the host: `distilgpt2_ops.txt`, `parser_log.txt`, `check_fc_log.txt`.

### Result

The standard DFC flow that worked for NanoDet fails for a transformer LLM already at the **parsing** step. The TFLite parser of DFC 5.1.0 maps `FULLY_CONNECTED` to a `dense` layer with constant weights; in DistilGPT2, 144 of 169 of these operators are attention multiplications between two computed tensors. Cutting the graph (as done after the last convolutions for NanoDet) is not a way out, because attention is part of every layer: most of the model would have to run on the CPU.

Even if parsing worked, two problems would remain:

- The model has no KV-cache input, so every token recomputes the full 64-token context.
- hailo-ollama only accepts HEFs in its own LLM format (prefill + token-by-token, embedded tokenizer). Such a HEF would not appear in Open WebUI; a custom generation loop in Python would be needed.

**Limits of this result:** tested with DFC 5.1.0 and a TFLite export. An ONNX export (attention as `MatMul`) or a newer DFC version may behave differently. Also, GPT-2 uses fused QKV projections, LayerNorm and GELU, which the community pipeline in Section 5 does not support either.

**Tested with:** DFC 5.1.0 in `hailo-dfc:5.1.0` (Ubuntu 24.04, Python 3.12, CUDA 12.5.1), Garuda Linux host (i7-4790, 31 GB RAM, GTX 1070), `distilbert/distilgpt2` `64.tflite`, 29 October 2026.

---

## 5. Options for an external LLM

| Option | Runs on | Own model? | In Open WebUI? | Status |
|---|---|---|---|---|
| A. Standard DFC flow | Hailo | – | – | Fails at parsing (Section 4) |
| B. Official LoRA flow | Hailo | Fine-tune of a Zoo model only | Expected yes | Documented with DFC 5.2.0, reported problems |
| C. Community pipeline | Hailo | Yes, LLaMA-style architectures | Yes | Experimental, chosen for this project |
| D. Ollama / llama.cpp with GGUF | Pi CPU | Yes, any GGUF | Yes (second connection) | Not on the Hailo, useful as CPU baseline |

### B. Official LoRA flow

Hailo describes an LLM compilation flow that starts from a **pre-optimized HAR provided by Hailo** (prefill and token-by-token configuration, KV-cache, tokenizer), quantizes it (QuaROT + GPTQ, 4-bit weights / 8-bit activations) and compiles it to a HEF. LoRA adapters can be added and swapped at runtime. This adapts an existing Zoo model; it does not bring in a new architecture.

A community report states that the provided `qwen2_1.5b_instruct.q.har` could not be recompiled with DFC 5.2.0, even without changes, failing after about 15 hours with a context-partition topology error.

### C. Community pipeline (hailo-10h-llm-compiler)

[l-nmch/hailo-10h-llm-compiler](https://github.com/l-nmch/hailo-10h-llm-compiler) (MIT, unofficial, reverse-engineered). It uses the same DFC, but calls its LLM API (`set_kv_cache_global_params`, graph surgery, KV-cache quantization) in the order and with the fixes the Hailo runtime needs. The repository documents 17 findings on what differs between a plain Hugging Face export and what the Hailo-10H LLM stack expects.

State as of release **v0.3.0** (2 October 2026):

- Validated against **DFC 5.3.0 and HailoRT 5.3.0** only.
- Input: a Hugging Face model ID (`--model <hf-id>`). The pipeline downloads the checkpoint (`.safetensors`), exports its own ONNX and reads all architecture constants from `config.json`.
- Output: one self-contained `model.hef` (tokenizer, embeddings and generation config embedded). A script registers it with hailo-ollama.
- Supported architectures: RMSNorm + RoPE + SwiGLU MLP + GQA or MHA attention (LLaMA, Qwen2/2.5, Qwen3, Mistral). **Not supported:** GPT-2/OPT (fused QKV), Gemma 2/3.
- Context length (`--seq`, default 128 tokens) is fixed at compile time and covers prompt + answer.

Validated models (from the repository's status page):

| Model | Hidden size | Compiles and serves | Text quality on the chip |
|---|---|---|---|
| `Mxode/TinyStories-LLaMA2-25M-256h-4l-GQA` (default) | 256 | Yes | Coherent |
| `nickypro/tinyllama-15M` | 288 | Yes | Coherent range (≤ 288) |
| `HuggingFaceTB/SmolLM2-135M` | 576 | Yes | Degraded |
| `Felladrin/Llama-160M-Chat-v1` | 768 | Yes | Degraded |
| `Locutusque/TinyMistral-248M` | 1024 | Yes | Degraded |
| `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen3-0.6B` | ≥ 896 | Yes | Wrong output |

Coherent text is currently only reached with very small models (hidden size ≤ 288). The cause of the degradation from hidden size 576 upwards is open.

### D. CPU baseline with GGUF

Open WebUI can use several connections at the same time (*Admin Panel → Settings → Connections*). A regular Ollama or llama.cpp server on the Pi CPU can be added next to hailo-ollama, so any GGUF model appears in the same model list. This does not use the Hailo, but provides the CPU comparison for the measurements.

---

## 6. Plan: community pipeline with TinyStories

**Status: planned, not yet executed.**

Models:

1. `Mxode/TinyStories-LLaMA2-25M-256h-4l-GQA`: the only model with a validated end-to-end path to coherent text in hailo-ollama. If something fails, the cause is our setup, not the model. Note: it continues children's stories and is not a chat model. Test with prompts like "Once upon a time, there was a little dog named Max."
2. Optional: `HuggingFaceTB/SmolLM2-135M`, to reproduce the quality limit ourselves.

### 6.1 Preparation (Hailo Developer Zone)

- Download **DFC 5.3.0** for x86_64. The repository's Dockerfiles use Ubuntu 22.04 with Python 3.10, so the wheel must be the `py310` variant (check the file name).
- **Check what is available for the Pi in version 5.3** (Hailo-10H, arm64): PCIe driver, HailoRT, Gen-AI Model Zoo (hailo-ollama). The Raspberry Pi documentation only covers Model Zoo 5.1.1, and a community thread reports that only the 5.3.0 PCIe driver is offered for arm64. If HailoRT 5.3 is missing, it has to be built from source ([hailo-ai/hailort](https://github.com/hailo-ai/hailort), [hailo-ai/hailo_model_zoo_genai](https://github.com/hailo-ai/hailo_model_zoo_genai)).

**TODO:** document what is available for arm64 in 5.3.

### 6.2 Compile · 🖥️ Garuda + 🐳 Container

```bash
# 🖥️ Garuda
git clone https://github.com/l-nmch/hailo-10h-llm-compiler.git
cd hailo-10h-llm-compiler
git checkout v0.3.0-dfc5.3.0          # pinned release, reproducible

cp ~/Downloads/hailo_dataflow_compiler-5.3.0-*.whl docker/
docker build -f docker/Dockerfile.nvidia -t dfc-nvidia:5.3.0 docker/

mkdir -p workdir
docker run --rm -it --gpus all --memory=24g -e CUDA_VISIBLE_DEVICES=0 \
    -v "$PWD":/repo -v "$PWD/workdir":/workdir dfc-nvidia:5.3.0 bash
```

```bash
# 🐳 Container
export DFC_WORKDIR=/workdir
python /repo/pipeline/s1_export_onnx.py      # without --model: TinyStories-25M, --seq 128
python /repo/pipeline/s2_parse_har.py
python /repo/pipeline/s3_surgery_and_resources.py
python /repo/pipeline/s4_optimize_kvcache.py
python /repo/pipeline/s5_fix_convolutions.py
python /repo/pipeline/s6_compile_hef.py      # → /workdir/model.hef
```

Differences to our setup:

- **GTX 1070 (Pascal):** the repository lists Turing or newer for GPU quantization. If step 4 fails on the GPU, start the container without `--gpus all`. For 25M parameters the CPU is sufficient.
- **`--memory=24g`:** the optimization step is memory-hungry; this protects the 31 GB host.
- **`CUDA_VISIBLE_DEVICES`:** must be set explicitly, same cause as problem 7.7 in the DFC setup.

### 6.3 Run on the Pi · 🍓 Raspberry Pi (separate SD card)

Use a **separate SD card**, so the working setup (object detection, Zoo LLMs) stays untouched.

1. First, try the HEF with the existing HailoRT 5.1.1. Compatibility is not documented; the result (works or error message) is a finding either way.
2. If it fails, upgrade to 5.3 (driver, HailoRT, hailo-ollama) as found in 6.1.

```bash
# 🍓 Pi, inside a clone of the repository
python runtime/register_hailo_ollama.py --hef model.hef --family tinystories25m --tag wipro
# HEF  → ~/.local/share/hailo-ollama/models/blob/
# manifest → /usr/share/hailo-ollama/models/manifests/ (may need sudo)
hailo-ollama                                   # restart: manifests are only read at startup
curl -s http://localhost:8000/api/tags         # model should be listed
```

After that, `tinystories25m:wipro` appears in Open WebUI. Disable **Builtin Tools** for it, as for the Zoo models ([main README](../README.md#fix-recommended-disable-builtin-tools-for-the-model)).

### 6.4 Measure

Same metrics as in the [Measurements](../README.md#measurements) table: tokens/s, response latency, CPU load, memory, temperature. Compare with the Zoo models and with a GGUF model on the CPU (option D).

**TODO:** results, problems and solutions, *Tested with* line.

---

## 7. Sources

- [distilbert/distilgpt2 (Hugging Face)](https://huggingface.co/distilbert/distilgpt2)
- [onnx-community/gpt2-ONNX (Hugging Face)](https://huggingface.co/onnx-community/gpt2-ONNX)
- [l-nmch/hailo-10h-llm-compiler (GitHub)](https://github.com/l-nmch/hailo-10h-llm-compiler): README, `docs/status.md`, `docker/README.md`, `runtime/`, release v0.3.0
- [I compiled an LLM for the hailo-10h (Hailo Community, 24 August 2026)](https://community.hailo.ai/t/i-compiled-an-llm-for-the-hailo-10h/19685)
- [Bringing Generative AI to the Edge: LLM on Hailo-10H (Hailo Blog)](https://hailo.ai/blog/bringing-generative-ai-to-the-edge-llm-on-hailo-10h/)
- [HAR cannot be recompiled with DFC 5.2.0 … blocks LoRA deployment (Hailo Community)](https://community.hailo.ai/t/har-cannot-be-recompiled-with-dfc-5-2-0-due-to-context-partition-topology-error-which-blocks-lora-deployment/18892)
- [Is there a documented flow for compiling a custom/fine-tuned LLM to the Hailo-10H LLM pipeline? (Hailo Community)](https://community.hailo.ai/t/is-there-a-documented-flow-for-compiling-a-custom-fine-tuned-llm-to-the-hailo-10h-llm-pipeline/19497)
- [Request for HailoRT SDK full package for Raspberry Pi AI HAT+ 2 (Hailo Community)](https://community.hailo.ai/t/request-for-hailort-sdk-full-package-including-hailortcli-for-raspberry-pi-ai-hat-2/19535)
- [hailo_model_zoo_genai – MODELS.rst (GitHub)](https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst)
- [Raspberry Pi AI software documentation](https://www.raspberrypi.com/documentation/computers/ai.html)
