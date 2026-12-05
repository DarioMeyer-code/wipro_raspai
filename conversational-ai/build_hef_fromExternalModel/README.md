# Building a `.hef` from an External Model: DistilGPT2 on Hailo-10H

This folder holds chapter 2 of the [Conversational AI README](../README.md). It documents whether a language model that is **not** part of the Hailo Gen-AI Model Zoo can run on the Hailo-10H with our setup (HailoRT 5.1.1, DFC 5.1.0). Problems are explained in detail in [chapter 4 of the capability README](../README.md#4-troubleshooting-for-chapters-1-and-2).

**Result: not pursued.**

- The standard Dataflow Compiler (DFC) flow that worked for object detection ([NanoDet](../../object-detection/build_hef_fromExternalModel/README.md)) fails for DistilGPT2 exported as TFLite: the parser aborts at the attention layers ([2.3](#23-compile-to-hef), [T-CA-03](../README.md#t-ca-03-dfc-parser-crashes-on-distilgpt2)). An ONNX export was not tried.
- The only known path for own LLMs, the community pipeline [hailo-10h-llm-compiler](https://github.com/l-nmch/hailo-10h-llm-compiler), requires DFC and HailoRT **5.3.0**. The Raspberry Pi only ships 5.1.1, and we stay on it ([root README 2.3](../../README.md#23-hailo-software-installation)). See [Why we stop here](#why-we-stop-here).

> **Prerequisite for the experiment:** the DFC Docker environment from [setup_dataflow_compiler_external_models](../../setup_dataflow_compiler_external_models/README.md) (`hailo-dfc:5.1.0`).

| File | Purpose |
|---|---|
| [`inspect_tflite.py`](inspect_tflite.py) | Prints inputs, outputs and operator counts of a `.tflite` file (steps 3 and 4 below in one script) |
| [`check_fc.py`](check_fc.py) | Counts `FULLY_CONNECTED` operators with constant weights vs. a computed second input (used for [T-CA-03](../README.md#t-ca-03-dfc-parser-crashes-on-distilgpt2)) |

Model files and logs are not committed. They stay in `~/hailo/work` on the PC.

---

## Table of Contents

- [2.1 Research](#21-research)
- [2.2 Our chosen model](#22-our-chosen-model)
- [2.3 Compile to `.hef`](#23-compile-to-hef)
- [2.4 Integration of the compiled `.hef`](#24-integration-of-the-compiled-hef)
- [Sources](#sources)

---

## 2.1 Research

### Why LLMs are different from NanoDet

| | NanoDet (object detection) | LLM |
|---|---|---|
| Input | Image `[1, 416, 416, 3]` | Token IDs (integers), e.g. `[1, 64]` |
| Core operations | Convolutions with trained weights | Attention: matrix multiplications between **two computed tensors** (Q·Kᵀ, attention·V) |
| State | None, every frame is independent | **KV-cache**: keys/values of all earlier tokens are reused for every new token |
| On the chip | One network | Two network groups: **prefill** (whole prompt) and **token-by-token** (one token per pass, reads/writes the KV-cache) |
| DFC flow | Documented standard flow | Separate GenAI flow, documented only for pre-optimized Gen-AI Model Zoo models adapted with LoRA (DFC User Guide 5.1.0, section 6.2, p. 154) |

Model files on Hugging Face: the DFC reads **ONNX**, **TFLite** and TensorFlow 2/Keras models (Hailo Dataflow Compiler User Guide v5.1.0, p. 69, [Hailo Developer Zone](https://hailo.ai/developer-zone/documentation/?product=accelerators&device=hailo_10h&category=sw), sign-in required), and needs the **float32** variant (not `int8`, `q4`, `fp16`, …). Safetensors/PyTorch need an export first; GGUF is for llama.cpp/Ollama on the CPU and cannot be used.

### Candidate paths

| Path | Can it produce a Hailo-10H `.hef` on our stack? |
|---|---|
| A: standard DFC flow (`hailo parser` → `optimize` → `compiler`) with a small Hugging Face model | Tested with DistilGPT2: **no**, fails at parsing ([2.3](#23-compile-to-hef)) |
| B: community pipeline [l-nmch/hailo-10h-llm-compiler](https://github.com/l-nmch/hailo-10h-llm-compiler) | **Not with 5.1.1**: needs the 5.3.0 stack on PC and Pi (table below). Not run |
| C: official GenAI flow with LoRA (DFC User Guide 5.1.0, section 6.2, p. 154) | **No**: starts from a pre-optimized HAR of a Gen-AI Model Zoo model and only adds a LoRA adapter, so it cannot bring in an external model. The LoRA tutorial needs a GPU with at least 24 GB and at least 160 GB RAM (p. 60), our GTX 1070 has 8 GB. Not run |

Path B in detail: the pipeline (MIT, unofficial, reverse-engineered, release v0.3.0, 02.10.2026) uses the LLM flow of the DFC. It takes a Hugging Face model ID, exports its own ONNX, splits prefill and token-by-token, adds the KV-cache and produces one self-contained `.hef` that hailo-ollama serves like a Zoo model (it would then appear in Open WebUI without extra code).

| Where | Requirement | Our setup |
|---|---|---|
| PC | DFC **5.3.0** (only validated version; "expect breakage on other versions") | DFC 5.1.0 |
| Pi | Driver + firmware **5.3.0** | 5.1.1 (`h10-hailort-pcie-driver`) |
| Pi | HailoRT **5.3.0** incl. LLM runtime | 5.1.1 (`h10-hailort`) |
| Pi | hailo-ollama matching 5.3.0 | Gen-AI Model Zoo 5.1.1 |
| Model | LLaMA-style (RMSNorm, RoPE, SwiGLU, GQA/MHA); GPT-2 not supported | – |

Status of the pipeline itself: coherent text is only validated for very small models (`TinyStories-LLaMA2-25M`, hidden size ≤ 288). Larger models (e.g. SmolLM2-135M, Qwen2.5-0.5B) compile but produce degraded output on the chip. Context length is fixed at compile time (default 128 tokens).

## 2.2 Our chosen model

[distilbert/distilgpt2](https://huggingface.co/distilbert/distilgpt2) (6 layers, 82M parameters, Apache 2.0), because its repository contains a TFLite file with a **fixed input length** (`64.tflite`, 64 tokens), the most favorable starting point for the chip.

## 2.3 Compile to `.hef`

**Goal:** check whether the NanoDet flow (`hailo parser` → `optimize` → `compiler`) works for a small LLM.

Where the commands run: **host** = terminal on the Garuda PC, **container** = inside `hailo-dfc:5.1.0`. The Raspberry Pi is not needed.

### Step 1: Download (host)

```bash
cd ~/hailo/work
wget -O distilgpt2_64.tflite "https://huggingface.co/distilbert/distilgpt2/resolve/main/64.tflite"
```

Download on the host: `wget` is not in the container image, and `~/hailo/work` is mounted as `/work`. Use `/resolve/main/` in the URL; `/blob/` or `/tree/` return an HTML page.

### Step 2: Start the container (host)

```bash
docker run -it --rm --gpus all -v ~/hailo/work:/work hailo-dfc:5.1.0
```

### Step 3: Inputs and outputs (container)

```bash
python -c "
import tensorflow as tf
i = tf.lite.Interpreter('distilgpt2_64.tflite')
for d in i.get_input_details():  print('INPUT ', d['name'], d['shape'], d['dtype'])
for d in i.get_output_details(): print('OUTPUT', d['name'], d['shape'], d['dtype'])
"
```

```
INPUT  input_1 [ 1 64] <class 'numpy.int32'>
OUTPUT Identity [    1    64 50257] <class 'numpy.float32'>
OUTPUT Identity_1 [ 1  2 12 64 64] <class 'numpy.float32'>
...    (Identity_2 … Identity_6, same shape)
```

- Input: 64 token IDs (`int32`), not an image.
- `Identity`: logits, one score per vocabulary entry (50,257) and position.
- `Identity_1` … `_6`: the **KV-cache** of the 6 layers `[1, key+value, 12 heads, 64 positions, 64 dims]`. It is output, but there is **no input** for it, so every new token recomputes all 64 positions.

### Step 4: Operators (container)

```bash
python -c "
import tensorflow as tf
tf.lite.experimental.Analyzer.analyze(model_path='distilgpt2_64.tflite')
" > distilgpt2_ops.txt 2>&1
grep -oE 'Op#[0-9]+ [A-Z_0-9]+' distilgpt2_ops.txt | awk '{print $2}' | sort | uniq -c | sort -rn
```

Result: `SLICE` 288, `RESHAPE` 223, `TRANSPOSE` 174, **`FULLY_CONNECTED` 169**, `MUL` 69, `ADD` 51, `MEAN` 26, `SUB` 19, `PACK` 18, `SQUARED_DIFFERENCE` 13, `RSQRT` 13, `TANH` 6, `SPLIT` 6, `SOFTMAX` 6, `POW` 6, `DIV` 6, `GATHER` 1.

The many `SLICE`/`RESHAPE`/`TRANSPOSE` split the attention into the 12 heads; `MEAN`/`SQUARED_DIFFERENCE`/`RSQRT` form LayerNorm; `POW`/`TANH` form GELU; `GATHER` is the embedding lookup.

### Step 5: Parser (container)

```bash
hailo parser tf distilgpt2_64.tflite --hw-arch hailo10h --har-path distilgpt2.har 2>&1 | tee parser_log.txt
```

**The parser crashes** with `ValueError: axes don't match array` in `_create_dense_layer`. Short cause: attention multiplies two computed tensors, but the parser expects constant weights for every `FULLY_CONNECTED`. Fix: none with the standard flow. Details: [T-CA-03](../README.md#t-ca-03-dfc-parser-crashes-on-distilgpt2).

### Step 6: Cause (container)

```bash
python check_fc.py distilgpt2_64.tflite 2>/dev/null | tee check_fc_log.txt
```

Result: 25 `FULLY_CONNECTED` with constant weights, 144 with a computed input; the first computed one (operator 61) is the first attention multiplication. Output and interpretation: [T-CA-03](../README.md#t-ca-03-dfc-parser-crashes-on-distilgpt2).

### Result

For DistilGPT2 as a TFLite export, the standard DFC flow fails already at **parsing**, because attention multiplies two computed tensors. Cutting the graph (as after the last convolutions for NanoDet) does not help: attention is in every layer. Even a successful parse would leave a model without KV-cache input that hailo-ollama cannot serve.

Limits: tested with DFC 5.1.0 and a TFLite export only. The DFC User Guide 5.1.0 maps TFLite `FULLY_CONNECTED` only to a dense layer with constant weights (p. 70). For ONNX it lists MatMul between two computed tensors and multi-head attention (p. 74). We did not try an ONNX export.

**Tested with:** DFC 5.1.0 in `hailo-dfc:5.1.0` (Ubuntu 24.04, Python 3.12, CUDA 12.5.1), Garuda Linux host (i7-4790, 31 GB RAM, GTX 1070), `distilbert/distilgpt2` `64.tflite`, 29.10.2026.

## 2.4 Integration of the compiled `.hef`

Not reached: no `.hef` was produced in 2.3, and path B was not run.

### Why we stop here

1. **Version:** the pipeline needs the 5.3.0 stack on the Pi. The Raspberry Pi apt repository only offers 5.1.1 (`apt policy hailo-h10-all`, 29.10.2026), and Hailo refers Pi users to these packages. Upgrading would mean removing `hailo-h10-all` and installing driver, firmware and runtime manually, with known problems on the Pi. See [root README 2.3](../../README.md#23-hailo-software-installation).
2. **Backporting is not an option:** the pipeline relies on undocumented, version-dependent DFC functions and is validated on 5.3.0 only. Running it with DFC 5.1.0 would be a research project of its own.
3. **Benefit:** even with 5.3.0, only a 25M-parameter story model produces coherent text. It would demonstrate feasibility, not a usable assistant, while the Zoo models (1.5–3B) already cover the use case.

**Conclusion:** with the supported Raspberry Pi stack (5.1.1), we did not get an external LLM compiled for the Hailo-10H: the TFLite export fails at parsing, an ONNX export was not tried, and the only known end-to-end path needs 5.3.0. The conversational AI capability uses the Gen-AI Model Zoo models. Revisit this once Raspberry Pi ships a newer `hailo-h10-all`.

---

## Sources

- [distilbert/distilgpt2 (Hugging Face)](https://huggingface.co/distilbert/distilgpt2)
- Hailo Dataflow Compiler User Guide, release 5.1.0 ([Hailo Developer Zone](https://hailo.ai/developer-zone/documentation/?product=accelerators&device=hailo_10h&category=sw), sign-in required): supported TFLite and ONNX layers (pp. 70, 74), GenAI workflow (section 6.2, p. 154), LoRA tutorial requirements (p. 60)
- [l-nmch/hailo-10h-llm-compiler (GitHub)](https://github.com/l-nmch/hailo-10h-llm-compiler): README, `docs/status.md`, `docker/README.md`, release v0.3.0
- [I compiled an LLM for the hailo-10h (Hailo Community, 24.08.2026)](https://community.hailo.ai/t/i-compiled-an-llm-for-the-hailo-10h/19685)
- [Bringing Generative AI to the Edge: LLM on Hailo-10H (Hailo Blog)](https://hailo.ai/blog/bringing-generative-ai-to-the-edge-llm-on-hailo-10h/)
- [hailo-apps installation guide](https://github.com/hailo-ai/hailo-apps/blob/main/doc/user_guide/installation.md)
- [Raspberry Pi AI software documentation](https://www.raspberrypi.com/documentation/computers/ai.html)
- [Bug report: Gen-AI Model Zoo 5.3.0 uninstallable on Raspberry Pi with Hailo-10H (Hailo Community, 03.05.2026)](https://community.hailo.ai/t/bug-report-hailo-gen-ai-model-zoo-5-3-0-uninstallable-on-raspberry-pi-with-hailo-10h/19226)
- [Hailo-10H working on kernel 6.18.34 (RPi 5) using PR #52 + HailoRT 5.3.0 (Hailo Community)](https://community.hailo.ai/t/hailo-10h-working-on-kernel-6-18-34-rpi-5-using-pr-52-hailort-5-3-0/19511)
