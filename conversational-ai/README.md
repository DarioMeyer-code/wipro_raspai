# Conversational AI (local chat LLM)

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

Fully offline text chat with a language model running on the Hailo-10H. You send a text prompt and get a streamed text response, without an internet connection. You can use it through the Ollama-compatible REST API of `hailo-ollama` or through Open WebUI in the browser.

Typical uses are a classroom demo of edge inference or a privacy-sensitive assistant for short interactions. No extra hardware beyond the Pi 5 and the AI HAT+ 2 is needed, and the capability is used entirely over the network (Tailscale).

Prerequisite: the general setup from the [root README](../README.md#2-setup) is complete and `hailortcli fw-control identify` reports `HAILO10H`.

| Folder / file | Purpose |
|---|---|
| [`build_hef/`](build_hef/README.md) | Chapter 2: external LLMs, DFC experiment with DistilGPT2 and why it is not pursued |
| [`code/benchmark_llm.py`](code/benchmark_llm.py) | Measurement script: the same three prompts for every catalog model, with time, tokens, temperature and Netdata values ([3.1](#31-method-and-test-setup)) |
| [`proxy/hailo_ollama_proxy.py`](proxy/hailo_ollama_proxy.py) | Optional reverse proxy that makes Open WebUI work with hailo-ollama (alternative to disabling Builtin Tools, see [T-CA-01](#t-ca-01-open-webui-chat-messages-fail-with-a-connection-error)) |

**Status**

| Path | Status |
|---|---|
| Officially supported models (chapter 1) | All five catalog models run via the REST API (30.11.2026); `deepseek_r1_distill_qwen:1.5b` (September 2026) and `llama3.2:3b` (04.12.2026) also run in Open WebUI |
| Unsupported model (chapter 2) | Not pursued: the standard DFC flow fails for DistilGPT2 as a TFLite export, and the only known compile path needs the 5.3.0 stack |
| Measurements (chapter 3) | All five models with the same three prompts, one run each (30.11.2026) |

---

## 1. Officially supported models (AI HAT+ 2)

### 1.1 Research

| Source | What it offers for this capability |
|---|---|
| [Raspberry Pi: AI software, LLM section](https://www.raspberrypi.com/documentation/computers/ai.html#LLMs) | Official tutorial: install the Hailo Gen-AI Model Zoo, run `hailo-ollama`, optionally add Open WebUI as a browser frontend |
| [Hailo Model Zoo GenAI](https://github.com/hailo-ai/hailo_model_zoo_genai) | Pre-compiled LLM, VLM and Whisper models for the Hailo-10H; packaged as `hailo-gen-ai-model-zoo` including the `hailo-ollama` server |
| [hailo-apps](https://github.com/hailo-ai/hailo-apps/blob/main/hailo_apps/python/gen_ai_apps/README.md) | Official Python examples for the Hailo-10H, for text chat `simple_llm_chat` and `agent_tools_example`, plus a guide for Open WebUI with hailo-ollama. Not used: the examples are single Python programs, while hailo-ollama is a server that Open WebUI and other Ollama clients can use |
| [Hailo Community](https://community.hailo.ai) | Thread on the Open WebUI incompatibility, see [T-CA-01](#t-ca-01-open-webui-chat-messages-fail-with-a-connection-error) |

We follow the Raspberry Pi tutorial, because it is the documented path for the AI HAT+ 2 and uses the same 5.1.1 stack we stay on ([root README 2.3](../README.md#23-hailo-software-installation)).

### 1.2 Supported models

`hailo-ollama` lists the installed catalog with `curl --silent http://localhost:8000/hailo/v1/list`. Catalog of Hailo Gen-AI Model Zoo 5.1.1:

| Model | Parameters | Status on our setup |
|---|---|---|
| `deepseek_r1_distill_qwen:1.5b` | 1.5 B | Runs (REST API and Open WebUI) |
| `llama3.2:3b` | 3 B | Runs (REST API, [3.2](#32-results), and Open WebUI, 04.12.2026) |
| `qwen2.5-coder:1.5b` | 1.5 B | Runs (REST API, [3.2](#32-results)) |
| `qwen2.5-instruct:1.5b` | 1.5 B | Runs (REST API, [3.2](#32-results)) |
| `qwen2:1.5b` | 1.5 B | Runs (REST API, [3.2](#32-results)) |

Deviation: several community write-ups describe llama3.2 as the **1B** variant, but this Model Zoo version ships the **3B** variant.

### 1.3 Setup example with one model

Model: `deepseek_r1_distill_qwen:1.5b`. Follow [the LLM section of the Raspberry Pi AI documentation](https://www.raspberrypi.com/documentation/computers/ai.html#LLMs) end to end:

- [dependencies](https://www.raspberrypi.com/documentation/computers/ai.html#dependencies)
- starting hailo-ollama ([step 2](https://www.raspberrypi.com/documentation/computers/ai.html#step2-llm))
- the optional Open WebUI frontend ([step 4](https://www.raspberrypi.com/documentation/computers/ai.html#step4-llm))

The installation and the plain REST API worked exactly as documented. Only Open WebUI needed changes, listed below.

#### hailo-ollama and REST API (as documented)

The Hailo Gen-AI Model Zoo package installs `hailo-ollama`, an Ollama-API-compatible REST server on **port 8000**, plus the pre-compiled HEF models:

```bash
wget https://dev-public.hailo.ai/2025_12/Hailo10/hailo_gen_ai_model_zoo_5.1.1_arm64.deb
sudo dpkg -i hailo_gen_ai_model_zoo_5.1.1_arm64.deb

hailo-ollama
curl --silent http://localhost:8000/hailo/v1/list
```

Pull a model once, then chat through the REST API:

```bash
curl --silent http://localhost:8000/api/pull -H "Content-Type: application/json" \
  -d '{"model": "deepseek_r1_distill_qwen:1.5b", "stream": true}'

curl --silent http://localhost:8000/api/chat -H "Content-Type: application/json" \
  -d '{"model": "deepseek_r1_distill_qwen:1.5b", "messages": [{"role": "user", "content": "Translate to French: The cat is on the table."}]}'
```

This alone gives you a fully local chat assistant that works from the command line or from any script that speaks the Ollama API.

#### Open WebUI (browser chat UI)

Open WebUI does not run on the Python 3.13 shipped with Raspberry Pi OS trixie, so it runs in Docker. Both steps are on the same [Raspberry Pi page](https://www.raspberrypi.com/documentation/computers/ai.html#LLMs), in this order:

1. **Step 3. Install Docker (for Open WebUI):** adds Docker's apt repository and lets your user run containers ([Docker's Debian guide](https://docs.docker.com/engine/install/debian/) has the details). Continue only when the last command of that step, `docker run hello-world`, prints `Hello from Docker!`.
2. **Step 4. Install and use Open WebUI:** pulls the image and starts the container with `OLLAMA_BASE_URL=http://127.0.0.1:8000`, so Open WebUI talks directly to hailo-ollama. Then open `http://wiproraspai:8080` in the browser on the client.

**Before the first chat message:** disable *Builtin Tools* for every hailo-ollama model, as described in [T-CA-01, fix A](#t-ca-01-open-webui-chat-messages-fail-with-a-connection-error). Otherwise every chat message fails with `Open WebUI: Server Connection Error`. Details and the alternative (reverse proxy on port 8001, then `OLLAMA_BASE_URL=http://127.0.0.1:8001`): [T-CA-01](#t-ca-01-open-webui-chat-messages-fail-with-a-connection-error).

#### Deviations from the official documentation

Reference: [Raspberry Pi: AI software, LLM section](https://www.raspberrypi.com/documentation/computers/ai.html#LLMs).

| # | Docs say | Finding on our setup | Details |
|---|---|---|---|
| D2 | Open WebUI works with `OLLAMA_BASE_URL=http://127.0.0.1:8000` | Every chat message fails until *Builtin Tools* is disabled per model, or a proxy strips unsupported fields. The Hailo AI SW Suite User Guide 2026-10 shows the same command and does not mention this either (pp. 13, 17) | [T-CA-01](#t-ca-01-open-webui-chat-messages-fail-with-a-connection-error) |
| D3 | (community write-ups) llama3.2 1B | Model Zoo 5.1.1 ships llama3.2 **3B** | [1.2](#12-supported-models) |

Unrelated log noise while debugging: `KeyError: 'model'` in `run_initial_title_generation`, a known Open WebUI bug. Fix: disable title generation or Memory, see [T-CA-02](#t-ca-02-open-webui-title-generation-crashes).

**Tested with:** Raspberry Pi OS trixie, `hailo-h10-all` / HailoRT 5.1.1, Hailo Gen-AI Model Zoo 5.1.1, Open WebUI `main` image from September 2026 (v0.11.4), kernel 6.18.50+rpt-rpi-2712, September 2026. REST API retested 30.11.2026 with kernel 6.18.50+rpt-rpi-2712, and on 06.12.2026 with kernel 6.18.65+rpt-rpi-2712 (`deepseek_r1_distill_qwen:1.5b`, 249 tokens in 37.6 s). Retested on a new installation on 12.12.2026 with kernel 6.18.65+rpt-rpi-2712 and Open WebUI v0.14.0: REST API as documented (285 tokens, `total_duration` 42.7 s); chat messages in Open WebUI still fail until Builtin Tools is disabled, then they complete.

---

## 2. Integration of unsupported models

Chapter 2 lives in its own folder: [`build_hef/README.md`](build_hef/README.md).

| Section | Short result |
|---|---|
| [2.1 Research](build_hef/README.md#21-research) | LLMs need attention, a KV-cache and two network groups; the DFC reads ONNX, TFLite or TensorFlow 2 models in float32. Three candidate paths: the standard DFC flow, the community pipeline [hailo-10h-llm-compiler](https://github.com/l-nmch/hailo-10h-llm-compiler), or the official GenAI flow with LoRA, which only adapts Gen-AI Model Zoo models |
| [2.2 Our chosen model](build_hef/README.md#22-our-chosen-model) | DistilGPT2 (`64.tflite`), because it ships with a fixed input length |
| [2.3 Compile to `.hef`](build_hef/README.md#23-compile-to-hef) | Fails at parsing: the parser cannot map attention from the TFLite file, see [T-CA-03](#t-ca-03-dfc-parser-crashes-on-distilgpt2) |
| [2.4 Integration of the compiled `.hef`](build_hef/README.md#24-integration-of-the-compiled-hef) | Not reached. The community pipeline needs DFC/HailoRT 5.3.0, we stay on 5.1.1 ([root README 2.3](../README.md#23-hailo-software-installation)) |

---

## 3. Measurements

### 3.1 Method and test setup

- **Done:** one request via `curl` against the REST API (section 1.3), model `deepseek_r1_distill_qwen:1.5b`, translation prompt, no concurrent load. Tokens per second = generated tokens ÷ end-to-end time of the reply.
- **All models (30.11.2026):** [`code/benchmark_llm.py`](code/benchmark_llm.py) sends the same three prompts to every catalog model through `/api/chat` without streaming: an English explanation ("Explain in three sentences what an edge AI accelerator is."), a translation ("Translate to French: The cat is on the table.") and a German question (three advantages of a local language model). Before the prompts, one warm-up request loads the model. Per request the script records the end-to-end time, `eval_count` from the hailo-ollama reply, temperature and `get_throttled` (`vcgencmd`), and the average CPU load and RAM use from the Netdata API (`http://localhost:19999`, see [root README 2.6](../README.md#26-monitoring-dashboard-netdata)). One run per model and prompt.
- Tokens per second = `eval_count` ÷ end-to-end time. The time includes reading the prompt, so short replies (7 tokens) give lower values.
- Limits: one run only; hailo-ollama returns no `eval_duration`; Netdata stores one value per second, so the CPU value of a request of 1 to 2 s rests on one or two values. Reply quality was judged only from the start of each reply (first 200 characters in the CSV).
- Results are qualitative and are not compared with other capabilities.

**Run the measurement.** The repository stays on your local computer (the client), as in [root README 2.7](../README.md#27-persistent-system-log-deviation-from-the-default), option A. Copy the folders `code/` and `proxy/` to the Pi, then start the script there while hailo-ollama is running. Without `--models` it measures every model from `/hailo/v1/list`, so pull them first (section 1.3). The script writes `llm_results_<date>.csv` next to itself, in `code/`.

```bash
# on the client, in the root folder of the repository
ssh wiprouser@wiproraspai "mkdir -p ~/Documents/Capabilities/Conversational_AI"
rsync -av conversational-ai/code conversational-ai/proxy wiprouser@wiproraspai:~/Documents/Capabilities/Conversational_AI/

# on the Pi
cd ~/Documents/Capabilities/Conversational_AI
python3 code/benchmark_llm.py                                      # all pulled models
python3 code/benchmark_llm.py --models deepseek_r1_distill_qwen:1.5b   # one model only
```

### 3.2 Results

| Metric | Official model | External model | Conditions |
|---|---|---|---|
| Inference speed | ~6.5 tokens/s (169 tokens in 25.9 s) | not pursued | `deepseek_r1_distill_qwen:1.5b`, single request via `curl`, no concurrent load, translation prompt |
| Response latency | ~25.9 s end-to-end for the reply above; not measured separately | not pursued | same test |
| First request after start (model load) | 54.6 s for a 646-byte reply; the next request took 16.5 s for an 884-byte reply | not pursued | `deepseek_r1_distill_qwen:1.5b`, `/api/chat` without streaming, same prompt twice, 30.11.2026 |
| CPU load | Differs by model, about 1 % to 100 %, see the table below | – | Netdata |
| Memory usage (RAM of the Pi) | About 1520 to 1620 MiB for all models, see the table below | – | Netdata |
| Temperature | 46.1 to 49.9 °C, `get_throttled` always 0x0 | – | `vcgencmd`, all requests of 30.11.2026 |
| Stability | 20 requests to five models in about 17 min without an error or a restart of hailo-ollama | – | `benchmark_llm.py`, 30.11.2026 |

**All catalog models** (`benchmark_llm.py`, 30.11.2026, kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, Gen-AI Model Zoo 5.1.1):

| Model | First request incl. model load | Tokens/s (English explanation / German question) | CPU load during requests | RAM used (Pi) | Translation (start of reply) | German answer (start of reply) |
|---|---|---|---|---|---|---|
| `deepseek_r1_distill_qwen:1.5b` | 39.9 s (161 tokens) | 6.6 / 6.5 | about 1 % | about 1520 MiB | Reasoning text instead of the translation ("Alright, I need to translate ...") | Starts with reasoning text, incoherent German |
| `llama3.2:3b` | 178.0 s (357 tokens) | 2.6 / 2.6 | about 1 % | about 1530 MiB | "Le chat est sur la table." plus a note in English | Coherent list; typo "Datensch" |
| `qwen2.5-coder:1.5b` | 26.9 s (107 tokens) | 7.8 / 8.0 | 35 to 100 % | about 1530 MiB | "La chat est sur la table." (wrong article) | Grammatical, content partly wrong |
| `qwen2.5-instruct:1.5b` | 24.0 s (74 tokens) | 6.7 / 6.8 | 54 to 83 % | about 1540 MiB | "Le chat est sur la table." plus a wrong explanation in French | Coherent list |
| `qwen2:1.5b` | 25.3 s (105 tokens) | 7.9 / 8.0 | 56 to 75 % | about 1535 MiB | "Le chat est sur la table." | Grammatical, content wrong ("Kosten-Verschleierung") |

- The first request includes loading the model and generating the reply, so the load time alone is not known. The pull before it took 2 to 100 s per model.
- RAM use on the Pi stays at about 1520 to 1620 MiB for all models, including the 3 B model. **Assumption:** the model weights are held in the 8 GB memory of the AI HAT+ 2, not in the RAM of the Pi. This fits the Hailo documentation: the Hailo-10H has direct access to its own DRAM, which lets it run larger models (DFC User Guide 5.1.0, section 1.4.2). We did not measure the memory use on the module.
- CPU load differs between model families: about 1 % for `deepseek_r1_distill_qwen` and `llama3.2`, 35 to 100 % for the three Qwen 2 models. We did not investigate the cause.
- Raw data: `llm_results_20261130_1934.csv`, written by the script on the Pi.

---

## 4. Troubleshooting for chapters 1 and 2

| ID | Issue | Chapter |
|---|---|---|
| T-CA-01 | Open WebUI chat messages fail with a connection error | 1.3 |
| T-CA-02 | Open WebUI title generation crashes | 1.3 |
| T-CA-03 | DFC parser crashes on DistilGPT2 | 2.3 |

### T-CA-01 Open WebUI chat messages fail with a connection error

**Symptom:** with `OLLAMA_BASE_URL=http://127.0.0.1:8000`, as in the official guide, and the default model settings, listing and pulling models in Open WebUI works, and direct `curl` calls against hailo-ollama work too. But **every chat message sent through Open WebUI fails** with `Open WebUI: Server Connection Error`. The official docs and the community guides for AI HAT+ 2 with Open WebUI do not mention this (as of September 2026), and neither does the [Open WebUI guide in hailo-apps](https://github.com/hailo-ai/hailo-apps/blob/main/hailo_apps/python/gen_ai_apps/hailo_ollama/README.md) (checked 30.11.2026).

**Cause:** hailo-ollama is built on the C++ framework oat++ and only parses a minimal subset of the Ollama chat API: `model`, `messages`, `prompt` and `stream`. Any further field, even a standard optional Ollama field such as `keep_alive`, makes it fail:

```
server=oatpp/1.4.0
code=500
description=Internal Server Error
stacktrace:
  - [oatpp::data::mapping::TreeToObjectMapper::mapPrimitive()]: Value is NOT a Primitive type
  - [ApiController]: Error processing request
```

The request is rejected while the body is deserialized: hailo-ollama logs no `handle_completion` or `GenerationThread` line for it, so it never reaches the generation logic.

Open WebUI always sends further fields, at least `keep_alive`, regardless of the setting *Settings → General → Advanced Parameters → Keep Alive* (leaving it at "Default" has no effect). Isolated with direct `curl` calls against hailo-ollama:

| Request body | Result |
|---|---|
| `{model, messages}` | 200 OK |
| `{model, messages, options: {}}` | 200 OK |
| `{model, messages, keep_alive: "5m"}` | **500** |
| `{model, messages, options: {}, keep_alive: "5m"}` | **500** |
| Real Open WebUI request body with only `keep_alive` removed | **still 500** |

An empty `options` object alone is accepted, but Open WebUI also sends a populated `options` object and other fields. The exact set depends on the model settings, in particular on whether **Builtin Tools** is enabled. Inconsistent `keep_alive` handling in Open WebUI is also reported in [issue #11694](https://github.com/open-webui/open-webui/issues/11694), without reference to hailo-ollama.

There are two fixes. We recommend the first one, because it needs no extra component.

**Fix A (recommended): disable Builtin Tools for the model.** The Hailo Community thread [hailo-ollama return type unsuitable for Open WebUI](https://community.hailo.ai/t/hailo-ollama-return-type-unsuitable-for-open-webui/19327) pointed us to this solution.

1. Click your user name in the bottom left corner and choose **Settings**.
2. In the left menu, under **AI**, choose **Models**. The list shows every model pulled in hailo-ollama.
3. Click the pencil icon (edit) next to the model.
4. Open the row **Builtin Tools** (by default it lists tools such as *Time & Calculation, Ask User, Memory*) and switch off **every** toggle, until the row shows **None**.
5. Click **Save & Update** at the bottom of the page.
6. Repeat steps 3 to 5 for every other hailo-ollama model you pulled.

Menu path as of Open WebUI v0.14.0 (`main` image, 12.12.2026). In v0.11.4 (September 2026) the same setting was under **Admin Panel → Settings → Models**.
3. Repeat for every catalog model you want to use in Open WebUI.

With Builtin Tools disabled, Open WebUI sends a request that hailo-ollama accepts, so Open WebUI talks to hailo-ollama directly on port 8000 without a proxy. Why we prefer this over the proxy:

- No additional process or systemd service to run and maintain.
- One fewer hop and no custom code in the request path.
- The setting is stored in the Open WebUI data volume (`open-webui`) and survives container restarts.

Trade-off: Open WebUI's builtin tools (for example web search or other built-in tool calls) are not available for these models. The small 1.5–3 B models on the Hailo-10H do not handle tool calling reliably anyway (**assumption**, not tested), so in practice nothing is lost.

**Fix B (alternative): reverse proxy that strips unsupported fields.** Use this if you want to keep the Open WebUI model settings untouched, or if another client sends fields that hailo-ollama cannot parse. The proxy whitelists fields instead of removing only `keep_alive`, so it works regardless of what the client sends.

[`proxy/hailo_ollama_proxy.py`](proxy/hailo_ollama_proxy.py) uses the Python standard library only and listens on port 8001. It forwards everything unchanged, except `/api/chat` and `/api/generate`, where it reduces the JSON body to `model`, `messages`, `prompt` and `stream`. Streaming responses (NDJSON) are relayed chunk by chunk instead of buffered, and every connection is closed afterwards (`Connection: close`), because the proxy does not implement chunked transfer encoding on the outgoing side.

```bash
# on the Pi, after copying the folder as in 3.1
cd ~/Documents/Capabilities/Conversational_AI
python3 proxy/hailo_ollama_proxy.py
# Listening on 0.0.0.0:8001, forwarding to 127.0.0.1:8000, ...
```

Then start Open WebUI as in step 4 of the [Raspberry Pi page](https://www.raspberrypi.com/documentation/computers/ai.html#LLMs), but with `OLLAMA_BASE_URL=http://127.0.0.1:8001`. If the container already exists, remove it first with `docker rm -f open-webui`; the chat history stays in the volume `open-webui`.

The proxy runs in the foreground and stops at a reboot. To keep it running, start it as a systemd service. We did not do this, because fix A needs no proxy.

**Verification (both fixes):** a chat message sent in Open WebUI completes, and the streamed tokens appear in the chat window.

**Tested with:** `hailo-h10-all` / HailoRT 5.1.1, Hailo Gen-AI Model Zoo 5.1.1, Open WebUI `main` image from September 2026 (v0.11.4), Raspberry Pi OS trixie, kernel 6.18.50+rpt-rpi-2712, September 2026.

### T-CA-02 Open WebUI title generation crashes

**Symptom:** while debugging T-CA-01, this traceback appears in the Open WebUI logs:

```
KeyError: 'model'
  File ".../open_webui/main.py", ... run_initial_title_generation
  File ".../open_webui/utils/middleware.py", ... background_tasks_handler
```

**Cause:** a known Open WebUI bug ([#30339](https://github.com/open-webui/open-webui/issues/30339)). It happens when a task model for title generation, title generation itself and the Memory feature are all enabled. It only breaks the background title task, not the chat answer, and it is **not** the cause of T-CA-01. It does clutter the logs and can mislead debugging.

**Fix:** disable title generation or Memory in Open WebUI.

**Verification:** the traceback no longer appears in `docker logs open-webui`.

**Tested with:** Open WebUI v0.11.4, September 2026.

### T-CA-03 DFC parser crashes on DistilGPT2

**Symptom:** `hailo parser tf distilgpt2_64.tflite --hw-arch hailo10h --har-path distilgpt2.har` aborts ([2.3, step 5](build_hef/README.md#23-compile-to-hef)):

```
.../tflite_translator.py, line 164: create_layer_from_vertex(LayerType.dense, vertex)
.../tflite_layer_creator.py, line 389, in _create_dense_layer
    kernel = np.transpose(vertex_kernel, [1, 0])
ValueError: axes don't match array
```

**Cause:** the parser maps every TFLite `FULLY_CONNECTED` operator to a Hailo `dense` layer and reads its weights as a constant from the file. In a transformer, attention multiplies two **computed** tensors (Q·Kᵀ and attention·V), so for these operators no constant exists. Counted with [`check_fc.py`](build_hef/check_fc.py):

```
FULLY_CONNECTED with constant weights:  25
FULLY_CONNECTED with computed input:    144
Examples constant: [(12, '.../h_._0/attn/c_attn/MatMul/...', [2304, 768]), ...]
Examples computed: [(61, '.../h_._0/attn/MatMul_b0/slice_b/reshape', [64, 64]), ...]
```

- **25 constant:** trained weights, 4 per layer (QKV, attention projection, 2× MLP) × 6 layers + `lm_head`.
- **144 computed:** attention unrolled per head, 6 layers × 12 heads × 2 (Q·Kᵀ and attention·V). The second input has no values in the file; it is computed at runtime.
- The first computed one is operator 61 (layer 0, head 0); the constant ones before it pass. The crash is therefore at the first attention multiplication. **Assumption** (strongly indicated): the log does not print the layer name.

**Fix:** none with the standard DFC flow and a TFLite file. Cutting the graph (as after the last convolutions for NanoDet) does not help, because attention is in every layer. Even a successful parse would leave a model without KV-cache input that hailo-ollama cannot serve. The only known alternative is the LLM flow of [hailo-10h-llm-compiler](https://github.com/l-nmch/hailo-10h-llm-compiler), which needs the 5.3.0 stack ([2.4](build_hef/README.md#why-we-stop-here)).

Limits of this finding: tested with DFC 5.1.0 and a TFLite export only. The DFC User Guide 5.1.0 maps TFLite `FULLY_CONNECTED` only to a dense layer with constant weights (p. 70). For ONNX it lists MatMul between two computed tensors and multi-head attention (p. 74). We did not try an ONNX export.

**Tested with:** DFC 5.1.0 in `hailo-dfc:5.1.0` (Ubuntu 24.04, Python 3.12, CUDA 12.5.1), Garuda Linux host (i7-4790, 31 GB RAM, GTX 1070), `distilbert/distilgpt2` `64.tflite`, 29.10.2026.

---

## 5. Implementation effort, limits and conclusion

### Effort

We rate the effort of each part on three levels. The rating is our own expert estimate as the people who did the work. Expert estimation is the most common way to estimate software effort, and formal models are not clearly more accurate ([Jørgensen, 2004](https://doi.org/10.1016/S0164-1212(02)00156-5)). A part gets the highest level for which at least one criterion applies.

| Criterion | Low | Medium | High |
|---|---|---|---|
| Instructions | Official steps work as documented | Official steps must be changed or extended | No instructions available, own way worked out |
| Infrastructure | Raspberry Pi with software from official instructions | Additional software not covered by official instructions | Second computer for compiling (for example an x86 host with the Dataflow Compiler) |
| Own code | None | Own scripts | Own post-processing of the model |

- hailo-ollama and REST API (**Low**): the Raspberry Pi tutorial works as documented.
- Open WebUI (**Medium**): Docker as in the Raspberry Pi tutorial, but every chat message fails until *Builtin Tools* is disabled per model. Finding the cause took a debugging round with `curl` (T-CA-01). The proxy (fix B, own script) was our first workaround; the simpler setting (fix A) came later from the Hailo Community thread.
- Measurements (**Medium**): own script [`code/benchmark_llm.py`](code/benchmark_llm.py).
- External model (**High**): no instructions for the 5.1.1 stack, compile attempt with DistilGPT2 on an x86 host stopped at parsing; the community path was evaluated but not run (chapter 2).

### Limits

- Ready-to-use models in Gen-AI Model Zoo 5.1.1 have 1.5–3 B parameters. This is the range of the pre-compiled HEFs of this version, not a setting. Later releases add larger models such as `qwen3:4b` (AI SW Suite User Guide 2026-10, p. 6). **Assumption:** they need a newer HailoRT than 5.1.1.
- hailo-ollama tolerates only a minimal subset of the Ollama API. Open WebUI works only with **Builtin Tools disabled** for the model, or with the proxy in front. Other clients that send `keep_alive` or a populated `options` object need the proxy. Later Gen-AI Model Zoo releases add Ollama-compatible tool calling to hailo-ollama (AI SW Suite User Guide 2026-10, p. 6); whether this removes the need to disable Builtin Tools is not tested.
- With the supported Raspberry Pi stack (5.1.1), we did not get an external LLM compiled for the Hailo-10H (TFLite export fails at parsing, ONNX not tried, the only known end-to-end path needs 5.3.0). Revisit once Raspberry Pi ships a newer `hailo-h10-all`.
- One capability at a time: while hailo-ollama has a model loaded, a second process cannot open the Hailo-10H. Our object detection benchmark ([`benchmark_video.py`](../object-detection/code/README.md), Picamera2 `Hailo` class, `yolov8m_h10`) stopped with `HAILO_OUT_OF_PHYSICAL_DEVICES` (error 74), while hailo-ollama answered normally. With hailo-ollama running but no model loaded, the same benchmark ran at 33.6 fps. The HailoRT User Guide 5.1.0 (section 6.8, Hailo Developer Zone) states that multi-process support is enabled by default on the Hailo-10H. **Assumption, not tested:** both processes would have to create their virtual device with the same group ID. Stop hailo-ollama (`pkill hailo-ollama`) before you run another capability. Tested 30.11.2026, kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1.
- The guide was tested with the versions in the *Tested with* lines. The official documentation and tools changed during the project, and later versions may behave differently.

### Conclusion

Of the five catalog models, `llama3.2:3b` gave the most coherent German answer and a correct translation, but at about 2.6 tokens/s, a third of the speed of the 1.5 B models. `deepseek_r1_distill_qwen:1.5b` puts its reasoning text into the reply, which makes it unsuitable for short answers. These ratings rest on one run with three prompts each (3.2).

Usable for lightweight, fully offline chat, for example classroom demos of edge inference or a privacy-sensitive assistant for short interactions. Setup on the command line is standard; a browser UI needs one setting change in Open WebUI, with a reverse proxy as an alternative. Expect much lower throughput and much smaller models than a cloud LLM or a desktop GPU. The capability suits short interactions and demos, not long or latency-sensitive conversations.

---

## 6. References

**Official documentation**
- Raspberry Pi Ltd.: AI software, LLM section. https://www.raspberrypi.com/documentation/computers/ai.html#LLMs
- Docker Engine on Debian. https://docs.docker.com/engine/install/debian/
- Hailo Model Zoo GenAI. https://github.com/hailo-ai/hailo_model_zoo_genai
- Hailo Dataflow Compiler User Guide, release 5.1.0, section 1.4.2 (Hailo-10 with own DRAM), pp. 70 and 74 (supported TFLite and ONNX layers). Hailo Developer Zone, sign-in required: https://hailo.ai/developer-zone/documentation/?product=accelerators&device=hailo_10h&category=sw
- Hailo AI SW Suite User Guide, release 2026-10, pp. 6, 13, 17 (Open WebUI command, tool calling in later releases). Hailo Developer Zone, sign-in required
- hailo-apps. https://github.com/hailo-ai/hailo-apps · installation guide: https://github.com/hailo-ai/hailo-apps/blob/main/doc/user_guide/installation.md
- Hailo Blog: Bringing Generative AI to the Edge: LLM on Hailo-10H. https://hailo.ai/blog/bringing-generative-ai-to-the-edge-llm-on-hailo-10h/

**Repositories and issues**
- Open WebUI, issue #30339 (title generation `KeyError`). https://github.com/open-webui/open-webui/issues/30339
- Open WebUI, issue #11694 (`keep_alive` handling). https://github.com/open-webui/open-webui/issues/11694
- l-nmch/hailo-10h-llm-compiler (unofficial). https://github.com/l-nmch/hailo-10h-llm-compiler
- distilbert/distilgpt2 (Hugging Face). https://huggingface.co/distilbert/distilgpt2

**Forum threads (Hailo Community)**
- hailo-ollama return type unsuitable for Open WebUI. https://community.hailo.ai/t/hailo-ollama-return-type-unsuitable-for-open-webui/19327
- I compiled an LLM for the hailo-10h (24.08.2026). https://community.hailo.ai/t/i-compiled-an-llm-for-the-hailo-10h/19685
- Bug report: Gen-AI Model Zoo 5.3.0 uninstallable on Raspberry Pi with Hailo-10H (03.05.2026). https://community.hailo.ai/t/bug-report-hailo-gen-ai-model-zoo-5-3-0-uninstallable-on-raspberry-pi-with-hailo-10h/19226
- Hailo-10H working on kernel 6.18.34 (RPi 5) using PR #52 + HailoRT 5.3.0. https://community.hailo.ai/t/hailo-10h-working-on-kernel-6-18-34-rpi-5-using-pr-52-hailort-5-3-0/19511
