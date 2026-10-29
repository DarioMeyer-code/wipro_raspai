# Conversational AI (local chat LLM)

Fully offline text chat with a language model running on the Hailo-10H. You can use it through the Ollama-compatible REST API of `hailo-ollama` or through Open WebUI in the browser.

Prerequisite: the general setup from the [root README](../README.md#3-setup) is complete and `hailortcli fw-control identify` reports `HAILO10H`.

| File | Purpose |
|---|---|
| [`build_hef_fromExternalModel/`](build_hef_fromExternalModel/README.md) | External LLMs: DFC experiment with DistilGPT2, options and plan |
| [`proxy/hailo_ollama_proxy.py`](proxy/hailo_ollama_proxy.py) | Optional reverse proxy that makes Open WebUI work with hailo-ollama (alternative to [disabling Builtin Tools](#fix-recommended-disable-builtin-tools-for-the-model)) |

## Use case

You send a text prompt and receive a streamed text response, without an internet connection. Typical uses are a classroom demo of edge inference or a privacy-sensitive assistant for short interactions. No extra hardware beyond the Pi 5 and the AI HAT+ 2 is needed, and the capability is used entirely over the network (Tailscale).

## Official model

Follow [the LLM section of the Raspberry Pi AI documentation](https://www.raspberrypi.com/documentation/computers/ai.html#LLMs) end to end:

- [dependencies](https://www.raspberrypi.com/documentation/computers/ai.html#dependencies)
- starting hailo-ollama ([step 2](https://www.raspberrypi.com/documentation/computers/ai.html#step2-llm))
- the optional Open WebUI frontend ([step 4](https://www.raspberrypi.com/documentation/computers/ai.html#step4-llm))

On our setup, the installation and the plain REST API worked exactly as documented. This section only adds the installed model catalogue and the fix needed for Open WebUI.

### hailo-ollama and the model catalogue

The Hailo Gen-AI Model Zoo package installs `hailo-ollama`, an Ollama-API-compatible REST server on **port 8000**, plus pre-compiled HEF models:

```bash
wget https://dev-public.hailo.ai/2025_12/Hailo10/hailo_gen_ai_model_zoo_5.1.1_arm64.deb
sudo dpkg -i hailo_gen_ai_model_zoo_5.1.1_arm64.deb

hailo-ollama
curl --silent http://localhost:8000/hailo/v1/list
```

Catalogue in version 5.1.1:

- `deepseek_r1_distill_qwen:1.5b`
- `llama3.2:3b`
- `qwen2.5-coder:1.5b`
- `qwen2.5-instruct:1.5b`
- `qwen2:1.5b`

Deviation: several community write-ups describe llama3.2 as the **1B** variant, but this Model Zoo version ships the **3B** variant.

Pull a model once, then chat through the REST API:

```bash
curl --silent http://localhost:8000/api/pull -H "Content-Type: application/json" \
  -d '{"model": "deepseek_r1_distill_qwen:1.5b", "stream": true}'

curl --silent http://localhost:8000/api/chat -H "Content-Type: application/json" \
  -d '{"model": "deepseek_r1_distill_qwen:1.5b", "messages": [{"role": "user", "content": "Translate to French: The cat is on the table."}]}'
```

This alone gives you a fully local chat assistant that works from the command line or from any script that speaks the Ollama API.

### Open WebUI (browser chat UI)

Open WebUI does not run on the Python 3.13 shipped with Raspberry Pi OS trixie, so it has to run in Docker. Install Docker with [Docker's official Debian guide](https://docs.docker.com/engine/install/debian/), not the shorter version referenced from the Raspberry Pi page. Then allow your user to run containers:

```bash
sudo groupadd docker
sudo usermod -aG docker $USER
newgrp docker
docker run hello-world
```

Start Open WebUI and point it directly at hailo-ollama on port 8000:

```bash
docker pull ghcr.io/open-webui/open-webui:main
docker run -d -e OLLAMA_BASE_URL=http://127.0.0.1:8000 \
  -v open-webui:/app/backend/data --name open-webui \
  --network=host --restart always ghcr.io/open-webui/open-webui:main
```

Open `http://wiproraspai:8080` in the browser.

**Important:** before the first chat message, disable **Builtin Tools** for every hailo-ollama model, as described in the [fix below](#fix-recommended-disable-builtin-tools-for-the-model). Otherwise every chat message fails. If you use the [reverse proxy variant](#alternative-reverse-proxy-that-strips-unsupported-fields) instead, set `OLLAMA_BASE_URL=http://127.0.0.1:8001`.

### Problem: "Open WebUI: Server Connection Error" on every chat message (T-02)

**Symptom:** with `OLLAMA_BASE_URL=http://127.0.0.1:8000`, as in the official guide, and the default model settings, listing and pulling models in Open WebUI works, but **every chat message fails** with `Open WebUI: Server Connection Error`. The official docs and the community guides for AI HAT+ 2 with Open WebUI do not mention this (as of September 2026).

**Cause:** hailo-ollama is built on the C++ framework oat++ and only parses a minimal subset of the Ollama chat API: `model`, `messages`, `prompt` and `stream`. Open WebUI always sends further fields, at least `keep_alive`, regardless of the setting *Settings → General → Advanced Parameters → Keep Alive*. hailo-ollama rejects the request before it reaches the generation logic:

```
server=oatpp/1.4.0
code=500
description=Internal Server Error
[oatpp::data::mapping::TreeToObjectMapper::mapPrimitive()]: Value is NOT a Primitive type
```

Isolated with direct `curl` calls against hailo-ollama:

| Request body | Result |
|---|---|
| `{model, messages}` | 200 OK |
| `{model, messages, options: {}}` | 200 OK |
| `{model, messages, keep_alive: "5m"}` | **500** |
| `{model, messages, options: {}, keep_alive: "5m"}` | **500** |

An empty `options` object alone is accepted. Open WebUI, however, also sends a populated `options` object. The exact set of fields Open WebUI adds depends on the model settings, in particular on whether its **Builtin Tools** are enabled (see the fix below).

There are two ways to fix this. We recommend the first one, because it needs no extra component.

#### Fix (recommended): disable Builtin Tools for the model

The problem is also discussed in the Hailo Community thread [hailo-ollama return type unsuitable for Open WebUI](https://community.hailo.ai/t/hailo-ollama-return-type-unsuitable-for-open-webui/19327), which pointed us to this solution.

In Open WebUI, open the **Admin Panel → Settings → Models**, edit the hailo-ollama model and **disable *Builtin Tools***, then save. Repeat this for every model from the catalogue that you want to use in Open WebUI.

With Builtin Tools disabled, Open WebUI sends a request that hailo-ollama accepts, so Open WebUI can talk to hailo-ollama directly on port 8000 (`OLLAMA_BASE_URL=http://127.0.0.1:8000`) without a proxy in between.

**Why this is preferred over the proxy:**

- No additional process or systemd service to run and maintain.
- One fewer hop and no custom code in the request path.
- The setting is persisted in the Open WebUI data volume (`open-webui`) and survives container restarts.

**Trade-off:** Open WebUI's builtin tools (for example web search or other built-in tool calls) are not available for these models. The small 1–3 B models on the Hailo-10H do not handle tool calling reliably anyway, so in practice nothing is lost.

**Verification:** a chat message sent in Open WebUI completes, and the streamed tokens appear in the chat window.

#### Alternative: reverse proxy that strips unsupported fields

Use this variant if you want to keep the Open WebUI model settings untouched, or if another client sends fields that hailo-ollama cannot parse. Because the proxy whitelists fields instead of removing only `keep_alive`, it works regardless of what the client sends.

[`proxy/hailo_ollama_proxy.py`](proxy/hailo_ollama_proxy.py) uses the Python standard library only and listens on port 8001. It forwards everything unchanged, except `/api/chat` and `/api/generate`, where it reduces the JSON body to `model`, `messages`, `prompt` and `stream`. Streaming responses are relayed chunk by chunk, and every connection is closed afterwards (`Connection: close`), because the proxy does not implement chunked transfer encoding on the outgoing side.

```bash
python3 proxy/hailo_ollama_proxy.py
# Listening on 0.0.0.0:8001, forwarding to 127.0.0.1:8000, ...
```

Then start Open WebUI with `OLLAMA_BASE_URL=http://127.0.0.1:8001`, as shown above.

**Verification:** a chat message sent in Open WebUI completes, and the streamed tokens appear in the chat window.

**TODO (only for the proxy variant):** run the proxy as a systemd service so that it survives reboots (and document the unit file here).

**Tested with:** hailo-h10-all / HailoRT 5.1.1, Hailo Gen-AI Model Zoo 5.1.1, Open WebUI `main` image from September 2026 (v0.11.4), Raspberry Pi OS trixie.

#### Unrelated: `KeyError: 'model'` in `run_initial_title_generation`

This traceback can appear in the same logs while you debug the problem above. It is a known Open WebUI bug ([#30339](https://github.com/open-webui/open-webui/issues/30339)). It happens when a task model for title generation, title generation itself and the Memory feature are all enabled. Disable title generation or Memory. It only affects the background title task, not the chat answer.

## External model

Documented separately in [build_hef_fromExternalModel/README.md](build_hef_fromExternalModel/README.md).

- The standard DFC flow used for object detection does **not** work for LLMs: tested with DistilGPT2 (TFLite), the parser fails on the attention layers.
- Planned path: the community pipeline [hailo-10h-llm-compiler](https://github.com/l-nmch/hailo-10h-llm-compiler) (DFC 5.3.0) with `TinyStories-LLaMA2-25M`. A model registered in hailo-ollama appears in Open WebUI without extra code.

**TODO:** clarify HailoRT 5.3 availability for the Pi, then compile, deploy and measure.

## Measurements

| Metric | Official model | External model | Conditions |
|---|---|---|---|
| Inference speed | ~6.5 tokens/s (169 tokens in 25.9 s) | not tested | `deepseek_r1_distill_qwen:1.5b`, single request via `curl`, no concurrent load, translation prompt |
| Response latency | ~25.9 s end-to-end for the reply above; not measured separately | not tested | same test |
| CPU load | **TODO** | – | Netdata, see [root README 3.6](../README.md#36-monitoring-dashboard-netdata) |
| Memory usage | **TODO** | – | |
| Temperature | **TODO** | – | `vcgencmd measure_temp` |
| Stability over time | **TODO** (only a single successful end-to-end test so far) | – | |

**TODO:** measure all five catalogue models with the same prompt set.

## Limits

- Ready-to-use models are capped at about 1–3 B parameters. This is the practical ceiling of the pre-compiled HEFs, not a setting.
- hailo-ollama tolerates only a minimal subset of the Ollama API. Open WebUI works only with **Builtin Tools disabled** for the model (or with the proxy in front). Other clients that send `keep_alive` or a populated `options` object need the proxy.
- **TODO:** behaviour when the vision capability uses the Hailo at the same time.

## Verdict

Usable for lightweight, fully offline chat, for example classroom demos of edge inference or a privacy-sensitive assistant for short interactions. Setup effort is standard on the command line. A browser UI needs one setting change in Open WebUI (disable Builtin Tools per model); a reverse proxy is available as an alternative. Expect much lower throughput and much smaller models than a cloud LLM or a desktop GPU. The capability suits short interactions and demos, not long or latency-sensitive conversations.
