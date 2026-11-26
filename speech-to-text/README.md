# Speech-to-Text

## 0. Description and overview

Offline transcription of spoken language into text, with the Whisper model running on the Hailo-10H of the AI HAT+ 2. Audio comes from a WAV file or from the USB speakerphone Jabra SPEAK 510; no internet connection is needed for the transcription.

**Use case:** you record a short voice note or dictation (German or English) with the Jabra SPEAK 510 and get the text back on the Pi, for example to file notes from a meeting or a lab session without sending audio to a cloud service. Extra hardware: Jabra SPEAK 510 (USB).

**Status (19.11.2026):** the official model Whisper-Base runs with the official hailo-apps example `simple_whisper_chat`, on the sample file shipped with it and on an own English recording with the Jabra SPEAK 510. Our script [`code/stt_file.py`](code/README.md) adds language selection and a web UI; German runs with it on the command line, the web UI is not tested yet. Open: web UI, the second official app `speech_recognition`, the external model and the measurements.

Prerequisites: the general setup from the [root README](../README.md#2-setup) is complete, and hailo-apps is installed as described in [object-detection, 1.3](../object-detection/README.md#hailo-apps-hailo-apps) (`~/Documents/Capabilities/hailo-apps`, venv `venv_hailo_apps`).

| Path | Status |
|---|---|
| Officially supported models (chapter 1) | Whisper-Base runs with `simple_whisper_chat` on the sample file and on an own English recording. German runs with our script (command line). Web UI and `speech_recognition` (Whisper tiny/base) are not tested yet |
| Unsupported model (chapter 2) | QuartzNet 15x5 German: recognises German on the CPU, but cannot be compiled completely for the Hailo-10H. Blocks 1 to 12 and the output stage compile in parts (138 of 171 convolutions); blocks 13 to 15 crash the compiler even one by one. Not pursued further |
| Measurements (chapter 3) | Not started; one end-to-end run with the sample file, one English and one German sentence recorded with the Jabra |

| Folder / file | Content |
|---|---|
| [`code/`](code/README.md) | Our script `stt_file.py`: language selection, timing, word error rate, web UI |

### Hardware: microphone

No audio HAT is needed. The Jabra SPEAK 510 is detected without a driver (checked 11.10.2026):

```bash
arecord -l                          # Jabra appears as card 2
cat /proc/asound/card2/stream0      # capture: 16 kHz, mono only
```

- Capture is 16 kHz mono only. Whisper expects 16 kHz mono input, so no resampling is needed.
- Playback with `aplay -D plughw:2,0` plays too fast. Use `pw-play` (PipeWire), which plays at the correct speed.

---

## 1. Officially supported models (AI HAT+ 2)

### 1.1 Research

| Source | What it offers for this capability |
|---|---|
| [Raspberry Pi: AI software](https://www.raspberrypi.com/documentation/computers/ai.html) | Nothing. The page covers vision models and LLMs only (accessed 29.10.2026) |
| [Hailo Model Zoo GenAI](https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst) | Pre-compiled Whisper models for the Hailo-10H. Version 5.1.x contains Whisper-Base only; Whisper-Tiny and Whisper-Small need HailoRT 5.2.0 or newer (see 1.2) |
| [hailo-apps](https://github.com/hailo-ai/hailo-apps) | Four applications that use Whisper on the Hailo-10H: `simple_whisper_chat` (transcribes a WAV file), `voice_assistant` (Whisper, LLM and Piper TTS), `v2a_demo` (wake word, Whisper, tool selection, LLM, TTS) and `speech_recognition` (microphone loop with separate encoder and decoder HEFs). The first three use the `Speech2Text` API of HailoRT, the last one the `InferModel` API |
| [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO10H/HAILO10H_audio_classification.rst) | No speech-to-text model. The only audio model for the Hailo-10H is `yamnet` (audio event classification, Model Zoo v5.5.0) |
| [Hailo Community](https://community.hailo.ai) | Reports on transcription quality of Whisper-Base and on Whisper-Small ignoring the language parameter, see [5](#5-implementation-effort-and-conclusion) |

We start with `simple_whisper_chat`, because it is the smallest official Whisper example (one Python file), needs only `numpy` and the system package `hailo_platform`, and runs the model of the Gen-AI Model Zoo. Hailo tested the `Speech2Text` path with Whisper-Base on "HailoRT 5.1.1 (the Raspberry Pi `apt` packages)" ([`v2a_demo` README](https://github.com/hailo-ai/hailo-apps/tree/main/hailo_apps/python/gen_ai_apps/v2a_demo)), which is the stack we stay on ([root README 2.3](../README.md#23-hailo-software-installation)).

### 1.2 Supported models

Pre-compiled speech-to-text models for the Hailo-10H. The figures in the first two rows are Hailo's ([MODELS.rst, tags v5.1.0 to v5.4.0](https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst)).

| Model | Source | Parameters | Runs on HailoRT 5.1.1 | Status on our setup |
|---|---|---|---|---|
| Whisper-Base | Gen-AI Model Zoo v5.1.0 / v5.1.1 (`Speech2Text` API) | 74 M | Yes | Runs with `simple_whisper_chat` (1.3) |
| Whisper-Tiny, Whisper-Small, Whisper-Base (new build) | Gen-AI Model Zoo v5.2.0 and newer | 39 M / 244 M / 74 M | No, marked "> 5.2.0" | Not usable, we stay on 5.1.1 |
| Whisper base, tiny, tiny.en (encoder and decoder as separate HEFs) | hailo-apps, group `whisper_h8` (`InferModel` API) | 74 M / 39 M / 39 M | Not documented | **TODO:** test with `speech_recognition` |

Details of the Whisper-Base HEF that hailo-apps downloads for HailoRT 5.1.1 (`hailortcli parse-hef`, `ls -lh`, 15.11.2026):

| Property | Value |
|---|---|
| File | `/usr/local/hailo/resources/models/hailo10h/Whisper-Base.hef`, 131 MiB |
| Compatible with | HAILO15H, HAILO10H |
| Network group 1 | `base-whisper-encoder-10s`, 8 contexts, input 1×1000×80 (log-mel spectrogram of a 10 s window) |
| Network group 2 | `base-whisper-decoder-10s-out-seq-64`, 10 contexts, output sequence of 64 tokens |
| Quantisation | A8W8 (Hailo, MODELS.rst v5.1.1) |

The Gen-AI Model Zoo lists the model size as 155 MB. Our HEF file is 131 MiB; the table does not say which file the 155 MB refer to.

### 1.3 Setup example with one model

Model: Whisper-Base. Official instructions, in this order:

1. [hailo-apps installation guide](https://github.com/hailo-ai/hailo-apps/blob/main/doc/user_guide/installation.md): installs hailo-apps (done for object detection, see [object-detection, 1.3](../object-detection/README.md#hailo-apps-hailo-apps)).
2. [Gen-AI applications, installation](https://github.com/hailo-ai/hailo-apps/blob/main/hailo_apps/python/gen_ai_apps/README.md#installation): Gen-AI dependencies and model download.
3. [`simple_whisper_chat` README](https://github.com/hailo-ai/hailo-apps/tree/main/hailo_apps/python/gen_ai_apps/simple_whisper_chat): run the example.

Steps 0 and 1 below are our own checks and are not part of the official instructions. Deviations are listed at the end of this section.

**Step 0: free the Hailo-10H.** Stop hailo-ollama, the object detection stream and other Hailo apps before you start:

```bash
pgrep -af "hailo-ollama|stream|detect"
```

Reason: with HailoRT 5.1.1 we use the Hailo-10H from one process at a time. Sharing the device with hailo-ollama is only documented from Gen-AI Model Zoo 5.3.0 on (`HAILO_OLLAMA_VDEVICE_GROUP_ID`, [CHANGELOG](https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/CHANGELOG.rst)). We did not test what happens if both run.

**Step 1: check that the Python API is available.** Run from your home directory, otherwise HailoRT warns that it cannot write `hailort.log` ([root README 2.4](../README.md#24-verification)):

```bash
cd ~
python3 -c "from hailo_platform.genai import Speech2Text, Speech2TextTask; print('Speech2Text ok')"
```

Output on our setup: `Speech2Text ok`. The system package of HailoRT 5.1.1 includes the `Speech2Text` Python API, although the Gen-AI Model Zoo table lists only "CPP" as inference API for Whisper-Base (deviation D2).

**Step 2: download Whisper-Base.**

```bash
cd ~/Documents/Capabilities/hailo-apps && source setup_env.sh
hailo-download-resources --group whisper_chat --arch hailo10h --dry-run
hailo-download-resources --group whisper_chat --arch hailo10h
ls -lh /usr/local/hailo/resources/models/hailo10h/Whisper-Base.hef
hailortcli parse-hef /usr/local/hailo/resources/models/hailo10h/Whisper-Base.hef | head -20
```

The Gen-AI applications guide documents this manual download as an option; without it the example downloads the model on its first run. We downloaded it first so that we could inspect the file before running it (automatic download not tested). For HailoRT 5.1.1, hailo-apps maps to Gen-AI Model Zoo v5.1.0 and builds the URL `https://dev-public.hailo.ai/v5.1.0/blob/Whisper-Base.hef` (`hailo_apps/config/config.yaml` and `hailo_apps/installation/download_resources.py`, commit `c61f843`). `parse-hef` shows the two network groups listed in 1.2.

**Step 3: run the example unchanged with its sample file.** `audio.wav` is shipped with the example (16 kHz, mono, 16 bit, 1.33 s, English):

```bash
time python -m hailo_apps.python.gen_ai_apps.simple_whisper_chat.simple_whisper_chat
```

Output on our setup:

```
✓ Model file found: /usr/local/hailo/resources/models/hailo10h/Whisper-Base.hef
[1/5] Initializing Hailo device...
✓ Hailo device initialized
[2/5] Loading Whisper model...
✓ Model loaded successfully
[3/5] Loading audio file: .../simple_whisper_chat/audio.wav
✓ Audio loaded (duration: 1.33s, sample rate: 16000Hz, channels: 1)
[4/5] Preprocessing audio...
✓ Audio preprocessed (converted to float32, normalized)
[5/5] Transcribing audio with Whisper...

✓ Transcription completed (1 segment(s)):
------------------------------------------------------------
What is the temperature today?
------------------------------------------------------------

✓ Example completed successfully

real    0m2.248s
```

The transcription matches the spoken sentence. `real` includes device initialisation, model loading and transcription.

**Step 4: own recording with the Jabra SPEAK 510.** Check the card number of the Jabra with `arecord -l` (card 2 on our Pi; a USB device can get another number after a reboot). Record 16 kHz mono, because the example passes the samples on without conversion (D3), and stay below 10 s, the window size of the model:

```bash
mkdir -p ~/Documents/Capabilities/Speech_to_Text && cd ~/Documents/Capabilities/Speech_to_Text
arecord -D plughw:2,0 -f S16_LE -r 16000 -c 1 -d 8 test_en.wav
file test_en.wav        # test_en.wav: RIFF (little-endian) data, WAVE audio, Microsoft PCM, 16 bit, mono 16000 Hz
pw-play test_en.wav     # listen to it; aplay plays too fast
cd ~/Documents/Capabilities/hailo-apps && source setup_env.sh
python -m hailo_apps.python.gen_ai_apps.simple_whisper_chat.simple_whisper_chat \
  --audio ~/Documents/Capabilities/Speech_to_Text/test_en.wav
```

Result on our setup (one English sentence, 19.11.2026):

| | Text |
|---|---|
| Spoken | Go. Hello my name is Fabio I'm living here in Rothenburg in |
| Transcribed | Go. Hello my name is forpio I'm living here in Rottenburg in |

2 of 12 words are wrong (word error rate 17 %), both are proper names. The sentence ends with "in" because the recording stopped after 8 s.

If `arecord` reports `Cannot get card index for 2`, the Jabra is not available under this number ([T-STT-01](#t-stt-01-arecord-cannot-get-card-index-for-2)).

**Step 5: German with our script.** The official example sets `language="en"` in the code and has no option for it. Our script [`code/stt_file.py`](code/README.md) uses the same API calls and adds `--language`, timing and the word error rate against a reference sentence. Setup and web UI: [code/README.md](code/README.md).

```bash
cd ~/Documents/Capabilities/Speech_to_Text
arecord -D plughw:2,0 -f S16_LE -r 16000 -c 1 -d 9 test_de.wav
python3 stt_file.py test_de.wav --language de --reference "Hallo, ich heisse Fabio und wohne in Rothenburg."
```

Output on our setup (19.11.2026):

```
Model loaded in 1.24 s: /usr/local/hailo/resources/models/hailo10h/Whisper-Base.hef
------------------------------------------------------------
Hallo, ich heiße Fabio und ich wohne in Rotenburg.
------------------------------------------------------------
audio 9.0 s (16000 Hz, 1 ch) · transcription 0.62 s · RTF 0.069 · segments 1 · WER 37.5 %
```

| | Text |
|---|---|
| Reference | Hallo, ich heisse Fabio und wohne in Rothenburg. |
| Transcribed | Hallo, ich heiße Fabio und ich wohne in Rotenburg. |

The script counts 3 of 8 words as wrong (37.5 %). Only one of them is a clear recognition error:

- "heiße" instead of "heisse": Whisper writes standard German spelling with ß, not Swiss spelling. The script compares the words character by character and counts this as an error.
- "ich" is inserted. The reference sentence was written before the recording; we did not check whether it was spoken.
- "Rotenburg" instead of "Rothenburg": a place name, as in the English test.

**Next steps (TODO):**

- Test the web UI of `code/stt_file.py`.
- `speech_recognition` with Whisper tiny and base (separate encoder and decoder HEFs).

#### Deviations from the official documentation

Reference: [`simple_whisper_chat` README](https://github.com/hailo-ai/hailo-apps/tree/main/hailo_apps/python/gen_ai_apps/simple_whisper_chat), [hailo-apps installation guide](https://github.com/hailo-ai/hailo-apps/blob/main/doc/user_guide/installation.md), [Gen-AI Model Zoo MODELS.rst](https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst).

| # | Docs say | Finding on our setup | Details |
|---|---|---|---|
| D1 | Install the Gen-AI dependencies with `pip install -e ".[gen-ai]"` before running the Gen-AI applications | Not done. `simple_whisper_chat` needs only NumPy, which the hailo-apps venv already contains. The extra installs packages for the other Gen-AI apps (`piper-tts`, `sounddevice`, `openwakeword`, ...) | Step 3 ran without it |
| D2 | Gen-AI Model Zoo 5.1.1: inference API of Whisper-Base is "CPP" | The Python API `hailo_platform.genai.Speech2Text` is available in HailoRT 5.1.1 and works | Step 1 and step 3 |
| D3 | `simple_whisper_chat` README: WAV files with any sample rate, mono or stereo | The script reads the samples as 16-bit values and passes them on without resampling or downmixing (`simple_whisper_chat.py`, commit `c61f843`). **Assumption** (not tested): other sample rates or stereo files give wrong text. Record 16 kHz mono | Next steps above |

No problems so far, so there are no troubleshooting entries yet.

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1 (`hailo-h10-all` 5.1.1), hailo-apps 26.10.0 (commit `c61f843`), Whisper-Base from Gen-AI Model Zoo v5.1.0, 15.11.2026.

---

## 2. Integration of unsupported models

Chapter 2 lives in its own folder: [`build_hef_fromExternalModel/README.md`](build_hef_fromExternalModel/README.md).

| Section | Short result |
|---|---|
| [2.1 Research](build_hef_fromExternalModel/README.md#21-research) | Two ways apply: the Dataflow Compiler directly (any model, no recipe) or Hailo's Whisper recipe hailo-whisper (Whisper tiny/base only) |
| [2.2 Our chosen model](build_hef_fromExternalModel/README.md#22-our-chosen-model) | QuartzNet 15x5 German (NVIDIA NeMo, ONNX export, 18.9 M parameters, convolutions only) |
| [2.3 Compile to `.hef`](build_hef_fromExternalModel/README.md#23-compile-to-hef) | Parses after converting 1D to 2D convolutions ([T-STT-02](#t-stt-02-parser-invalid-kernel-shape-for-base-dw-layer-on-1d-convolutions)). The whole model is too large: the compiler crashes ([T-STT-03](#t-stt-03-compiler-finds-no-partition-into-contexts-and-crashes)). Cut into parts, 138 of 171 convolutions compile; the three blocks with kernel 75 crash the compiler even one by one. On the CPU the model recognises German |
| [2.4 Integration of the compiled `.hef`](build_hef_fromExternalModel/README.md#24-integration-of-the-compiled-hef) | Not reached; we stop, because the goal was the complete model on the Hailo ([why we stop here](build_hef_fromExternalModel/README.md#why-we-stop-here)). Running blocks 13 to 15 on the CPU is documented as a possible way around |

---

## 3. Measurements

### 3.1 Method and test setup

**TODO.** Planned:

- Real-time factor (processing time ÷ audio length) and time until the text is available, per model.
- Word error rate on a small reference set of German and English sentences with known text, recorded with the Jabra SPEAK 510.
- System values per test phase from the Netdata API (`http://wiproraspai:19999`, CPU, clock, temperature, RAM, see [root README 2.6](../README.md#26-monitoring-dashboard-netdata)).
- Results are qualitative and are not compared with other capabilities.

### 3.2 Results

| Metric | Official model (Whisper-Base) | External model | Conditions |
|---|---|---|---|
| End-to-end run time | 2.25 s for 1.33 s of audio, incl. device initialisation and model loading | – | `simple_whisper_chat`, sample file `audio.wav`, one run, `time`, 15.11.2026 |
| Word error rate, English | 17 % (2 of 12 words, both proper names) | – | `simple_whisper_chat`, one sentence recorded with the Jabra SPEAK 510, 19.11.2026 |
| Model load time | 1.24 s | – | `code/stt_file.py`, `VDevice` and `Speech2Text`, 19.11.2026 |
| Real-time factor (transcription only) | 0.069 (9.0 s audio in 0.62 s) | – | `code/stt_file.py`, German, one recording, 19.11.2026 |
| Word error rate, German | 37.5 % as counted by the script (3 of 8 words); one clear recognition error (place name), see step 5 | – | `code/stt_file.py`, one sentence recorded with the Jabra SPEAK 510, 19.11.2026 |
| CPU load / memory / temperature | **TODO** | – | Netdata |

---

## 4. Troubleshooting for chapters 1 and 2

Entries are numbered `T-STT-xx` ([root README, chapter 5](../README.md#5-troubleshooting)).

| ID | Issue | Chapter |
|---|---|---|
| T-STT-01 | `arecord`: `Cannot get card index for 2` | 1.3 |
| T-STT-02 | Parser: `Invalid kernel shape for base dw layer` on 1D convolutions | 2.3 |
| T-STT-03 | Compiler finds no partition into contexts and crashes | 2.3 |

### T-STT-01 `arecord`: `Cannot get card index for 2`

**Symptom:** the recording command from step 4 fails:

```
$ arecord -D plughw:2,0 -f S16_LE -r 16000 -c 1 -d 9 test_de.wav
ALSA lib confmisc.c:165:(snd_config_get_card) Cannot get card index for 2
arecord: main:850: audio open error: No such file or directory
```

**Cause:** at that moment no sound card with number 2 existed. ALSA numbers USB audio devices when they are detected, so the Jabra can get another number, or none if it is not connected. About 30 minutes later the same command worked again; we did not record what had changed.

**Fix:**

1. `arecord -l` and look for `Jabra SPEAK 510 USB`.
2. If it is listed under another number, use the card name instead of the number: `arecord -D plughw:CARD=USB,DEV=0 ...` (`USB` is the short name after `card N:`). `code/stt_file.py` uses this name by default.
3. If it is not listed, check `lsusb | grep -i jabra`, then unplug and reconnect the Jabra and run `arecord -l` again.

**Verification:** `arecord` prints `Recording WAVE 'test_de.wav' : Signed 16 bit Little Endian, Rate 16000 Hz, Mono`.

**Tested with:** kernel 6.18.50+rpt-rpi-2712, Jabra SPEAK 510, 19.11.2026.


### T-STT-02 Parser: `Invalid kernel shape for base dw layer` on 1D convolutions

**Symptom:** parsing QuartzNet with a fixed input `[1, 64, 1000]` stops at the first convolution ([2.3, step 3](build_hef_fromExternalModel/README.md#step-3-fix-the-input-length-and-parse-failed)):

```
UnsupportedModelError: Invalid kernel shape for base dw layer base_dw1 (translated from /encoder/encoder.0/mconv.0/conv/Conv).
Either the input shape doesn't match the kernel shape, or the calculated groups number doesn't match the expected ratio between kernel shape and input shape.
Kernel features: 64 Input features: 1000 Groups: 15
```

**Cause:** the model uses 1D convolutions on a 3D input `[batch, 64 mel bands, time]`. The parser reads the time axis (1000) as the channel axis, so the depthwise convolution with 64 groups does not fit (1000 ÷ 64 = 15). The same message is reported in the Hailo Community for the 1D convolution of distil-whisper ([thread](https://community.hailo.ai/t/using-rpi5-hailo8-ai-hat-26-tops-for-local-voice-transcription/16092)).

**Fix:** convert the model to 2D with [`to_conv2d.py`](build_hef_fromExternalModel/to_conv2d.py): input `[1, 64, 1, 1000]`, every Conv1d with kernel *k* becomes a Conv2d with kernel 1 × *k*. The script checks the converted model against the original with ONNX Runtime.

**Verification:** `same best character per time step: 100.0 %`, and `hailo parser` ends with `Saved HAR to: .../quartznet_de.har`.

**Tested with:** DFC 5.1.0, QuartzNet 15x5 German (OpenVoiceOS ONNX export), 22.11.2026.

### T-STT-03 Compiler finds no partition into contexts and crashes

**Symptom:** `hailo compiler` crashes with an internal assertion. For large pieces it first fails the single-context attempt and searches for a partition into contexts for hours: the whole QuartzNet ([2.3, step 5](build_hef_fromExternalModel/README.md#step-5-compile-the-whole-model-failed)) and the parts with blocks 13 to 15 ([steps 10 and 11](build_hef_fromExternalModel/README.md#step-10-compile-the-parts-always-on-machine)). Single blocks 13 and 14 crash at once, during the single-context attempt ([step 12](build_hef_fromExternalModel/README.md#step-12-blocks-13-14-and-15-one-by-one-failed)).

Whole model, first run (PC, i7-4790): after the pre-partition (21 min) the log stayed at the last line below for about 5 h, with the container still working (about 450 % CPU, 7.2 GiB RAM). We stopped it.

```
[info] quartznet_de_10s_2d Successful Pre Partition (duration: 21m 1s)
[error] quartznet_de_10s_2d  Single Context Partition Failed (duration: 0s)
[info] Single context flow failed: Recoverable single context error - Resources presolve failed: lcus=(357/80)
[info] Using Multi-context flow
[info] Finding the best partition to contexts...
```

Whole model, second run (always-on machine, i5-9500T, 23./24.11.2026): the same messages, then after 12 h 38 min in total:

```
compiler: ../include/network_graph/resources.hpp:298: void network_graph::Resources::set_estimated_l4_output_blocks(uint32_t): Assertion `m_estimated_l4_output_blocks == estimated_l4_output_blocks' failed.
[error] Failed to produce compiled graph
[error] BackendAllocatorException: Compilation failed with unexpected crash
```

Exit code 1, `docker inspect` reports `OOMKilled: false`, no `.hef`.

Part 5 (blocks 13 to 15 and the output stage, 25.11.2026): the single-context attempt names the exceeded resources, then the same assertion follows after 5 h 12 min:

```
[info] Single context flow failed: Recoverable single context error - Failed to save enough resources to fit in the required parameters (in a recoverable manner): SCs: 238/180, 16bit SCs: 0/45, APUs: 91/90, IAs: 91/120, L3 weights: 160/480, L3 ios: 1357/480, LCUs: 91/60
```

Single block 13 (26.11.2026), right after the pre-partition:

```
[info] Trying to compile the network in a single context
compiler: ../include/network_graph/resources.hpp:298: ... Assertion `m_estimated_l4_output_blocks == estimated_l4_output_blocks' failed.
[error] BackendAllocatorException: Compilation failed with unexpected crash
```

**Cause:** not fully known. The crash is a failed internal check of the compiler (assertion), not a setting on our side and not a lack of memory. For large pieces the chip is too small at once (`357/80`, or `1357/480` for the memory of intermediate results), and the search for a partition ends in this crash. But the blocks with kernel 75 crash even one by one, without a partition search, so size is not the only trigger. Pieces of three blocks with kernels 33 to 63 and the output stage with kernel 87 compiled. A mini test shows that a single layer with kernel 75, and one sub-block with it, compile ([step 13](build_hef_fromExternalModel/README.md#step-13-mini-test-with-single-layers)), so the kernel width alone is not the trigger. **Assumption:** the combination of five sub-blocks with the residual connection triggers the error, or the real weights and optimization level 2 used for the parts; we did not test this further. We found no report of this assertion in the Hailo Community (searched 24.11.2026).

**Fix:** none with DFC 5.1.0. Cutting the model into smaller parts helps for blocks 1 to 12 and the output stage ([steps 8 to 12](build_hef_fromExternalModel/README.md#step-8-cut-the-model-into-parts-and-create-calibration-data)), not for blocks 13 to 15. Possible way around, not pursued: run these blocks on the CPU ([why we stop here](build_hef_fromExternalModel/README.md#why-we-stop-here)).

**Tested with:** DFC 5.1.0 in `hailo-dfc:5.1.0`; i7-4790, 31 GB RAM, 22.11.2026; i5-9500T, 6 cores, 11.7 GiB RAM, 23. to 26.11.2026.

---

## 5. Implementation effort and conclusion

**Effort**

- Whisper-Base with `simple_whisper_chat`: low. hailo-apps was already installed for object detection; only the model download (step 2) was missing.
- **TODO:** own recordings, German, `speech_recognition`, external model, effort in hours.

**Limits (known so far)**

- On HailoRT 5.1.1 only Whisper-Base is available from the Gen-AI Model Zoo. Whisper-Tiny and Whisper-Small need HailoRT 5.2.0 or newer.
- The model processes audio in 10 s windows (MODELS.rst).
- Whisper writes German in standard spelling (ß), not in Swiss spelling (ss).
- External model QuartzNet: DFC 5.1.0 cannot compile it completely. Cut into parts, 138 of 171 convolutions compile (1.5 to 5 h per part); the blocks with depthwise kernel 75 crash the compiler ([T-STT-03](#t-stt-03-compiler-finds-no-partition-into-contexts-and-crashes)).
- Proper names are misrecognised: in our English recording both errors were names (Fabio → forpio, Rothenburg → Rottenburg), in the German recording the place name (Rothenburg → Rotenburg). One sentence per language, so this is an observation, not a measurement.
- Reported by other users, not yet checked by us: a user with the same hardware got transcriptions that matched at most about 40 % of what was said, using `voice_assistant` with Whisper-Base ([thread](https://community.hailo.ai/t/speech-to-text-does-not-work-well-upgrading-to-hailort-5-2-0-using-whisper-small/19003)). Whisper-Small on HailoRT 5.2.0 often answers in English although `language="de"` is set; Whisper-Base does not show this ([thread](https://community.hailo.ai/t/automatic-speech-recognition-pipeline-with-whisper-model/13127/32)).

**Conclusion**

**TODO** after the measurements.

---

## 6. References

Accessed between 29.10. and 15.11.2026.

**Official documentation and repositories**
- Raspberry Pi Ltd.: AI software. https://www.raspberrypi.com/documentation/computers/ai.html
- Hailo Model Zoo GenAI, MODELS.rst and CHANGELOG. https://github.com/hailo-ai/hailo_model_zoo_genai
- hailo-apps (commit `c61f843`). https://github.com/hailo-ai/hailo-apps · installation guide: https://github.com/hailo-ai/hailo-apps/blob/main/doc/user_guide/installation.md
  - `simple_whisper_chat`: https://github.com/hailo-ai/hailo-apps/tree/main/hailo_apps/python/gen_ai_apps/simple_whisper_chat
  - `v2a_demo`: https://github.com/hailo-ai/hailo-apps/tree/main/hailo_apps/python/gen_ai_apps/v2a_demo
  - `speech_recognition`: https://github.com/hailo-ai/hailo-apps/tree/main/hailo_apps/python/standalone_apps/speech_recognition
- Hailo Model Zoo, Hailo-10H audio classification. https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO10H/HAILO10H_audio_classification.rst
- hailocs/hailo-whisper. https://github.com/hailocs/hailo-whisper
- OpenAI Whisper base (Hugging Face). https://huggingface.co/openai/whisper-base

**Forum threads (Hailo Community)**
- Speech-to-text does not work well / upgrading to HailoRT 5.2.0 / using Whisper-Small. https://community.hailo.ai/t/speech-to-text-does-not-work-well-upgrading-to-hailort-5-2-0-using-whisper-small/19003
- Automatic Speech Recognition Pipeline with Whisper model. https://community.hailo.ai/t/automatic-speech-recognition-pipeline-with-whisper-model/13127/32
- Speech2text_example does not work on HAILO-10H with HailoRT 5.2.0. https://community.hailo.ai/t/speech2text-example-does-not-work-on-hailo-10h-with-hailort-5-2-0/18583
