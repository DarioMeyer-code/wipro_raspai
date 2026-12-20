# Speech-to-Text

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

Offline transcription of spoken language into text, with the Whisper model running on the Hailo-10H of the AI HAT+ 2. Audio comes from a WAV file or from the USB speakerphone Jabra SPEAK 510; no internet connection is needed for the transcription ([root README 2.5](../README.md#without-internet)).

**Use case:** you record a short voice note or dictation (German or English) with the Jabra SPEAK 510 and get the text back on the Pi, for example to file notes from a meeting or a lab session without sending audio to a cloud service. Extra hardware: Jabra SPEAK 510 (USB).

**Status (04.12.2026):** the official model Whisper-Base runs with the official hailo-apps example `simple_whisper_chat`, on the sample file shipped with it and on an own English recording with the Jabra SPEAK 510. Our script [`code/stt_file.py`](code/README.md) adds language selection and a web UI; German runs with it on the command line and in the web UI. Measurements for English and German are in chapter 3. In German, Whisper-Base on the Hailo-10H sometimes writes the control token `<|de|>` instead of words; the cause lies in the implementation on the Hailo-10H (3.2). The external model QuartzNet could not be compiled completely (chapter 2). The second official app `speech_recognition` runs with Whisper base, but gives English output only (1.2).

Prerequisites: the general setup from the [root README](../README.md#2-setup) is complete, and hailo-apps is installed as described in [object-detection, 1.3](../object-detection/README.md#hailo-apps) (cloned to `~/hailo-apps`; if you cloned it to another folder, adjust the `cd` commands below).

| Path | Status |
|---|---|
| Officially supported models (chapter 1) | Whisper-Base runs with `simple_whisper_chat` on the sample file and on an own English recording. German runs with our script (command line and web UI). `speech_recognition` runs with Whisper base, English output only (1.2) |
| Unsupported model (chapter 2) | QuartzNet 15x5 German: recognizes German on the CPU, but cannot be compiled completely for the Hailo-10H. Blocks 1 to 12 and the output stage compile in parts (138 of 171 convolutions); blocks 13 to 15 crash the compiler even one by one. Not pursued further |
| Measurements (chapter 3) | Done for Whisper-Base (01.12.2026): own recordings and reference clips in English and German, 8 to 72 s, three runs each ([3.2](#32-results)). Analysis of the `<|de|>` failures in German: they come from the implementation on the Hailo-10H; the original Whisper-Base on the CPU has none ([3.2](#32-results)) |

| Folder / file | Content |
|---|---|
| [`code/`](code/README.md) | Our scripts: `stt_file.py` (language selection, timing, word error rate, web UI), `benchmark_stt.py` (measurements in chapter 3) and three scripts for the analysis of the German failures in 3.2 (`stt_loop_tests.py`, `stt_chunk_test.py`, `stt_cpu_reference.py`) |
| [`results/`](results/) | Result files of the analysis in 3.2 (follow-up test, chunking test, CPU reference) |
| [`simply_explained.md`](simply_explained.md) | Simple explanation of the `<|de|>` failures in German (3.2): cause, tests, next steps |

### Hardware: microphone

No audio HAT is needed. The Jabra SPEAK 510 is detected without a driver (checked 11.10.2026):

```bash
arecord -l                          # Jabra appears as card 2
cat /proc/asound/card2/stream0      # capture: 16 kHz, mono only
```

- Capture is 16 kHz mono only. Whisper expects 16 kHz mono input, so no resampling is needed.
- Playback with `aplay -D plughw:CARD=USB,DEV=0` plays too fast. Use `pw-play` (PipeWire), which plays at the correct speed.

---

## 1. Officially supported models (AI HAT+ 2)

### 1.1 Research

| Source | What it offers for this capability |
|---|---|
| [Raspberry Pi: AI software](https://www.raspberrypi.com/documentation/computers/ai.html) | Nothing. The page covers vision models and LLMs only (accessed 29.10.2026) |
| [Hailo Model Zoo GenAI](https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst) | Pre-compiled Whisper models for the Hailo-10H. Version 5.1.x contains Whisper-Base only; Whisper-Tiny and Whisper-Small need HailoRT 5.2.0 or newer (see 1.2) |
| [hailo-apps](https://github.com/hailo-ai/hailo-apps) | Four applications that use Whisper on the Hailo-10H: `simple_whisper_chat` (transcribes a WAV file), `voice_assistant` (Whisper, LLM and Piper TTS), `v2a_demo` (wake word, Whisper, tool selection, LLM, TTS) and `speech_recognition` (microphone loop with separate encoder and decoder HEFs). The first three use the `Speech2Text` API of HailoRT, the last one the `InferModel` API |
| [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO10H/HAILO10H_audio_classification.rst) | No speech-to-text model. The only audio model for the Hailo-10H is `yamnet` (audio event classification, Model Zoo v5.5.0) |
| [Hailo Community](https://community.hailo.ai) | Reports on transcription quality of Whisper-Base and on Whisper-Small ignoring the language parameter, see [5](#5-implementation-effort-limits-and-conclusion) |

We start with `simple_whisper_chat`, because it is the smallest official Whisper example (one Python file), needs only `numpy` and the system package `hailo_platform`, and runs the model of the Gen-AI Model Zoo. Hailo tested the `Speech2Text` path with Whisper-Base on "HailoRT 5.1.1 (the Raspberry Pi `apt` packages)" ([`v2a_demo` README](https://github.com/hailo-ai/hailo-apps/tree/main/hailo_apps/python/gen_ai_apps/v2a_demo)), which is the stack we stay on ([root README 2.3](../README.md#23-hailo-software-installation)).

### 1.2 Supported models

Pre-compiled speech-to-text models for the Hailo-10H. The figures in the first three rows are Hailo's ([MODELS.rst, tags v5.1.0 to v5.4.0 and `main`, accessed 04.12.2026](https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst)). Whisper-Medium is also listed as a new model of AI SW Suite 2026-10 (AI SW Suite User Guide 2026-10, p. 6).

| Model | Source | Parameters | Runs on HailoRT 5.1.1 | Status on our setup |
|---|---|---|---|---|
| Whisper-Base | Gen-AI Model Zoo v5.1.0 / v5.1.1 (`Speech2Text` API) | 74 M | Yes | Runs with `simple_whisper_chat` (1.3) |
| Whisper-Tiny, Whisper-Small, Whisper-Base (new build) | Gen-AI Model Zoo v5.2.0 and newer | 39 M / 244 M / 74 M | No, marked "> 5.2.0" | Not usable, we stay on 5.1.1 |
| Whisper-Medium | Gen-AI Model Zoo `main` | 769 M | No, marked "> 5.4.0"; needs at least 4 GB of memory on the module (the AI HAT+ 2 has 8 GB, so memory is not the limit) | Not usable, we stay on 5.1.1 |
| Whisper base, tiny, tiny.en (encoder and decoder as separate HEFs) | hailo-apps, group `whisper_h8` (`InferModel` API) | 74 M / 39 M / 39 M | Not documented by Hailo; runs on our setup (04.12.2026) | Base runs in file mode (`--audio`), installed and started as in the [app README](https://github.com/hailo-ai/hailo-apps/tree/main/hailo_apps/python/standalone_apps/speech_recognition), hailo-apps 26.10.0, 04.12.2026. `test_en.wav`: "Hello my name is Forpio, I'm living here in Rottenburg,."; `test_de.wav`: "Hello, I'm Heise Fabio and live in Rotenburg." The app has no language option, so German speech came out as English text. Tiny and tiny.en not run. `parse-hef` (30.11.2026): base encoder 9 and decoder 12 contexts, tiny encoder 10 and decoder 15 contexts, all four "Compatible for: HAILO15H, HAILO10H"; tiny.en not checked ([resources_config.yaml](https://github.com/hailo-ai/hailo-apps/blob/main/hailo_apps/config/resources_config.yaml)) |

Details of the Whisper-Base HEF that hailo-apps downloads for HailoRT 5.1.1 (`hailortcli parse-hef`, `ls -lh`, 15.11.2026):

| Property | Value |
|---|---|
| File | `/usr/local/hailo/resources/models/hailo10h/Whisper-Base.hef`, 131 MiB |
| Compatible with | HAILO15H, HAILO10H |
| Network group 1 | `base-whisper-encoder-10s`, 8 contexts, input 1×1000×80 (log-mel spectrogram of a 10 s window) |
| Network group 2 | `base-whisper-decoder-10s-out-seq-64`, 10 contexts, output sequence of 64 tokens |
| Quantization | A8W8 (Hailo, MODELS.rst v5.1.1) |

The Gen-AI Model Zoo lists the model size as 155 MB. Our HEF file is 131 MiB; the table does not say which file the 155 MB refer to.

### 1.3 Setup example with one model

Model: Whisper-Base. Official instructions, in this order:

1. [hailo-apps installation guide](https://github.com/hailo-ai/hailo-apps/blob/main/doc/user_guide/installation.md): installs hailo-apps (done for object detection, see [object-detection, 1.3](../object-detection/README.md#hailo-apps)).
2. [Gen-AI applications, installation](https://github.com/hailo-ai/hailo-apps/blob/main/hailo_apps/python/gen_ai_apps/README.md#installation): Gen-AI dependencies and model download.
3. [`simple_whisper_chat` README](https://github.com/hailo-ai/hailo-apps/tree/main/hailo_apps/python/gen_ai_apps/simple_whisper_chat): run the example.

Steps 0 and 1 below are our own checks and are not part of the official instructions. Deviations are listed at the end of this section.

**Step 0: free the Hailo-10H.** Stop hailo-ollama, the object detection stream, our own speech-to-text web UI (`stt_file.py --serve`, [code/README.md](code/README.md)) and other Hailo apps before you start:

```bash
pgrep -af "hailo-ollama|stream|detect|stt_file"
kill <PID>                    # for every process listed
```

If a Hailo app fails with `HAILO_OUT_OF_PHYSICAL_DEVICES`, another process still holds the Hailo-10H, for example a web UI started in another SSH session.

Reason: HailoRT 5.1.0 lets several processes share the Hailo-10H if they use the same group ID (HailoRT User Guide 5.1.0, section 6.8, p. 99). hailo-ollama can set this ID only from Gen-AI Model Zoo 5.3.0 on (`HAILO_OLLAMA_VDEVICE_GROUP_ID`, [CHANGELOG](https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/CHANGELOG.rst)). While hailo-ollama has a model loaded, other processes cannot open the device (see [conversational-ai, chapter 5](../conversational-ai/README.md#5-implementation-effort-limits-and-conclusion)). We did not test speech-to-text and hailo-ollama together.

**Step 1: check that the Python API is available.** Run from your home directory, otherwise HailoRT warns that it cannot write `hailort.log` ([root README 2.4](../README.md#24-verification)):

```bash
cd ~
python3 -c "from hailo_platform.genai import Speech2Text, Speech2TextTask; print('Speech2Text ok')"
```

Output on our setup: `Speech2Text ok`. The Gen-AI Model Zoo table lists only "CPP" as inference API for Whisper-Base, but the HailoRT User Guide 5.1.0 documents the Python classes (section 18.1.4, p. 347), and they are part of the HailoRT 5.1.1 system package (D2).

**Step 2: download Whisper-Base.**

```bash
cd ~/hailo-apps && source setup_env.sh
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

The transcription matches the spoken sentence. `real` includes device initialization, model loading and transcription.

**Step 4: own recording with the Jabra SPEAK 510.** Address the Jabra by its card name `plughw:CARD=USB,DEV=0`, not by its number: ALSA can give a USB device another number after a reboot. `arecord -l` shows the name after `card N:` (`USB` on our Pi). Record 16 kHz mono, because the example passes the samples on without conversion (D3), and stay below 10 s, the window size of the model:

```bash
mkdir -p ~/Documents/Capabilities/Speech_to_Text && cd ~/Documents/Capabilities/Speech_to_Text
arecord -D plughw:CARD=USB,DEV=0 -f S16_LE -r 16000 -c 1 -d 8 test_en.wav
file test_en.wav        # test_en.wav: RIFF (little-endian) data, WAVE audio, Microsoft PCM, 16 bit, mono 16000 Hz
pw-play test_en.wav     # listen to it; aplay plays too fast
cd ~/hailo-apps && source setup_env.sh
python -m hailo_apps.python.gen_ai_apps.simple_whisper_chat.simple_whisper_chat \
  --audio ~/Documents/Capabilities/Speech_to_Text/test_en.wav
```

Result on our setup (one English sentence, 19.11.2026):

| | Text |
|---|---|
| Spoken | Go. Hello my name is Fabio I'm living here in Rothenburg in |
| Transcribed | Go. Hello my name is forpio I'm living here in Rottenburg in |

2 of 12 words are wrong (word error rate 17 %), both are proper names. The sentence ends with "in" because the recording stopped after 8 s.

**Step 5: German with our script.** The official example sets `language="en"` in the code and has no option for it. Our script [`code/stt_file.py`](code/README.md) uses the same API calls and adds `--language`, timing and the word error rate against a reference sentence. Setup and web UI: [code/README.md](code/README.md).

```bash
cd ~/Documents/Capabilities/Speech_to_Text
arecord -D plughw:CARD=USB,DEV=0 -f S16_LE -r 16000 -c 1 -d 9 test_de.wav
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

The script counted 3 of 8 words as wrong (37.5 %). Since 30.11.2026 it counts "ß" as "ss", so the same recording now gives 25 % (2 of 8 words, `benchmark_stt.py`, 01.12.2026, see 3.2). Only one of the three is a clear recognition error:

- "heiße" instead of "heisse": Whisper writes standard German spelling with ß, not Swiss spelling. The script compares the words character by character and counts this as an error.
- "ich" is inserted. The reference sentence was written before the recording; we did not check whether it was spoken.
- "Rotenburg" instead of "Rothenburg": a place name, as in the English test.

The web UI of `code/stt_file.py` runs on the Pi with upload and recording ([code README](code/README.md)). `speech_recognition` runs, see 1.2.

#### Deviations from the official documentation

Reference: [`simple_whisper_chat` README](https://github.com/hailo-ai/hailo-apps/tree/main/hailo_apps/python/gen_ai_apps/simple_whisper_chat), [hailo-apps installation guide](https://github.com/hailo-ai/hailo-apps/blob/main/doc/user_guide/installation.md), [Gen-AI Model Zoo MODELS.rst](https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst).

| # | Docs say | Finding on our setup | Details |
|---|---|---|---|
| D1 | Install the Gen-AI dependencies with `pip install -e ".[gen-ai]"` before running the Gen-AI applications | Not done. `simple_whisper_chat` needs only NumPy, which the hailo-apps venv already contains. The extra installs packages for the other Gen-AI apps (`piper-tts`, `sounddevice`, `openwakeword`, ...) | Step 3 ran without it |
| D2 | Gen-AI Model Zoo 5.1.1 lists "CPP" as the only inference API for Whisper-Base | We use the Python API `hailo_platform.genai.Speech2Text`, which the HailoRT User Guide 5.1.0 documents (section 18.1.4, p. 347). The two Hailo sources disagree; the Python API works on HailoRT 5.1.1 | Step 1 and step 3 |
| D3 | `simple_whisper_chat` README: WAV files with any sample rate, mono or stereo | The script reads the samples as 16-bit values and passes them on without resampling or downmixing (`simple_whisper_chat.py`, commit `c61f843`). HailoRT expects float32 audio at 16 kHz, mono (HailoRT User Guide 5.1.0, pp. 102, 292), so other sample rates or stereo files are passed on in a format the model does not expect (not tested). Record 16 kHz mono | Next steps above |

Found later in the measurements: in German, the output sometimes contains the control token `<|de|>` instead of words, and parts of the recording are missing ([T-STT-03](#t-stt-03-german-output-contains-de-instead-of-words)). The test sentence of step 5 is not affected.

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1 (`hailo-h10-all` 5.1.1), hailo-apps 26.10.0 (commit `c61f843`), Whisper-Base from Gen-AI Model Zoo v5.1.0, 15.11.2026. Retested with kernel 6.18.65+rpt-rpi-2712 on 06.12.2026 (`stt_file.py`, `test_de.wav`: same text, RTF 0.07, WER 25 %). Retested on a new installation on 12.12.2026 with kernel 6.18.65+rpt-rpi-2712 and hailo-apps commit `1df9b45` (25.11.2026): steps 1 to 5 as documented, with new recordings on the Jabra SPEAK 510 (English: 1 of 10 words wrong, the place name; German: WER 12.5 %, RTF 0.067).

---

## 2. Integration of unsupported models

Chapter 2 lives in its own folder: [`build_hef/README.md`](build_hef/README.md).

| Section | Short result |
|---|---|
| [2.1 Research](build_hef/README.md#21-research) | Two ways apply: the Dataflow Compiler directly (any model, no recipe) or Hailo's Whisper recipe hailo-whisper (Whisper tiny/base only) |
| [2.2 Our chosen model](build_hef/README.md#22-our-chosen-model) | QuartzNet 15x5 German (NVIDIA NeMo, ONNX export, 18.9 M parameters, convolutions only) |
| [2.3 Compile to `.hef`](build_hef/README.md#23-compile-to-hef) | Parses after converting 1D to 2D convolutions ([T-STT-01](#t-stt-01-parser-rejects-the-1d-convolutions)). The whole model is too large: the compiler crashes ([T-STT-02](#t-stt-02-compiler-finds-no-partition-into-contexts-and-crashes)). Cut into parts, 138 of 171 convolutions compile; the three blocks with kernel 75 crash the compiler even one by one. On the CPU the model recognizes German |
| [2.4 Integration of the compiled `.hef`](build_hef/README.md#24-integration-of-the-compiled-hef) | Not reached; we stop, because the goal was the complete model on the Hailo ([why we stop here](build_hef/README.md#why-we-stop-here)). Running blocks 13 to 15 on the CPU is documented as a possible way around |

---

## 3. Measurements

### 3.1 Method and test setup

Script: [`code/benchmark_stt.py`](code/benchmark_stt.py). It uses the same HailoRT calls as `stt_file.py` (`VDevice`, `Speech2Text`, `generate_all_segments`) with Whisper-Base from the Gen-AI Model Zoo 5.1.0, loads the model once and transcribes every file three times. Test files, all 16 kHz mono:

| Group | Files | Source |
|---|---|---|
| Own recordings | `test_de.wav` (9.0 s), `test_en.wav` (8.0 s) | Recorded with the Jabra SPEAK 510 in a room (step 4 and 5 in 1.3) |
| Short reference clips | 5 English clips (10 to 17 s), 5 German clips (11 to 19 s) | English: [LibriSpeech](https://huggingface.co/datasets/openslr/librispeech_asr) test-clean, speaker 6930; German: [Multilingual LibriSpeech](https://huggingface.co/datasets/facebook/multilingual_librispeech) German test, speaker 4705; both read audiobooks, CC BY 4.0. The script downloads the clips through the Hugging Face dataset viewer API and converts them with `ffmpeg` |
| Long reference files | Consecutive clips of the same speaker joined with 0.3 s pauses: English 47.3 s and 72.1 s, German 32.9 s and 60.6 s | Same as above |

Per run the script records the transcription time, the real-time factor (transcription time ÷ audio length), the number of segments returned by the API, the word error rate (WER), temperature and `get_throttled` (`vcgencmd`), and CPU load and RAM from the Netdata API (`http://localhost:19999`, see [root README 2.6](../README.md#26-monitoring-dashboard-netdata)).

- WER = (substitutions + deletions + insertions) ÷ words in the reference. Before counting, the script converts both texts to lower case, removes punctuation and counts "ß" as "ss". Number words are not normalized, so "today" against the reference "to day" counts as errors.
- One speaker per language and read speech from audiobooks; the own recordings are one sentence each. Results are qualitative and are not compared with other capabilities.

### 3.2 Results

| Metric | Official model (Whisper-Base) | External model | Conditions |
|---|---|---|---|
| End-to-end run time | 2.25 s for 1.33 s of audio, incl. device initialization and model loading | – | `simple_whisper_chat`, sample file `audio.wav`, one run, `time`, 15.11.2026 |
| Word error rate, English | 17 % (2 of 12 words, both proper names) | – | `simple_whisper_chat`, one sentence recorded with the Jabra SPEAK 510, 19.11.2026 |
| Model load time | 1.24 s | – | `code/stt_file.py`, `VDevice` and `Speech2Text`, 19.11.2026 |
| Real-time factor (transcription only) | 0.069 (9.0 s audio in 0.62 s) | – | `code/stt_file.py`, German, one recording, 19.11.2026 |
| Word error rate, German | 25 % (2 of 8 words: an inserted "ich" and the place name); 37.5 % before "ß" was counted as "ss" | – | `code/stt_file.py` 19.11.2026 and `code/benchmark_stt.py` 01.12.2026, one sentence recorded with the Jabra SPEAK 510 |
| Model load time | 2.73 s | – | `code/benchmark_stt.py`, 01.12.2026 |
| CPU load / memory / temperature | CPU about 1 to 6 %, RAM of the Pi about 1550 to 1760 MiB, 45.5 to 48.8 °C, `get_throttled` always 0x0 | – | `code/benchmark_stt.py`, 48 runs, 01.12.2026 |

**All test files** (`benchmark_stt.py`, 01.12.2026, kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, Whisper-Base from Gen-AI Model Zoo 5.1.0). The three runs per file gave the same text and the same time within 0.01 s, so the table shows one value per file.

| Group | Language | Audio | Real-time factor | Segments | WER |
|---|---|---|---|---|---|
| Own recording | German | 9.0 s | 0.069 | 1 | 25 % (2 of 8) |
| Own recording | English | 8.0 s | 0.083 | 1 | 17 % (2 of 12) |
| Short clips (5) | English | 10.0 to 16.8 s | 0.10 to 0.14 | 2 to 3 | 7 % in total (13 of 179 words; 2 to 14 % per clip) |
| Short clips (5) | German | 10.7 to 18.6 s | 0.07 to 0.12 | 2 to 3 | 62 % in total (93 of 149 words; 23 to 122 % per clip) |
| Long file | English | 47.3 s / 72.1 s | 0.12 / 0.11 | 8 / 11 | 11 % / 18 % |
| Long file | German | 32.9 s / 60.6 s | 0.13 / 0.08 | 7 / 8 | 46 % / 61 % |

What the transcripts show (CSV column `text`):

- Recordings longer than one 10 s window work: the API splits them into segments and returns the text of all of them.
- Parts of sentences are missing at some segment borders, also in English. Example (clip 6930-75918-0001): "... the young princess *the French in return invited* the English ..." comes back without the words in italics. The follow-up test below shows two causes.
- In 3 of 8 German files the output contains the language token `<|de|>` instead of words (clips 4705_13109_000001 and 4705_13109_000002, long file 60.6 s). In clip 4705_13109_000001 the token follows "Technik" 25 times. It happened in all three runs at the same place; the English files do not show it.
- Proper names and old words are misrecognized (Münchhausen → "Minchhausen", Raoul → "row").

**Follow-up test of the `<|de|>` failures (01.12.2026).** A simple explanation without technical detail is in [`simply_explained.md`](simply_explained.md). We transcribed the 8 German files again with [`code/stt_loop_tests.py`](code/stt_loop_tests.py). It uses the same API calls and test files as `benchmark_stt.py` and stores the start time, end time and text of every segment (129 segments in total, [`results/loop_tests_20261201_1924.json`](results/loop_tests_20261201_1924.json)). Three variants:

1. the files as they are;
2. the 3 failed files with 0.5, 1, 2, 3 and 5 s of silence in front, which moves the speech relative to the windows;
3. each 10 s piece of the failed files, transcribed alone.

We counted the text tokens per segment with the Whisper tokenizer (multilingual vocabulary, [openai-whisper](https://github.com/openai/whisper) 20250625). Results:

- A segment holds at most 31 text tokens. No segment of the 129 has more. All three long `<|de|>` repetitions and a repetition of the letter "ö" end at exactly 31 tokens. Segments without errors that reach 30 or 31 tokens are exactly 10.0 s long, and the rest of their window is missing: in the 60.6 s file the first segment ends with "Herr Saubin" (30 tokens), the next one starts at 10.0 s, and "zu können" is lost. The reference texts have 19 to 32 tokens per 10 s, so dense German windows reach this limit. The decoder HEF has an output sequence of 64 tokens (`out-seq-64`, see 1.2); how the other positions are used is not visible, because the API does not return token IDs.
- Segments that end with `<|de|>` are 0.04 s long. Where another segment follows, it starts 9.96 s later (5 cases), so almost one window of audio is skipped. In clip 4705_13109_000002 no segment follows the one at 6.84 to 6.88 s, and the last 9.6 s of the clip are missing from the text.
- Gaps of 2 to 8 s between segments also occur without any control token, for example from 49.66 to 57.66 s in the 60.6 s file with 0.5 s shift. This fits the missing words at segment borders above; we did not repeat the test for English.
- Whether a file fails depends on where its speech lies relative to the windows. With 0.5 s of silence in front, none of the 3 files fails. In clip 4705_13109_000001, "bei ihren Technik" is followed by repeated `<|de|>` at 0 and 1 s shift, but not at 0.5, 2 or 3 s. The 60.6 s file contains the same clip and repeats `<|de|>` at the same words with 3 s shift. The shift alone changes the WER of the 60.6 s file between 38 % and 61 % (control tokens removed before counting).
- The text of the previous segment is not the cause: the 10 s pieces transcribed alone also contain `<|de|>`, partly at other places. The API does not cut fixed 10 s windows; it moves on by the timestamps the decoder writes (segments start at 6.72 s, 18.32 s and so on). Our 10 s pieces therefore do not match the API's windows exactly.
- Repetitions also occur without control tokens (`hab''''…`, "Erfindung, Erfindung, Erfindung", `Kreuäääää`), and once a timestamp token (`<|0.04|>`) appeared in the text. Repetition loops are a known failure of Whisper with greedy decoding; OpenAI uses beam search with 5 beams and temperature fallback against them ([Radford et al., 2022](https://arxiv.org/abs/2212.04356), section 4.5). In HailoRT 5.1.1, `generate_all_segments` accepts only `audio_data`, `task`, `language` and `timeout_ms` (`inspect.signature`, 01.12.2026; the HailoRT User Guide 5.1.0 lists only task and language as generator parameters, pp. 293, 347), so no decoding parameter can be set.

**Comparison with the reference implementation.** HailoRT does not publish the decoding loop of `Speech2Text`; according to Hailo, the whole pipeline including tokenization and post-processing runs on the Hailo device (HailoRT User Guide 5.1.0, p. 292). The reference implementation of OpenAI ([`decoding.py`](https://github.com/openai/whisper/blob/main/whisper/decoding.py), [`transcribe.py`](https://github.com/openai/whisper/blob/main/whisper/transcribe.py)) has three rules that match our results. Whether HailoRT uses the same rules is an **assumption**.

- Token limit: the reference samples at most half of the decoder's text context (`sample_len = n_text_ctx // 2`), and the first sampled token must be a timestamp. With the 64-token sequence of `out-seq-64` this gives 32 tokens: one timestamp and 31 text tokens, which is the limit we measured ([`decoding.py`](https://github.com/openai/whisper/blob/main/whisper/decoding.py): `sample_len` in `DecodingTask`, first token in `ApplyTimestampRules`).
- Skipped audio: if a window ends with a single timestamp, the reference treats the rest of the window as silence and moves on by the full window. If the decoder writes no complete pair of timestamps, it also moves on by the full window. This matches the 0.04 s segments followed by a jump of 9.96 s, and the segments cut at 10.0 s ([`transcribe.py`](https://github.com/openai/whisper/blob/main/whisper/transcribe.py): `single_timestamp_ending` and `seek += segment_size`).
- Language token in the text: the reference suppresses task and control tokens during decoding, but not the language tokens. After a single timestamp it blocks all text tokens, so at the point where a segment should be closed by a second timestamp, `<|de|>` is still a possible choice. This matches where `<|de|>` appears in our output: at the end of segments and next to a timestamp (`<|de|><|0.04|><|de|>`) ([`decoding.py`](https://github.com/openai/whisper/blob/main/whisper/decoding.py): `_get_suppress_tokens` and `ApplyTimestampRules`).

**What triggers a repetition is still not known.** Repetitions are a known failure of Whisper: they occur with repetitive input, with code-switching between languages and with fragmented or unclear audio ([Glazer et al., 2025](https://arxiv.org/abs/2508.15882), section 4.5). The literature also links quantization to these failures, but not for our setting: quantization degrades lower-resource languages and smaller Whisper models most ([Ferraz, 2024](https://arxiv.org/abs/2405.00966)), and INT4 quantization multiplied the rate of repetition loops by five to seven for some accents ([Ginjala et al., 2026](https://arxiv.org/abs/2609.28739)). We found no study on 8-bit quantization (A8W8, see 1.2) and repetitions. The CPU reference below shows that the original Whisper-Base does not repeat on the same audio, also with the 10 s input of the HEF; the repetitions therefore come from the implementation on the Hailo-10H.

**Known remedies.** The reference uses beam search with 5 beams and a temperature fallback: if a result is too repetitive (compression ratio above a threshold) or its average log probability too low, the window is decoded again at a higher temperature ([Radford et al., 2022](https://arxiv.org/abs/2212.04356), section 4.5; [`transcribe.py`](https://github.com/openai/whisper/blob/main/whisper/transcribe.py): `temperature`, `compression_ratio_threshold`, `logprob_threshold`). None of this can be set in HailoRT 5.1.1 (see above). We found no release note of HailoRT 5.2.0 that mentions changes to `Speech2Text` (searched 01.12.2026); the upgrade is excluded for this project anyway (root README). What remains possible outside the API: detect control tokens or repeated text in a segment and transcribe it again with shifted audio, or cut the audio at pauses into pieces shorter than 10 s before passing them to the API. Cutting was tested next (chunking test below); detecting and repeating failed pieces has not been tested.

**Chunking test (01.12.2026).** To check whether shorter pieces avoid the failures, we cut every file before passing it to the API and transcribed each piece on its own ([`code/stt_chunk_test.py`](code/stt_chunk_test.py), [`results/chunk_test_20261201_2025.json`](results/chunk_test_20261201_2025.json)). 8 German and 8 English test files (3.1), four variants:

| Variant | Cut | German WER | German control tokens (files) | German gaps | English WER | English gaps |
|---|---|---|---|---|---|---|
| A | none, whole file to the API | 54.0 % | 27 (3 of 8) | 16.5 s | 12.4 % | 16.3 s |
| B | at speech pauses, pieces up to 10 s | 48.5 % | 27 (1 of 8) | 10.7 s | 11.6 % | 1.5 s |
| C | at speech pauses, pieces up to 6 s | 51.5 % | 88 (5 of 8) | 9.6 s | 14.4 % | 2.1 s |
| D | fixed 5 s pieces | 66.2 % | 167 (5 of 8) | 26.9 s | 16.6 % | 8.0 s |

A pause is at least 0.2 s of 20 ms frames whose energy is below p10 + 0.1 × (p95 − p10) of the file. The cut lies in the middle of the last pause that keeps the piece within the maximum length; without such a pause the piece is cut at the maximum (3 cuts in B, 12 in C). Gaps are times longer than 1 s between two segments. WER is counted without control tokens. Results:

- Shorter pieces do not prevent the repetitions; they make them more frequent. The token limit is therefore not their cause: repetitions start in pieces of 0.6 to 5 s, which need far fewer than 31 tokens, and run until the limit (31 tokens is again the maximum of all segments). Pieces with little or no speech (tails of 0.63 s and 0.65 s, the last 3 s of `test_de.wav` after the sentence) produce only `<|de|>`.
- Cutting in pauses is better than cutting anywhere: at similar piece length, C has about half the control tokens and a third of the gaps of D.
- B gives the lowest WER in both languages and reduces the gaps, but per file it is not reliable. It removed the `<|de|>` failures of 3 files and created one in `de_long30.wav`, and it made 3 files worse: `de_4705_13109_000003` 23 % → 50 %, `de_4705_13109_000004` 41 % → 68 % (repetition of "..."), `en_6930-75918-0001` 14 % → 40 % (repetition of "I-").
- The passage "bei ihren Technik…" (reference: "technischen Kenntnissen") starts a `<|de|>` repetition in all four variants, in different files and pieces. On the CPU the same passage is transcribed correctly in all variants (CPU reference below), so it starts a repetition only on the Hailo-10H.
- Other language tokens also appear in the text (`<|vi|>`, `<|it|>`). This fits the missing suppression of language tokens described above.

**CPU reference (01.12.2026).** To find out whether the repetitions come from Whisper-Base itself or from its implementation on the Hailo-10H, we transcribed the same 16 files and the same pieces as in the chunking test with the original Whisper-Base from OpenAI on the CPU of the Raspberry Pi ([`code/stt_cpu_reference.py`](code/stt_cpu_reference.py); openai-whisper 20250625, PyTorch 2.15.0, float32, 4 threads). Decoding: greedy, temperature 0 without fallback, timestamps on, language fixed. Two settings: the input of the HEF (10 s encoder input, positional embedding cut to the first 500 positions, at most 32 sampled tokens per window) and the original 30 s window ([`results/cpu_reference_w10_20261201_2301.json`](results/cpu_reference_w10_20261201_2301.json), [`results/cpu_reference_w30_20261201_2331.json`](results/cpu_reference_w30_20261201_2331.json)). WER without control tokens:

| Variant | German, Hailo-10H | German, CPU 10 s | German, CPU 30 s | English, Hailo-10H | English, CPU 10 s | English, CPU 30 s |
|---|---|---|---|---|---|---|
| A: whole file | 54.0 % | 23.2 % | 20.4 % | 12.4 % | 5.7 % | 2.8 % |
| B: pauses, up to 10 s | 48.5 % | 30.5 % | 28.4 % | 11.6 % | 5.1 % | 3.4 % |
| C: pauses, up to 6 s | 51.5 % | 30.5 % | 32.0 % | 14.4 % | 6.7 % | 5.7 % |
| D: fixed 5 s | 66.2 % | 37.2 % | 39.9 % | 16.6 % | 8.7 % | 7.7 % |

- The original model writes no control token and no repetition in any of the 128 runs (2 settings × 16 files × 4 variants), also with the 10 s input and the limit of 32 tokens of the HEF. The passage "bei ihren technischen Kenntnissen", which starts a repetition on the Hailo-10H in all four variants, comes out correctly in all of them.
- With the whole file (A), the CPU makes less than half the word errors of the Hailo-10H in both languages, and the gaps between segments almost disappear: German 1.4 s with the 10 s input and 0 s with 30 s, against 16.5 s on the Hailo-10H.
- The 10 s input costs some accuracy (A, German: 23.2 % instead of 20.4 %), far less than the difference to the Hailo-10H.
- The repetitions, the skipped audio and most of the additional errors therefore come from the implementation on the Hailo-10H, not from Whisper-Base or its 10 s window. Two parts of that implementation remain possible causes, and we cannot separate them: the A8W8 quantization (1.2) and the decoding loop of HailoRT, which is not published. **Assumption:** the reference implementation does not suppress language tokens either, and the original model still never chose one; this points to output probabilities changed by the quantization rather than to a missing rule in the decoding loop.
- The CPU is slower: the 60.6 s German file took 37.0 s with the 10 s input (real-time factor 0.61), against 4.9 s on the Hailo-10H (0.08).

---

## 4. Troubleshooting for chapters 1 and 2

Entries are numbered `T-STT-xx` ([root README, chapter 5](../README.md#5-troubleshooting)).

| ID | Issue | Chapter |
|---|---|---|
| T-STT-01 | Parser rejects the 1D convolutions | 2.3 |
| T-STT-02 | Compiler finds no partition into contexts and crashes | 2.3 |
| T-STT-03 | German output contains `<|de|>` instead of words, and parts of the recording are missing | 1.3, 3.2 |

### T-STT-01 Parser rejects the 1D convolutions

**Symptom:** parsing QuartzNet with a fixed input `[1, 64, 1000]` stops at the first convolution ([2.3, step 3](build_hef/README.md#step-3-fix-the-input-length-and-parse-failed)):

```
UnsupportedModelError: Invalid kernel shape for base dw layer base_dw1 (translated from /encoder/encoder.0/mconv.0/conv/Conv).
Either the input shape doesn't match the kernel shape, or the calculated groups number doesn't match the expected ratio between kernel shape and input shape.
Kernel features: 64 Input features: 1000 Groups: 15
```

**Cause:** the model uses 1D convolutions on a 3D input `[batch, 64 mel bands, time]`. The DFC assumes `[batch, width, channels]` for a 3D input by default (DFC User Guide 5.1.0, p. 176), so the parser reads the time axis (1000) as the channel axis, and the depthwise convolution with 64 groups does not fit (1000 ÷ 64 = 15). The same message is reported in the Hailo Community for the 1D convolution of distil-whisper ([thread](https://community.hailo.ai/t/using-rpi5-hailo8-ai-hat-26-tops-for-local-voice-transcription/16092)).

**Fix:** convert the model to 2D with [`to_conv2d.py`](build_hef/to_conv2d.py): input `[1, 64, 1, 1000]`, every Conv1d with kernel *k* becomes a Conv2d with kernel 1 × *k*. The script checks the converted model against the original with ONNX Runtime. Alternative (tested for parsing only, 06.12.2026): the parser option `--input-format` (`net_input_format` in the Python API) describes the axes explicitly for exactly this case, `[B, C, N]` (DFC User Guide 5.1.0, changelog, p. 11; preview). `hailo parser onnx quartznet_de_10s.onnx --hw-arch hailo10h --input-format BCW --har-path quartznet_de_fmt.har` parses the unchanged 1D model, including all 171 convolutions (94 standard, 77 depthwise) and the final `LogSoftmax`. We did not compare its outputs with the original or optimize and compile it, so the following steps still use `to_conv2d.py`.

**Verification:** `same best character per time step: 100.0 %`, and `hailo parser` ends with `Saved HAR to: .../quartznet_de.har`. With `--input-format BCW`, `hailo parser` ends with `Saved HAR to: .../quartznet_de_fmt.har`.

**Tested with:** DFC 5.1.0, QuartzNet 15x5 German (OpenVoiceOS ONNX export), 22.11.2026; `--input-format`: 06.12.2026.

### T-STT-02 Compiler finds no partition into contexts and crashes

**Symptom:** `hailo compiler` crashes with an internal assertion. For large pieces it first fails the single-context attempt and searches for a partition into contexts for hours: the whole QuartzNet ([2.3, step 5](build_hef/README.md#step-5-compile-the-whole-model-failed)) and the parts with blocks 13 to 15 ([steps 10 and 11](build_hef/README.md#step-10-compile-the-parts-always-on-machine)). Single blocks 13 and 14 crash at once, during the single-context attempt ([step 12](build_hef/README.md#step-12-blocks-13-14-and-15-one-by-one-failed)).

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

**Cause:** not fully known. The crash is a failed internal check of the compiler (assertion), not a setting on our side and not a lack of memory. For large pieces the chip is too small at once (`357/80`, or `1357/480` for the memory of intermediate results), and the search for a partition ends in this crash. But the blocks with kernel 75 crash even one by one, without a partition search, so size is not the only trigger. Pieces of three blocks with kernels 33 to 63 and the output stage with kernel 87 compiled. A mini test shows that a single layer with kernel 75, and one sub-block with it, compile ([step 13](build_hef/README.md#step-13-mini-test-with-single-layers)), so the kernel width alone is not the trigger. **Assumption:** the combination of five sub-blocks with the residual connection triggers the error, or the real weights and optimization level 2 used for the parts; we did not test this further. We found no report of this assertion in the Hailo Community (searched 24.11.2026).

**Fix:** none with DFC 5.1.0. Cutting the model into smaller parts helps for blocks 1 to 12 and the output stage ([steps 8 to 12](build_hef/README.md#step-8-cut-the-model-into-parts-and-create-calibration-data)), not for blocks 13 to 15. Possible way around, not pursued: run these blocks on the CPU ([why we stop here](build_hef/README.md#why-we-stop-here)).

**Tested with:** DFC 5.1.0 in `hailo-dfc:5.1.0`; i7-4790, 31 GB RAM, 22.11.2026; i5-9500T, 6 cores, 11.7 GiB RAM, 23. to 26.11.2026.

### T-STT-03 German output contains `<|de|>` instead of words

**Symptom:** with `language="de"`, some transcripts contain the control token `<|de|>` instead of words, up to 25 times in a row (`Technik<|de|><|de|>…`), and the rest of that 10 s window is missing; sometimes a whole window is skipped. It happens at the same place in every run: 3 of 8 German test files, none of the English ones (3.2).

**Cause:** the implementation of Whisper-Base on the Hailo-10H. The original Whisper-Base on the CPU of the Pi, with the same 10 s input and the same token limit, writes no control token on the same audio (CPU reference in 3.2). Whether the A8W8 quantization or the decoding loop of HailoRT is responsible cannot be told from outside, because HailoRT does not publish the decoding loop. A repetition runs until the limit of 31 text tokens per segment; after a segment that ends with `<|de|>`, the API moves on by almost a whole window, so that audio is missing from the text (3.2).

**Fix:** none in HailoRT 5.1.1, because `generate_all_segments` has no decoding parameters (3.2). Workarounds:

- Check the text for `<|` and transcribe the recording again with 0.5 s of silence in front. This removed the failure in all 3 failed files (follow-up test in 3.2); 3 files are too few to rely on it.
- Cut the audio at speech pauses into pieces up to 10 s before passing them to the API. This lowers the word error rate slightly, but can create the failure in other files (chunking test in 3.2).
- If accuracy matters more than speed, run the original Whisper-Base on the CPU of the Pi: no failures and less than half the word errors, but about 8 times slower (CPU reference in 3.2; setup in the header of [`code/stt_cpu_reference.py`](code/stt_cpu_reference.py)).

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, Whisper-Base from Gen-AI Model Zoo v5.1.0, 01.12.2026. Retested on a new installation on 12.12.2026 with kernel 6.18.65+rpt-rpi-2712: same results for all reference clips (own recordings not part of this run).

---

## 5. Implementation effort, limits and conclusion

### Effort

We rate the effort of each part on three levels. The rating is our own expert estimate as the people who did the work. Expert estimation is the most common way to estimate software effort, and formal models are not clearly more accurate ([Jørgensen, 2004](https://doi.org/10.1016/S0164-1212(02)00156-5)). A part gets the highest level for which at least one criterion applies.

| Criterion | Low | Medium | High |
|---|---|---|---|
| Instructions | Official steps work as documented | Official steps must be changed or extended | No instructions available, own way worked out |
| Infrastructure | Raspberry Pi with software from official instructions | Additional software not covered by official instructions | Second computer for compiling (for example an x86 host with the Dataflow Compiler) |
| Own code | None | Own scripts | Own post-processing of the model |

- Whisper-Base with `simple_whisper_chat` (**Low**): hailo-apps was already installed for object detection; only the model download (step 2) was missing.
- German and other languages (**Medium**): the official example is fixed to English, so we wrote [`code/stt_file.py`](code/README.md).
- Measurements (**Medium**): own script [`code/benchmark_stt.py`](code/benchmark_stt.py).
- Analysis of the German `<|de|>` failures (**Medium**): three own scripts and, for the CPU reference, PyTorch and openai-whisper in a separate venv on the Pi (3.2).
- External model QuartzNet (**High**): no instructions, compiling on an x86 host with GPU, model cut into parts (chapter 2).

### Limits

- On HailoRT 5.1.1 only Whisper-Base is available from the Gen-AI Model Zoo. Whisper-Tiny and Whisper-Small need HailoRT 5.2.0 or newer.
- `speech_recognition` (group `whisper_h8`, separate encoder and decoder HEFs, `InferModel` API): runs with Whisper base on our setup, but has no language option. Our German recording came out as English text (1.2), so for German it is no alternative to the `Speech2Text` path.
- The model processes audio in 10 s windows (MODELS.rst). Longer recordings work (tested up to 72 s), but words can be missing at window borders: a segment holds at most 31 text tokens, and the API sometimes skips up to one window. Both match the rules of the OpenAI reference implementation ([`decoding.py`](https://github.com/openai/whisper/blob/main/whisper/decoding.py), [`transcribe.py`](https://github.com/openai/whisper/blob/main/whisper/transcribe.py)); see 3.2.
- German is much weaker than English: 62 % WER on read German audiobook clips against 7 % on English ones. In 3 of 8 German files the output contains `<|de|>`, followed by a gap of up to one window. Whether a file fails depends on where its speech lies relative to the windows (3.2, simple explanation in [`simply_explained.md`](simply_explained.md)). The original Whisper-Base on the CPU of the Pi shows no repetitions on the same audio, also with the 10 s input of the HEF, and less than half the word errors (German 23.2 % instead of 54.0 %); the cause lies in the quantization or in the decoding loop of HailoRT (3.2). The literature links repetitions to unclear audio and to quantization ([Glazer et al., 2025](https://arxiv.org/abs/2508.15882); [Ginjala et al., 2026](https://arxiv.org/abs/2609.28739)).
- `Speech2Text` in HailoRT 5.1.1 has no decoding parameters (beam search, temperature, repetition penalty), which the reference implementation uses against repetitions ([Radford et al., 2022](https://arxiv.org/abs/2212.04356), section 4.5). A failed segment can only be detected in the text afterwards and transcribed again, for example with 0.5 s of silence in front. This removed the failure in all 3 failed files; 3 files are too few to rely on it. Cutting the audio at speech pauses into pieces up to 10 s before the API lowered the WER slightly (German 54.0 % → 48.5 %, English 12.4 % → 11.6 %), but caused new repetitions in other files; shorter pieces made the repetitions more frequent (3.2).
- Whisper writes German in standard spelling (ß), not in Swiss spelling (ss). The WER in 3.2 counts "ß" as "ss".
- External model QuartzNet: DFC 5.1.0 cannot compile it completely. Cut into parts, 138 of 171 convolutions compile (1.5 to 5 h per part); the blocks with depthwise kernel 75 crash the compiler ([T-STT-02](#t-stt-02-compiler-finds-no-partition-into-contexts-and-crashes)).
- Proper names are misrecognized: in our English recording both errors were names (Fabio → forpio, Rothenburg → Rottenburg), in the German recording the place name (Rothenburg → Rotenburg). One sentence per language, so this is an observation, not a measurement.
- Reported by other users, not yet checked by us: a user with the same hardware got transcriptions that matched at most about 40 % of what was said, using `voice_assistant` with Whisper-Base ([thread](https://community.hailo.ai/t/speech-to-text-does-not-work-well-upgrading-to-hailort-5-2-0-using-whisper-small/19003)). Whisper-Small on HailoRT 5.2.0 often answers in English although `language="de"` is set; Whisper-Base does not show this ([thread](https://community.hailo.ai/t/automatic-speech-recognition-pipeline-with-whisper-model/13127/32)).
- The guide was tested with the versions in the *Tested with* lines. The official documentation and tools changed during the project, and later versions may behave differently.

### Conclusion

Whisper-Base on the Hailo-10H is fast enough for live use: a recording of about 10 s is transcribed in 0.6 to 1.5 s (real-time factor 0.07 to 0.14), the Pi CPU stays almost idle, and no throttling occurred. For English the text is usable for notes (7 % WER on read speech); for German it is not reliable (25 % on one own sentence, 62 % on read audiobook clips) and needs checking by hand. With HailoRT 5.1.1, Whisper-Base is the only official option; larger Whisper models need HailoRT 5.2.0 or newer, and our own German model (QuartzNet) could not be compiled completely. The original Whisper-Base on the CPU of the Pi transcribed the same German audio with less than half the word errors and without repetitions, but about 8 times slower (real-time factor 0.61 instead of 0.08 for the 60.6 s file, 3.2); for German, where accuracy matters more than speed, it is the better choice on this hardware. These ratings rest on one speaker per language and few minutes of audio (3.1).

---

## 6. References

Accessed between 29.10. and 01.12.2026.

**Official documentation and repositories**
- Raspberry Pi Ltd.: AI software. https://www.raspberrypi.com/documentation/computers/ai.html
- Hailo Model Zoo GenAI, MODELS.rst and CHANGELOG. https://github.com/hailo-ai/hailo_model_zoo_genai
- Hailo: HailoRT User Guide, release 5.1.0, section 6.8 (multi-process), section 18.1.4 (Python `Speech2Text` classes). Hailo Developer Zone, sign-in required: https://hailo.ai/developer-zone/documentation/
- hailo-apps (commit `c61f843`). https://github.com/hailo-ai/hailo-apps · installation guide: https://github.com/hailo-ai/hailo-apps/blob/main/doc/user_guide/installation.md
  - `simple_whisper_chat`: https://github.com/hailo-ai/hailo-apps/tree/main/hailo_apps/python/gen_ai_apps/simple_whisper_chat
  - `v2a_demo`: https://github.com/hailo-ai/hailo-apps/tree/main/hailo_apps/python/gen_ai_apps/v2a_demo
  - `speech_recognition`: https://github.com/hailo-ai/hailo-apps/tree/main/hailo_apps/python/standalone_apps/speech_recognition
- Hailo Model Zoo, Hailo-10H audio classification. https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO10H/HAILO10H_audio_classification.rst
- hailocs/hailo-whisper. https://github.com/hailocs/hailo-whisper

**Literature**
- Radford, A. et al. (2022): Robust Speech Recognition via Large-Scale Weak Supervision. https://arxiv.org/abs/2212.04356
- Glazer, N. et al. (2025): Beyond Transcription: Mechanistic Interpretability in ASR. https://arxiv.org/abs/2508.15882
- Ferraz, T. P. (2024): Efficient Compression of Multitask Multilingual Speech Models. https://arxiv.org/abs/2405.00966
- Ginjala, S., Fosler-Lussier, E., Myers, C. W., Parthasarathy, S. (2026): Temporal Taxation Compounds Under Post-Training Compression of Whisper Models. https://arxiv.org/abs/2609.28739
- OpenAI Whisper, reference implementation (`decoding.py`, `transcribe.py`). https://github.com/openai/whisper

**Forum threads (Hailo Community)**
- Speech-to-text does not work well / upgrading to HailoRT 5.2.0 / using Whisper-Small. https://community.hailo.ai/t/speech-to-text-does-not-work-well-upgrading-to-hailort-5-2-0-using-whisper-small/19003
- Automatic Speech Recognition Pipeline with Whisper model. https://community.hailo.ai/t/automatic-speech-recognition-pipeline-with-whisper-model/13127/32
