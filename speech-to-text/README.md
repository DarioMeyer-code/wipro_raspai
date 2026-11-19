# Speech-to-Text

## 0. Description and overview

Offline transcription of spoken language into text, with the Whisper model running on the Hailo-10H of the AI HAT+ 2. Audio comes from a WAV file or from the USB speakerphone Jabra SPEAK 510; no internet connection is needed for the transcription.

**Use case:** you record a short voice note or dictation (German or English) with the Jabra SPEAK 510 and get the text back on the Pi, for example to file notes from a meeting or a lab session without sending audio to a cloud service. Extra hardware: Jabra SPEAK 510 (USB).

**Status (19.11.2026):** the official model Whisper-Base runs with the official hailo-apps example `simple_whisper_chat`, on the sample file shipped with it and on an own English recording with the Jabra SPEAK 510. Our script [`code/stt_file.py`](code/README.md) adds language selection and a web UI; German runs with it on the command line, the web UI is not tested yet. Open: web UI, the second official app `speech_recognition`, the external model and the measurements.

Prerequisites: the general setup from the [root README](../README.md#2-setup) is complete, and hailo-apps is installed as described in [object-detection, 1.3](../object-detection/README.md#hailo-apps-hailo-apps) (`~/Documents/Capabilities/hailo-apps`, venv `venv_hailo_apps`).

| Path | Status |
|---|---|
| Officially supported models (chapter 1) | Whisper-Base runs with `simple_whisper_chat` on the sample file and on an own English recording. German runs with our script (command line). Web UI and `speech_recognition` (Whisper tiny/base) are not tested yet |
| Unsupported model (chapter 2) | Not started |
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

Not started. Chapter 2 will live in its own folder `build_hef_fromExternalModel/`, as for the other capabilities.

Candidate found so far: the Hailo repository [hailocs/hailo-whisper](https://github.com/hailocs/hailo-whisper) contains export, conversion and evaluation scripts for Whisper tiny/tiny.en and base/base.en on the Hailo-8 and Hailo-10H. It asks for DFC 5.x for the Hailo-10H and was tested on x86 with Ubuntu 22. Whether it works with our DFC 5.1.0 ([setup](../setup_dataflow_compiler_external_models/README.md)) is open.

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

---

## 5. Implementation effort and conclusion

**Effort**

- Whisper-Base with `simple_whisper_chat`: low. hailo-apps was already installed for object detection; only the model download (step 2) was missing.
- **TODO:** own recordings, German, `speech_recognition`, external model, effort in hours.

**Limits (known so far)**

- On HailoRT 5.1.1 only Whisper-Base is available from the Gen-AI Model Zoo. Whisper-Tiny and Whisper-Small need HailoRT 5.2.0 or newer.
- The model processes audio in 10 s windows (MODELS.rst).
- Whisper writes German in standard spelling (ß), not in Swiss spelling (ss).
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
