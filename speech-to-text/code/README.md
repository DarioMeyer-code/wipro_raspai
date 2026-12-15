# Speech-to-text – own scripts (level 3)

The code was written with AI assistance (Claude). **Status (04.12.2026):** the command line mode and the web UI run on the Pi (German, see [capability README, step 5](../README.md#13-setup-example-with-one-model)). Web UI test on 04.12.2026: upload of `test_de.wav` gave the same result as the command line; a 42 s recording with the Jabra SPEAK 510 was transcribed in 3.9 s and ended in the `<|de|>` repetitions described in [T-STT-03](../README.md#t-stt-03-german-output-contains-de-instead-of-words).

---

## Table of Contents

- [Files](#files)
- [Why own code](#why-own-code)
- [Setup (once, on the Pi)](#setup-once-on-the-pi)
- [Usage](#usage)

---

## Files

| File | Purpose |
|---|---|
| `benchmark_stt.py` | Measurements for chapter 3: own recordings and LibriSpeech / MLS reference clips, three runs each, with real-time factor, WER, temperature and Netdata values; results in `stt_results_<date>.csv` |
| `stt_cpu_reference.py` | CPU reference for the `<|de|>` failures (capability README, 3.2): the same files and pieces as `stt_chunk_test.py`, transcribed with the original Whisper-Base (openai-whisper, PyTorch, float32), with a 10 s window like the HEF or the original 30 s window. Runs in its own venv, not with the HailoRT packages. Run on the Pi 01.12.2026, results: [`../results/cpu_reference_w10_20261201_2301.json`](../results/cpu_reference_w10_20261201_2301.json), [`../results/cpu_reference_w30_20261201_2331.json`](../results/cpu_reference_w30_20261201_2331.json) |
| `stt_chunk_test.py` | Chunking test (capability README, 3.2): every file cut before the API (whole file, at pauses up to 10 s, at pauses up to 6 s, fixed 5 s) and each piece transcribed on its own, German and English; same folder requirement as `stt_loop_tests.py`. Result: [`../results/chunk_test_20261201_2025.json`](../results/chunk_test_20261201_2025.json) |
| `stt_loop_tests.py` | Follow-up test of the `<|de|>` failures (capability README, 3.2): baseline, window shift and single 10 s pieces of the German files, with start time, end time and text per segment; reuses clips, references and WER function of `benchmark_stt.py` and must lie in the same folder on the Pi. Result: [`../results/loop_tests_20261201_1924.json`](../results/loop_tests_20261201_1924.json) |
| `stt_file.py` (~320 lines) | Whisper-Base on the Hailo-10H with language selection: command line for one WAV file, or a small web UI that records with the Jabra SPEAK 510 or takes an uploaded WAV file |

## Why own code

The official example `simple_whisper_chat` (hailo-apps, MIT) sets `language="en"` in the code and has no option for it, so German cannot be tested without changing it. `stt_file.py` uses the same API calls as the example (`VDevice`, `Speech2Text`, `generate_all_segments` with `Speech2TextTask.TRANSCRIBE`) and adds:

- `--language` (`de`, `en`, `fr`, `it`, `es`, `pt`, `nl`; default `de`)
- conversion of any 16-bit PCM WAV to 16 kHz mono (stereo is averaged, other sample rates are resampled by linear interpolation without anti-aliasing filter; for best results record at 16 kHz). The official example passes the samples on unchanged (deviation D3 in the [capability README](../README.md#deviations-from-the-official-documentation))
- load time, transcription time and real-time factor (transcription time ÷ audio length)
- word error rate against an optional reference sentence: (substitutions + deletions + insertions) ÷ words in the reference, case and punctuation ignored. "ß" counts as "ss" (Swiss spelling).
- every result is appended to `logs/transcripts.csv`
- a timeout of 60 s per transcription instead of 15 s, for recordings longer than one 10 s window (recordings up to 72 s tested with `benchmark_stt.py`, 01.12.2026; the default of `generate_all_segments` in HailoRT 5.1.0 is 10 s, HailoRT User Guide 5.1.0, p. 347; later releases raised it to 10 min, AI SW Suite User Guide 2026-10, p. 9)

## Setup (once, on the Pi)

The repository stays on your local computer (the client), as in [root README 2.7](../../README.md#27-persistent-system-log-deviation-from-the-default), option A. Copy this folder to `~/Documents/Capabilities/Speech_to_Text/` on the Pi; the trailing slash after `code/` copies the content of the folder, not the folder itself. Run the `rsync` command again to copy later changes. Then create a venv for the web UI. The command line mode needs only the system packages (HailoRT, NumPy).

```bash
# on the client, in the root folder of the repository
ssh wiprouser@wiproraspai "mkdir -p ~/Documents/Capabilities/Speech_to_Text"
rsync -av speech-to-text/code/ wiprouser@wiproraspai:~/Documents/Capabilities/Speech_to_Text/

# on the Pi
deactivate                     # only if another venv is active, e.g. the one of hailo-apps
cd ~/Documents/Capabilities/Speech_to_Text
python3 -m venv --system-site-packages venv
./venv/bin/pip install fastapi uvicorn
```

Without this step, `./venv/bin/python stt_file.py --serve` fails with `./venv/bin/python: No such file or directory`. Undo: delete `venv/`. The model must be downloaded once as described in the [capability README, step 2](../README.md#13-setup-example-with-one-model).

## Usage

Free the Hailo-10H first (stop hailo-ollama, the object detection stream and other Hailo apps). While `stt_file.py` runs, it keeps the model loaded on the Hailo-10H.

**Command line**

```bash
cd ~/Documents/Capabilities/Speech_to_Text
python3 stt_file.py test_de.wav --language de --reference "Satz, der gesprochen wurde"
```

**Web UI**

```bash
cd ~/Documents/Capabilities/Speech_to_Text
./venv/bin/python stt_file.py --serve --port 8020
```

Open `http://wiproraspai:8020` (Tailscale only). Port 8000 is used by hailo-ollama, port 8010 by the object detection stream. Stop with `Ctrl+C`, which also releases the Hailo-10H.

The page records with the microphone **on the Pi** (`arecord`), not with the microphone of the client: browsers allow microphone access only on HTTPS or `localhost`, and the Pi is reached over plain HTTP.

| Endpoint | Content |
|---|---|
| `/` | Web page: language, reference sentence, record (start and stop with one button, at most 60 s) or upload a WAV file, last 20 results |
| `POST /api/record/start` | Starts `arecord` with `--mic` (stops by itself after 60 s) |
| `POST /api/record/stop?language=de&reference=...` | Stops the recording, transcribes it, returns JSON |
| `POST /api/transcribe?language=de&name=file.wav` | Transcribes the WAV file sent as request body |
| `/api/history` | Last 20 results as JSON |

Options: `--language --reference --hef-path --serve --host --port --mic`. The default microphone is `plughw:CARD=USB,DEV=0`, the ALSA name of the Jabra SPEAK 510 (`card 2: USB [Jabra SPEAK 510 USB]` in `arecord -l`); the name stays the same when the card number changes after a reboot.

Output in `~/Documents/Capabilities/Speech_to_Text/`: `recordings/` (recorded and uploaded WAV files), `logs/transcripts.csv` (timestamp, source, file, language, audio_s, input_rate, input_channels, transcribe_s, rtf, wer, reference, text), `logs/` also receives `hailort.log` (`HAILORT_LOGGER_PATH`).

**Tested with:** command line mode retested with kernel 6.18.65+rpt-rpi-2712, 06.12.2026. Retested on a new installation on 12.12.2026 with kernel 6.18.65+rpt-rpi-2712, FastAPI 0.168.0 and uvicorn 0.56.0: setup with `rsync`, command line mode, web UI upload and recording with the Jabra SPEAK 510. Command line mode, kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, Whisper-Base from Gen-AI Model Zoo v5.1.0, system Python of Raspberry Pi OS trixie, 19.11.2026. Web UI: kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, FastAPI 0.165.0, uvicorn 0.54.0, Jabra SPEAK 510 (`plughw:CARD=USB,DEV=0`), 04.12.2026.
