# Speech-to-Text

> **Status: not started.** This README is the skeleton. It contains only what we already know about the platform. Fill in each section following the [working method](../README.md#3-working-method-per-capability) (level 1 → 2a/2b → 3 → 4).

Prerequisite: the general setup from the [root README](../README.md#2-setup) is complete.

## Use case

**TODO:** concrete scenario in two or three sentences, with input, output and extra hardware.

## Hardware: microphone

No audio HAT is needed. The USB speakerphone **Jabra SPEAK 510** is detected without a driver (checked 11.10.2026):

```bash
arecord -l                          # Jabra appears as card 2
cat /proc/asound/card2/stream0      # capture: 16 kHz, mono only
```

- Capture is **16 kHz mono only**, which is the input format Whisper-type models expect.
- Playback with `aplay -D plughw:2,0` plays too fast. Use `pw-play` (PipeWire), which plays at the correct speed.

**TODO:** record a test file and document the command (for example `arecord -D plughw:2,0 -f S16_LE -r 16000 -c 1 test.wav`, to be verified).

## Official model

Candidates from the research (not yet tested):

- Whisper models in the [Hailo Model Zoo GenAI](https://github.com/hailo-ai/hailo_model_zoo_genai) (check `docs/MODELS.rst` for Hailo-10H and version 5.1.1).
- The Whisper application in [hailo-apps](https://github.com/hailo-ai/hailo-apps) (level 2b). It supports HailoRT 5.1.1 on the Hailo-10H. Coordinate with the team before installing it, because it changes the system.

**TODO:** installation, start, test, deviations from the official instructions. Stay on HailoRT 5.1.1 ([version decision](../README.md#23-hailo-software-installation)).

## External model

**TODO:** for example a Hugging Face Whisper variant: conversion to HEF, tools, effort, and where it failed.

## Measurements

| Metric | Official model | External model | Conditions |
|---|---|---|---|
| Real-time factor (processing time / audio length) | | | |
| Latency until the first text | | | |
| Word error rate (qualitative or on a small reference set) | | | |
| CPU load / memory / temperature | | | |

## Limits

**TODO**

## Verdict

**TODO**

## Code

**TODO:** add own scripts here (for example `code/`) and link them in this README.
