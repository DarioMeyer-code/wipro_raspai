# Why German transcription fails sometimes, simply explained

This page explains the `<|de|>` failures of Whisper-Base on the Hailo-10H without technical detail. Measurements, token counts and sources are in the [capability README, 3.2](README.md#32-results).

## The problem in one sentence

In 3 of our 8 German test files, Whisper writes the control token `<|de|>` instead of words, sometimes 25 times in a row, and then a part of the recording is missing from the text.

## How Whisper reads a recording

Whisper does not listen to a recording in one go. It takes it in slices of about 10 s. For each slice it may write at most 31 tokens (pieces of words). At the end of a slice it sets a time mark and continues from there.

## What goes wrong

1. **The slice is full.** German needs many tokens. A slice with fast speech reaches the limit of 31, and the words after it are cut off.
2. **The model gets stuck.** Where a slice ends in the middle of a word or at an unclear spot, the model sometimes writes `<|de|>` instead of a time mark. It then repeats itself until the 31 places are used up, like a record that skips. This is not caused by the slice being full: in a second test with shorter slices, the model got stuck more often, not less. Slices with little or no speech are the worst.
3. **Audio is skipped.** After such a failure, the software treats the rest of the slice as silence and jumps ahead by up to 10 s. That part of the recording is missing from the text.

The failure appears at the same place in every run, because the model always makes the same choice for the same input. It is more frequent in German than in English because the model is less sure of itself in German. Points 1 and 3 match the rules of OpenAI's own Whisper software; we assume the Hailo software follows the same rules, but it does not publish its code.

## Where the cause lies

We ran the original Whisper-Base on the normal processor of the Raspberry Pi with exactly the same 10 s slices and the same limit. It never got stuck, never skipped audio, and made less than half the errors. So the problem lies in how Whisper runs on the Hailo-10H, not in Whisper itself.

What is still open: which part of the Hailo version causes it. Either the conversion of the model to 8-bit numbers, or Hailo's software that drives the model. Hailo does not publish that software, so we cannot tell. We assume it is the conversion.

## What we tried

| Test | Result |
|---|---|
| All 8 German files again, slice by slice | The same 3 files fail. No slice has more than 31 tokens. After a `<|de|>`, up to 10 s of audio are missing |
| 0.5 to 5 s of silence in front, so the slices start at other places | The failure comes and goes with the shift. With 0.5 s, none of the 3 files failed |
| Each 10 s piece transcribed alone | The failure also appears without the text of the previous slice |
| Settings of the Hailo software | HailoRT 5.1.1 offers no settings against repetitions |
| Recording cut before transcribing: at speech pauses (pieces up to 10 s or up to 6 s) and in fixed 5 s pieces | Pieces up to 10 s cut at pauses gave slightly fewer errors on average, but new failures in other files. Short pieces made it worse, pauses were better than fixed cuts |
| The original Whisper-Base on the processor of the Pi, same slices | No failure at all, less than half the errors, but about 8 times slower than the Hailo-10H |
| OpenAI's Whisper software and studies | Explain the limit of 31 tokens, the jump of 10 s and why `<|de|>` can appear at all |

## How to continue and what it would bring

| Step | What it brings |
|---|---|
| Cut the recording at speech pauses (pieces up to 10 s), detect a failure (`<|de|>` or repeated text) and transcribe that piece again with shifted audio | Combines the variant with the fewest errors with a safety net. Shifting worked for our 3 failed files; the combination is not tested |
| For German, use the original model on the processor of the Pi when accuracy matters more than speed | Less than half the errors and no failures; it still runs faster than real time (a 60 s recording takes about 37 s) |

Tested with: kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, Whisper-Base from the Gen-AI Model Zoo 5.1.0, 01.12.2026.
