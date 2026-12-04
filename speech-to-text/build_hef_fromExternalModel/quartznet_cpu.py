#!/usr/bin/env python3
"""QuartzNet 15x5 German: preprocessing, CTC decoding and a CPU test with ONNX Runtime.

The preprocessing reproduces the mel features of NVIDIA NeMo
(FilterbankFeatures, NeMo 3.0.0) with NumPy only, so the same code runs in the
DFC container, for the calibration data and later on the Raspberry Pi.
Mel filterbank adapted from librosa.filters.mel (ISC License, https://github.com/librosa/librosa, full text below).
Settings (QuartzNet defaults, assumption until the CPU test confirms them):
16 kHz, window 20 ms (320 samples, Hann), hop 10 ms (160), n_fft 512,
64 mel bands (Slaney), pre-emphasis 0.97, log(x + 2^-24), per-feature normalization.

Usage (inside the DFC container, folder /work/quartznet_de):
    python3 quartznet_cpu.py test_de.wav
    python3 quartznet_cpu.py test_de.wav --reference "Hallo, ich heisse Fabio und wohne in Rothenburg."
It transcribes with the original model (model.onnx, any length) and with the
fixed 10 s 2D model the Hailo parts are built from (quartznet_de_10s_2d.onnx).
"""

# mel_filterbank(), _hz_to_mel() and _mel_to_hz() are adapted from librosa
# (librosa/filters.py and librosa/core/convert.py), which is under the following licence:
#
# ISC License
#
# Copyright (c) 2013--2026, librosa development team.
#
# Permission to use, copy, modify, and/or distribute this software for any
# purpose with or without fee is hereby granted, provided that the above
# copyright notice and this permission notice appear in all copies.
#
# THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
# WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
# MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
# ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
# WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
# ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
# OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

import argparse
import re
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
WIN_LENGTH = 320          # 20 ms
HOP = 160                 # 10 ms
N_FFT = 512
N_MELS = 64
PREEMPH = 0.97
LOG_GUARD = 2.0 ** -24
STD_EPS = 1e-5
WINDOW_FRAMES = 1000      # model input of the Hailo version: 1000 frames = 10 s
WINDOW_SAMPLES = WINDOW_FRAMES * HOP


# ------------------------------------------------------------------ audio input

def read_wav(path):
    """16-bit PCM WAV, 16 kHz, mono -> float32 in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        rate, ch, width = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if width != 2 or rate != SAMPLE_RATE:
        raise ValueError(f"{path}: need 16-bit PCM at 16 kHz, got {8 * width} bit, {rate} Hz "
                         "(convert with: ffmpeg -i in -ar 16000 -ac 1 -c:a pcm_s16le out.wav)")
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    return audio


# ------------------------------------------------------------------ mel features (as NeMo)

def _hz_to_mel(f):
    f = np.asarray(f, dtype=np.float64)
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, np.log(6.4) / 27.0
    mel = f / f_sp
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, mel)


def _mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, np.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def mel_filterbank():
    """Same as librosa.filters.mel(sr=16000, n_fft=512, n_mels=64, fmin=0, fmax=8000, norm='slaney')."""
    fft_freqs = np.linspace(0, SAMPLE_RATE / 2, N_FFT // 2 + 1)
    mel_f = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(SAMPLE_RATE / 2), N_MELS + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_freqs[None, :]
    weights = np.zeros((N_MELS, len(fft_freqs)))
    for i in range(N_MELS):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0, np.minimum(lower, upper))
    weights *= (2.0 / (mel_f[2:N_MELS + 2] - mel_f[:N_MELS]))[:, None]
    return weights.astype(np.float32)


_FB = mel_filterbank()
_WIN = np.zeros(N_FFT, dtype=np.float32)
_left = (N_FFT - WIN_LENGTH) // 2
_WIN[_left:_left + WIN_LENGTH] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN_LENGTH) / (WIN_LENGTH - 1))


def mel_features(audio):
    """float32 audio -> (features [64, frames] float32, seq_len). Frames >= seq_len are 0, as in NeMo."""
    audio = np.asarray(audio, dtype=np.float32)
    seq_len = len(audio) // HOP
    x = np.concatenate([audio[:1], audio[1:] - PREEMPH * audio[:-1]])
    x = np.pad(x, (N_FFT // 2, N_FFT // 2))                                  # center=True, constant
    n_frames = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    spec = np.fft.rfft(x[idx] * _WIN, n=N_FFT, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32).T              # [257, frames]
    feats = np.log(_FB @ power + LOG_GUARD)                                     # [64, frames]
    valid = feats[:, :seq_len]
    mean = valid.mean(axis=1, keepdims=True)
    std = np.sqrt(((valid - mean) ** 2).sum(axis=1, keepdims=True) / max(seq_len - 1, 1)) + STD_EPS
    feats = (feats - mean) / std
    feats[:, seq_len:] = 0.0
    return feats.astype(np.float32), seq_len


def windows_10s(audio):
    """Cut audio into 10 s windows and return features [n, 64, 1000], each window normalized on its own."""
    out = []
    for start in range(0, max(len(audio), 1), WINDOW_SAMPLES):
        chunk = audio[start:start + WINDOW_SAMPLES]
        if len(chunk) < HOP * 2:
            break
        feats, _ = mel_features(chunk)
        fixed = np.zeros((N_MELS, WINDOW_FRAMES), dtype=np.float32)
        n = min(WINDOW_FRAMES, feats.shape[1])
        fixed[:, :n] = feats[:, :n]
        out.append(fixed)
    return np.stack(out)


# ------------------------------------------------------------------ CTC decoding

def load_vocab(path):
    tokens = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            tok, idx = line.rsplit(" ", 1)
            tokens[int(idx)] = tok
    return tokens


def ctc_greedy(scores, vocab):
    """scores [time, classes] (logits or log-probs) -> text. Blank: '<blk>' or the last class."""
    blank = next((i for i, t in vocab.items() if t == "<blk>"), scores.shape[1] - 1)
    best = scores.argmax(axis=1)
    text, prev = [], None
    for i in best:
        if i != prev and i != blank:
            text.append(vocab.get(int(i), "?"))
        prev = i
    return "".join(text).replace("▁", " ").strip()


def normalise_words(text):
    text = text.lower().replace("ß", "ss")
    return re.sub(r"[^\w'\s]", " ", text).split()


def word_error_rate(reference, hypothesis):
    ref, hyp = normalise_words(reference), normalise_words(hypothesis)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / max(len(ref), 1)


# ------------------------------------------------------------------ CPU test

def transcribe_original(onnx_path, audio, vocab):
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path))
    feats, _ = mel_features(audio)
    pad = (-feats.shape[1]) % 16                                                # NeMo pad_to=16
    feats = np.pad(feats, ((0, 0), (0, pad)))
    logp = sess.run(None, {sess.get_inputs()[0].name: feats[None]})[0][0]       # [time/2, 32]
    return ctc_greedy(logp, vocab)


def transcribe_10s_2d(onnx_path, audio, vocab):
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path))
    name = sess.get_inputs()[0].name
    parts = []
    for win in windows_10s(audio):
        logits = sess.run(None, {name: win[None, :, None, :]})[0]                # [1, 32, 1, 500]
        parts.append(ctc_greedy(logits[0, :, 0, :].T, vocab))
    return " ".join(p for p in parts if p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav")
    ap.add_argument("--reference", default="")
    ap.add_argument("--model", default="model.onnx")
    ap.add_argument("--model-10s", default="quartznet_de_10s_2d.onnx")
    ap.add_argument("--vocab", default="vocab.txt")
    args = ap.parse_args()

    vocab = load_vocab(args.vocab)
    audio = read_wav(args.wav)
    print(f"audio: {len(audio) / SAMPLE_RATE:.2f} s, vocab: {len(vocab)} tokens")
    results = [("original model.onnx", transcribe_original(args.model, audio, vocab))]
    if Path(args.model_10s).exists():
        results.append(("10 s 2D model", transcribe_10s_2d(args.model_10s, audio, vocab)))
    for label, text in results:
        line = f"{label:20s}: {text}"
        if args.reference:
            line += f"   (WER {word_error_rate(args.reference, text) * 100:.1f} %)"
        print(line)


if __name__ == "__main__":
    main()
