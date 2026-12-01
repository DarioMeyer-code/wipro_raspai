#!/usr/bin/env python3
"""CPU reference for the <|de|> failures of Whisper-Base on the Hailo-10H (capability README, 3.2).

Transcribes the same test files and the same pieces as the chunking test (stt_chunk_test.py) with the
original Whisper-Base from OpenAI (openai-whisper, PyTorch, float32) on the CPU. If the original
model repeats <|de|> at the same places, the cause lies in Whisper-Base itself; if not, it lies in
the conversion for the Hailo-10H (10 s input, A8W8 quantisation) or in the HailoRT decoding loop.

Two settings (--window):
  10  like the Hailo HEF: encoder input of 10 s (1000 mel frames, positional embedding cut to the
      first 500 positions), at most 32 sampled tokens per window (half of the 64-token decoder
      sequence of the HEF, as in the reference rule sample_len = n_text_ctx // 2)
  30  original Whisper: 30 s windows, at most 224 sampled tokens
Decoding in both: greedy, temperature 0 without fallback, no compression ratio or log probability
check, timestamps on, language fixed. This is the closest we can get to the Hailo setup; the HailoRT
decoding loop itself is not published, so the comparison is not exact.

Pieces: read from the chunking test result (piece lengths per file and variant), so every piece has
exactly the same start and end as on the Hailo-10H. Variant A transcribes the whole file.

Run on the Pi (or any computer with the test files), in a separate venv:

    python3 -m venv ~/venv_whisper_cpu
    ~/venv_whisper_cpu/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
    ~/venv_whisper_cpu/bin/pip install openai-whisper

(torch from the CPU index first: on ARM, PyPI otherwise installs a torch with CUDA packages of several GB.
The venv is separate from the HailoRT system packages and changes nothing in the Hailo installation.)
    cd ~/Documents/Capabilities/Speech_to_Text
    ~/venv_whisper_cpu/bin/python stt_cpu_reference.py --window 10
    ~/venv_whisper_cpu/bin/python stt_cpu_reference.py --window 30

The model (about 140 MB) is downloaded once to ~/.cache/whisper. Writes
loop_tests/cpu_reference_w<window>_<date>.json and prints the same summary as stt_chunk_test.py.
"""
import argparse, json, re, sys, time, wave
from datetime import datetime
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--bench-dir", default=str(Path.home() / "Documents/Capabilities/Speech_to_Text"),
                help="folder with test_de.wav, test_en.wav, clips/ and loop_tests/")
ap.add_argument("--chunk-json", default="loop_tests/chunk_test_20261201_2025.json",
                help="result of stt_chunk_test.py, relative to --bench-dir (defines files, references and pieces)")
ap.add_argument("--window", type=int, choices=(10, 30), default=10)
ap.add_argument("--langs", default="de,en")
ap.add_argument("--model", default="base", help="openai-whisper model name or path (default: base)")
a = ap.parse_args()

import torch  # noqa: E402
import whisper  # noqa: E402
import whisper.decoding  # noqa: E402,F401
import whisper.transcribe  # noqa: E402,F401

# the package exports the function transcribe under the same name, so take the modules from sys.modules
WD = sys.modules["whisper.decoding"]
WT = sys.modules["whisper.transcribe"]

RATE = 16000
SPECIAL = re.compile(r"<\|[^|>]{1,20}\|>")
torch.set_num_threads(4)


def words(text):  # same normalisation as benchmark_stt.py
    text = text.lower().replace("ß", "ss").replace("’", "'")
    return re.sub(r"[^\w'\s]", " ", text).split()


def wer(ref, hyp):  # same as benchmark_stt.py
    r, h = words(ref), words(hyp)
    prev = list(range(len(h) + 1))
    for i, x in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, y in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1], len(r)


def read_wav(path):
    with wave.open(str(path), "rb") as wf:
        assert wf.getsampwidth() == 2 and wf.getframerate() == RATE and wf.getnchannels() == 1, f"{path}: need 16 kHz mono 16 bit"
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def load_model():
    model = whisper.load_model(a.model, device="cpu")
    if a.window == 10:
        n_ctx = 500  # 1000 mel frames after the stride-2 convolution
        model.encoder.positional_embedding = model.encoder.positional_embedding[:n_ctx].clone()
        model.dims.n_audio_ctx = n_ctx
        WT.N_FRAMES = 1000           # window of the seek loop in transcribe()
        WT.N_SAMPLES = 10 * RATE     # padding of the mel spectrogram
        WD.CHUNK_LENGTH = 10         # timestamp precision 10 s / 500 = 0.02 s (limit of the first timestamp)
    return model


def transcribe(model, audio, lang, offset_s=0.0):
    opts = dict(language=lang, task="transcribe", temperature=0.0, compression_ratio_threshold=None,
                logprob_threshold=None, no_speech_threshold=None, condition_on_previous_text=False,
                fp16=False, beam_size=None, verbose=None)
    if a.window == 10:
        opts["sample_len"] = 32
    res = model.transcribe(audio.astype(np.float32), **opts)
    return [{"start_sec": round(offset_s + float(s["start"]), 2), "end_sec": round(offset_s + float(s["end"]), 2),
             "text": s["text"], "tokens": len(s["tokens"]), "avg_logprob": round(float(s["avg_logprob"]), 3),
             "compression_ratio": round(float(s["compression_ratio"]), 2), "no_speech_prob": round(float(s["no_speech_prob"]), 3)}
            for s in res["segments"]]


def main():
    bench = Path(a.bench_dir).expanduser()
    src = json.loads((bench / a.chunk_json).read_text(encoding="utf-8"))
    langs = [x for x in a.langs.split(",") if x]
    runs_in = [r for r in src["runs"] if r["language"] in langs]
    files = {r["file"]: (bench / r["file"]) if r["group"] == "own" else (bench / "clips" / r["file"]) for r in runs_in}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        sys.exit("test files not found: " + ", ".join(missing))

    t0 = time.perf_counter()
    model = load_model()
    print(f"model {a.model}, window {a.window} s, load {time.perf_counter() - t0:.1f} s, torch {torch.__version__}", flush=True)

    out_dir = bench / "loop_tests"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"cpu_reference_w{a.window}_{datetime.now():%Y%m%d_%H%M}.json"
    result = {"date": datetime.now().isoformat(timespec="seconds"), "model": a.model, "window_s": a.window,
              "sample_len": 32 if a.window == 10 else 224, "torch": torch.__version__,
              "whisper": getattr(whisper, "__version__", "?"), "chunk_json": a.chunk_json, "runs": []}
    print(f"\n{'file':28s} {'variant':10s} {'pieces':>6s} {'special':>7s} {'gap s':>6s} {'WER*':>6s} {'Hailo WER*':>10s} {'Hailo special':>13s}")
    try:
        for r_in in runs_in:
            audio = read_wav(files[r_in["file"]])
            p0 = time.perf_counter()
            if r_in["variant"] == "A_api":
                segs = transcribe(model, audio, r_in["language"])
            else:
                segs, start = [], 0
                for length in r_in["piece_s"]:
                    s, e = start, min(start + int(round(length * RATE)), len(audio))
                    start = e
                    if e - s < int(0.3 * RATE):  # same rule as stt_chunk_test.py
                        continue
                    segs += transcribe(model, audio[s:e], r_in["language"], s / RATE)
            text = " ".join(x["text"].strip() for x in segs).strip()
            lost, prev = 0.0, 0.0
            for x in segs:
                if x["start_sec"] - prev > 1.0:
                    lost += x["start_sec"] - prev
                prev = max(prev, x["end_sec"])
            e, n = wer(r_in["reference"], SPECIAL.sub(" ", text))
            r = {"file": r_in["file"], "group": r_in["group"], "language": r_in["language"], "variant": r_in["variant"],
                 "piece_s": r_in["piece_s"], "seconds": round(time.perf_counter() - p0, 2), "segments": segs, "text": text,
                 "special_tokens": len(SPECIAL.findall(text)), "gap_s": round(lost, 2), "word_errors": e, "ref_words": n,
                 "wer_without_special": round(e / n, 4) if n else None,
                 "hailo_wer_without_special": r_in["wer_without_special"], "hailo_special_tokens": r_in["special_tokens"],
                 "reference": r_in["reference"]}
            result["runs"].append(r)
            print(f"{r['file'][:28]:28s} {r['variant']:10s} {len(r['piece_s']):6d} {r['special_tokens']:7d} {r['gap_s']:6.1f} "
                  f"{r['wer_without_special']:6.3f} {r['hailo_wer_without_special']:10.3f} {r['hailo_special_tokens']:13d}", flush=True)
    finally:
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n== totals per language and variant, CPU (Hailo in brackets)")
    for lang in langs:
        for v in ("A_api", "B_pause10", "C_pause6", "D_fixed5"):
            rs = [r for r in result["runs"] if r["language"] == lang and r["variant"] == v]
            if not rs:
                continue
            e = sum(r["word_errors"] for r in rs); n = sum(r["ref_words"] for r in rs)
            he = sum(round(r["hailo_wer_without_special"] * r["ref_words"]) for r in rs)
            print(f"{lang} {v:10s} WER {e / n:.3f} ({he / n:.3f})   control tokens {sum(r['special_tokens'] for r in rs):3d} "
                  f"({sum(r['hailo_special_tokens'] for r in rs):3d})   files with control tokens "
                  f"{sum(1 for r in rs if r['special_tokens'])}/{len(rs)} ({sum(1 for r in rs if r['hailo_special_tokens'])}/{len(rs)})")
    print("\nResults:", out)


if __name__ == "__main__":
    main()
