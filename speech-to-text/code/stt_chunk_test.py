#!/usr/bin/env python3
"""Chunking test for the <|de|> failures of Whisper-Base on the Hailo-10H (capability README, 3.2).

The recording is cut into pieces before it is passed to the API, and every piece is transcribed on
its own. Four variants separate the two suspected causes (piece too long for the token limit,
window border in the middle of a word):

  A  api         whole file to the API (baseline, the API cuts its own windows)
  B  pause10     cut at speech pauses, pieces up to 10 s   (border in a pause, many tokens)
  C  pause6      cut at speech pauses, pieces up to 6 s    (border in a pause, few tokens)
  D  fixed5      fixed 5 s pieces, pauses ignored          (border anywhere, few tokens)

Pause detection: RMS energy in 20 ms frames; a frame is silent below p10 + 0.1 x (p95 - p10) of the
file's frame energies; a pause is at least 0.2 s of silent frames; the cut lies in the middle of the
last pause that keeps the piece at or below the maximum length (minimum piece length 2 s). If a
piece contains no pause, it is cut at the maximum length ("forced" cut).

Run on the Pi in the folder with benchmark_stt.py and clips/ (reuses its HEF path, clips, references
and WER function):

    python3 stt_chunk_test.py [--langs de,en] [--bench-dir ~/Documents/Capabilities/Speech_to_Text]

Writes <bench-dir>/loop_tests/chunk_test_<date>.json and prints a summary.
"""
import argparse, json, re, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--bench-dir", default=str(Path.home() / "Documents/Capabilities/Speech_to_Text"),
                help="folder that contains benchmark_stt.py and clips/")
ap.add_argument("--langs", default="de,en", help="languages to test (default: de,en)")
a = ap.parse_args()

bench = Path(a.bench_dir).expanduser()
if not (bench / "benchmark_stt.py").is_file():
    sys.exit(f"benchmark_stt.py not found in {bench}; pass --bench-dir")
sys.path.insert(0, str(bench))
import benchmark_stt as B  # noqa: E402  (imports hailo_platform, sets HAILORT_LOGGER_PATH)
from hailo_platform import VDevice  # noqa: E402
from hailo_platform.genai import Speech2Text, Speech2TextTask  # noqa: E402

RATE = B.RATE
FRAME = int(0.02 * RATE)
SPECIAL = re.compile(r"<\|[^|>]{1,20}\|>")
VARIANTS = [("A_api", None, None), ("B_pause10", "pause", 10.0), ("C_pause6", "pause", 6.0), ("D_fixed5", "fixed", 5.0)]


# ------------------------------------------------------------------ cutting

def pauses(audio, min_pause=0.2):
    """Returns the middles of speech pauses in samples."""
    n = len(audio) // FRAME
    rms = np.sqrt(np.mean(audio[:n * FRAME].reshape(n, FRAME) ** 2, axis=1))
    p10, p95 = np.percentile(rms, 10), np.percentile(rms, 95)
    silent = rms < p10 + 0.1 * (p95 - p10)
    mids, start = [], None
    for i, s in enumerate(np.append(silent, False)):
        if s and start is None:
            start = i
        elif not s and start is not None:
            if (i - start) * FRAME >= min_pause * RATE:
                mids.append((start + i) // 2 * FRAME)
            start = None
    return mids


def cut(audio, mode, max_s, min_s=2.0):
    """Returns a list of (start, end, forced) in samples."""
    if mode == "fixed":
        step = int(max_s * RATE)
        return [(s, min(s + step, len(audio)), False) for s in range(0, len(audio), step)]
    mids, pieces, start = pauses(audio), [], 0
    while len(audio) - start > max_s * RATE:
        cands = [m for m in mids if start + min_s * RATE <= m <= start + max_s * RATE]
        if cands:
            end, forced = cands[-1], False
        else:
            end, forced = start + int(max_s * RATE), True
        pieces.append((start, end, forced))
        start = end
    pieces.append((start, len(audio), False))
    return pieces


# ------------------------------------------------------------------ transcription

def segments(model, audio, lang, offset_s=0.0):
    segs = model.generate_all_segments(audio_data=audio.astype("<f4"), task=Speech2TextTask.TRANSCRIBE,
                                       language=lang, timeout_ms=180000) or []
    return [{"start_sec": round(offset_s + float(s.start_sec), 2), "end_sec": round(offset_s + float(s.end_sec), 2),
             "text": str(s.text)} for s in segs]


def run_variant(model, audio, lang, mode, max_s):
    t0 = time.perf_counter()
    if mode is None:
        pieces, segs = [(0, len(audio), False)], segments(model, audio, lang)
    else:
        pieces, segs = cut(audio, mode, max_s), []
        for s, e, _ in pieces:
            if e - s < int(0.3 * RATE):  # skip tails under 0.3 s
                continue
            segs += segments(model, audio[s:e], lang, s / RATE)
    text = " ".join(x["text"].strip() for x in segs).strip()
    # audio not covered by any segment (gaps > 1 s between segments, inside a piece)
    lost, prev = 0.0, 0.0
    for x in segs:
        if x["start_sec"] - prev > 1.0:
            lost += x["start_sec"] - prev
        prev = max(prev, x["end_sec"])
    return {"seconds": round(time.perf_counter() - t0, 3), "pieces": len(pieces),
            "forced_cuts": sum(1 for p in pieces if p[2]),
            "piece_s": [round((e - s) / RATE, 2) for s, e, _ in pieces],
            "segments": segs, "text": text, "special_tokens": len(SPECIAL.findall(text)),
            "gap_s": round(lost, 2)}


def main():
    langs = [x for x in a.langs.split(",") if x]
    items = [(bench / f, "own", l, r) for f, l, r in B.OWN if l in langs and (bench / f).exists()]
    print("loading test files and references ...", flush=True)
    items += [(f, g, l, r) for f, g, l, r, _ in B.prepare_clips(bench / "clips") if l in langs]
    print(f"{len(items)} files", flush=True)

    out_dir = bench / "loop_tests"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"chunk_test_{datetime.now():%Y%m%d_%H%M}.json"
    result = {"date": datetime.now().isoformat(timespec="seconds"), "hef": B.HEF,
              "variants": {n: {"mode": m, "max_s": x} for n, m, x in VARIANTS}, "runs": []}

    vdevice = VDevice()
    model = Speech2Text(vdevice, B.HEF)
    try:
        print(f"\n{'file':28s} {'variant':10s} {'pieces':>6s} {'forced':>6s} {'special':>7s} {'gap s':>6s} {'WER*':>6s}")
        for f, group, lang, ref in items:
            audio = B.read_wav(f)
            for name, mode, max_s in VARIANTS:
                r = run_variant(model, audio, lang, mode, max_s)
                e, n = B.wer(ref, SPECIAL.sub(" ", r["text"]))
                r.update(file=f.name, group=group, language=lang, variant=name,
                         audio_s=round(len(audio) / RATE, 2), reference=ref,
                         wer_without_special=round(e / n, 4) if n else None, word_errors=e, ref_words=n)
                result["runs"].append(r)
                print(f"{f.name[:28]:28s} {name:10s} {r['pieces']:6d} {r['forced_cuts']:6d} {r['special_tokens']:7d} "
                      f"{r['gap_s']:6.1f} {r['wer_without_special']:6.3f}", flush=True)
            print(flush=True)
    finally:
        model.release(); vdevice.release()
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    print("== totals per language and variant (word errors / reference words, control tokens, files with control tokens)")
    for lang in langs:
        for name, _, _ in VARIANTS:
            rs = [r for r in result["runs"] if r["language"] == lang and r["variant"] == name]
            if not rs:
                continue
            e = sum(r["word_errors"] for r in rs); n = sum(r["ref_words"] for r in rs)
            print(f"{lang} {name:10s} WER {e}/{n} = {e / n:.3f}   control tokens {sum(r['special_tokens'] for r in rs):3d}"
                  f"   files with control tokens {sum(1 for r in rs if r['special_tokens'])}/{len(rs)}"
                  f"   gaps {sum(r['gap_s'] for r in rs):.1f} s   forced cuts {sum(r['forced_cuts'] for r in rs)}")
    print("\nResults:", out)


if __name__ == "__main__":
    main()
