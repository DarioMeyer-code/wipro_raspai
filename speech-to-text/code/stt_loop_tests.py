#!/usr/bin/env python3
"""Ad-hoc tests for the <|de|> loop of Whisper-Base on the Hailo-10H. Not part of the repository.

Test 1  Baseline: every German test file once, segment by segment. Stores the raw segment text and all
        segment attributes, and counts tokens per segment if the openai-whisper tokenizer is installed
        (otherwise the JSON is counted later on another machine).
Test 2  Window shift: the failing files again with 0.5 / 1 / 2 / 3 / 5 s of silence in front, so the
        10 s windows fall at other places in the speech.
Test 3  Single windows: each 10 s window of the failing files transcribed alone, without the audio
        before it.
Info    Signature and docstring of the Speech2Text API (which generation parameters HailoRT 5.1.1 offers).

Run on the Pi in the folder with benchmark_stt.py and clips/ (reuses its HEF path, clips, references
and WER function; downloads nothing new if the clips are there, but asks the Hugging Face API for the
reference texts again, like benchmark_stt.py does):

    python3 stt_loop_tests.py [--bench-dir ~/Documents/Capabilities/Speech_to_Text]

Writes only <bench-dir>/loop_tests/loop_tests_<date>.json and prints a summary.
"""
import argparse, inspect, json, re, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--bench-dir", default=str(Path.home() / "Documents/Capabilities/Speech_to_Text"),
                help="folder that contains benchmark_stt.py and clips/")
ap.add_argument("--shifts", default="0.5,1,2,3,5", help="seconds of silence put in front (test 2)")
ap.add_argument("--window", type=float, default=10.0, help="window length for test 3 in s (MODELS.rst: 10 s)")
a = ap.parse_args()

bench = Path(a.bench_dir).expanduser()
if not (bench / "benchmark_stt.py").is_file():
    sys.exit(f"benchmark_stt.py not found in {bench}; pass --bench-dir")
sys.path.insert(0, str(bench))
import benchmark_stt as B  # noqa: E402  (imports hailo_platform, sets HAILORT_LOGGER_PATH)
from hailo_platform import VDevice  # noqa: E402
from hailo_platform.genai import Speech2Text, Speech2TextTask  # noqa: E402
import hailo_platform.genai as genai  # noqa: E402

RATE = B.RATE
SPECIAL = re.compile(r"<\|[^|>]{1,20}\|>")

try:  # optional: token count with the multilingual Whisper tokenizer
    from whisper.tokenizer import get_tokenizer
    TOK = get_tokenizer(multilingual=True, language="de", task="transcribe")
except Exception:
    TOK = None


def plain(v):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    return str(v)


def seg_info(s):
    out = {}
    for k in dir(s):
        if k.startswith("_"):
            continue
        try:
            v = getattr(s, k)
        except Exception as exc:
            v = f"<error {exc}>"
        if not callable(v):
            out[k] = plain(v)
    text = str(getattr(s, "text", ""))
    out["special_tokens"] = len(SPECIAL.findall(text))
    if TOK is not None:
        out["tokens"] = len(TOK.encoding.encode(text, allowed_special="all"))
    return out


def transcribe(model, audio, lang):
    t0 = time.perf_counter()
    segs = model.generate_all_segments(audio_data=audio.astype("<f4"), task=Speech2TextTask.TRANSCRIBE,
                                       language=lang, timeout_ms=180000)
    sec = time.perf_counter() - t0
    info = [seg_info(s) for s in (segs or [])]
    text = "".join(str(getattr(s, "text", "")) for s in (segs or [])).strip()
    return {"seconds": round(sec, 3), "segments": info, "text": text,
            "special_tokens": len(SPECIAL.findall(text))}


def with_wer(res, ref):
    if ref:
        e, n = B.wer(ref, SPECIAL.sub(" ", res["text"]))
        res["wer_without_special"] = round(e / n, 4) if n else None
    return res


def api_info():
    info = {"genai_names": [n for n in dir(genai) if not n.startswith("_")]}
    for name in ("generate_all_segments", "generate_all_text", "__init__"):
        f = getattr(Speech2Text, name, None)
        if f is None:
            continue
        try:
            sig = str(inspect.signature(f))
        except (TypeError, ValueError):
            sig = "n/a"
        info[name] = {"signature": sig, "doc": inspect.getdoc(f)}
    for n in info["genai_names"]:  # e.g. parameter classes
        if any(w in n.lower() for w in ("param", "config", "option")):
            info[n] = inspect.getdoc(getattr(genai, n))
    return info


def short(text, n=110):
    m = SPECIAL.search(text)
    if not m:
        return text[:n]
    i = max(0, m.start() - 40)
    return ("..." if i else "") + text[i:i + n]


def main():
    shifts = [float(x) for x in a.shifts.split(",") if x]
    items = [(bench / f, "own", l, r) for f, l, r in B.OWN if l == "de" and (bench / f).exists()]
    print("loading test files and references ...", flush=True)
    items += [(f, g, l, r) for f, g, l, r, _ in B.prepare_clips(bench / "clips") if l == "de"]
    print(f"{len(items)} German files", flush=True)

    out_dir = bench / "loop_tests"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"loop_tests_{datetime.now():%Y%m%d_%H%M}.json"
    result = {"date": datetime.now().isoformat(timespec="seconds"), "hef": B.HEF, "window_s": a.window,
              "tokenizer": "openai-whisper multilingual" if TOK else None, "api": api_info(),
              "test1_baseline": [], "test2_shift": [], "test3_windows": []}

    vdevice = VDevice()
    model = Speech2Text(vdevice, B.HEF)
    try:
        print("\n== Test 1: baseline", flush=True)
        failing = []
        for f, group, lang, ref in items:
            audio = B.read_wav(f)
            r = with_wer(transcribe(model, audio, lang), ref)
            r.update(file=f.name, group=group, audio_s=round(len(audio) / RATE, 2), reference=ref)
            result["test1_baseline"].append(r)
            toks = [s.get("tokens") for s in r["segments"]]
            print(f"{f.name[:30]:30s} {r['audio_s']:5.1f} s  seg {len(r['segments'])}  special {r['special_tokens']:3d}"
                  f"  WER* {r.get('wer_without_special')}  tokens/seg {toks if TOK else 'n/a'}", flush=True)
            if r["special_tokens"]:
                failing.append((f, lang, ref, audio))
                for i, s in enumerate(r["segments"]):
                    if s["special_tokens"]:
                        print(f"    segment {i}: {short(str(s.get('text', '')))}", flush=True)

        print(f"\n== Test 2: window shift ({len(failing)} failing files)", flush=True)
        for f, lang, ref, audio in failing:
            for sh in shifts:
                pad = np.zeros(int(sh * RATE), np.float32)
                r = with_wer(transcribe(model, np.concatenate([pad, audio]), lang), ref)
                r.update(file=f.name, shift_s=sh)
                result["test2_shift"].append(r)
                print(f"{f.name[:30]:30s} +{sh:3.1f} s  special {r['special_tokens']:3d}  "
                      f"WER* {r.get('wer_without_special')}  {short(r['text']) if r['special_tokens'] else ''}",
                      flush=True)

        print("\n== Test 3: single windows", flush=True)
        w = int(a.window * RATE)
        for f, lang, ref, audio in failing:
            for k, start in enumerate(range(0, len(audio), w)):
                piece = audio[start:start + w]
                if len(piece) < RATE:  # skip tails under 1 s
                    continue
                r = transcribe(model, piece, lang)
                r.update(file=f.name, window=k, start_s=round(start / RATE, 1),
                         end_s=round((start + len(piece)) / RATE, 1))
                result["test3_windows"].append(r)
                print(f"{f.name[:30]:30s} {r['start_s']:5.1f}-{r['end_s']:5.1f} s  special {r['special_tokens']:3d}  "
                      f"{short(r['text'], 90)}", flush=True)
    finally:
        model.release(); vdevice.release()
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print("\nResults:", out)
        print("API (generation parameters):", result["api"].get("generate_all_segments", {}).get("signature"))


if __name__ == "__main__":
    main()
