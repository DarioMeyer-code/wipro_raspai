#!/usr/bin/env python3
"""Speech-to-text measurement with Whisper-Base on the Hailo-10H.

Uses the same HailoRT calls as stt_file.py (VDevice, Speech2Text, generate_all_segments)
on three groups of WAV files and writes one CSV row per run:
  own   - own recordings with the Jabra SPEAK 510 (test_de.wav, test_en.wav), reference text below
  short - 5 clips per language with a known transcript, 8 to 20 s
          English: LibriSpeech test-clean, German: Multilingual LibriSpeech (MLS) German test,
          both CC BY 4.0, downloaded once through the Hugging Face dataset viewer API
  long  - consecutive clips of the same recording joined to about 30 s and 60 s per language
Per run: transcription time, real-time factor, number of segments, word error rate (WER),
temperature, get_throttled, CPU load and RAM from the Netdata API.
WER normalization: lower case, punctuation removed, "ß" counted as "ss".

Usage on the Pi:  python3 benchmark_stt.py [--runs 3] [--own-dir ~/Documents/Capabilities/Speech_to_Text]
Needs: hailo_platform (system package), numpy, ffmpeg (to convert the downloaded clips).
Clips are stored in ./clips/ and reused; results in ./stt_results_<date>.csv."""
import argparse, csv, json, os, re, subprocess, time, urllib.parse, urllib.request, wave
from datetime import datetime
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
os.environ.setdefault("HAILORT_LOGGER_PATH", str(BASE))
from hailo_platform import VDevice  # noqa: E402
from hailo_platform.genai import Speech2Text, Speech2TextTask  # noqa: E402

HEF = "/usr/local/hailo/resources/models/hailo10h/Whisper-Base.hef"
NETDATA = "http://localhost:19999"
RATE = 16000
DATASETS = {  # language: (dataset, config, split, text field)
    "en": ("openslr/librispeech_asr", "clean", "test", "text"),
    "de": ("facebook/multilingual_librispeech", "german", "test", "transcript"),
}
OWN = [("test_de.wav", "de", "Hallo, ich heisse Fabio und wohne in Rothenburg."),
       ("test_en.wav", "en", "Go. Hello my name is Fabio I'm living here in Rothenburg in")]


# ------------------------------------------------------------------ helpers

def words(text):
    text = text.lower().replace("ß", "ss").replace("’", "'")
    return re.sub(r"[^\w'\s]", " ", text).split()


def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    prev = list(range(len(h) + 1))
    for i, a in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, b in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b))
        prev = cur
    return prev[-1], len(r)


def read_wav(path):
    with wave.open(str(path), "rb") as wf:
        assert wf.getsampwidth() == 2 and wf.getframerate() == RATE and wf.getnchannels() == 1, f"{path}: need 16 kHz mono 16 bit"
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def write_wav(path, audio):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(RATE)
        wf.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def get_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def vc(cmd):
    return subprocess.run(["vcgencmd", cmd], capture_output=True, text=True).stdout.strip().split("=")[-1]


def netdata(chart, after, before):
    try:
        d = get_json(f"{NETDATA}/api/v1/data?chart={chart}&after={after}&before={max(before, after + 1)}&points=1&group=average&format=json", 10)
        return dict(zip(d["labels"][1:], d["data"][0][1:]))
    except Exception:
        return {}


# ------------------------------------------------------------------ clips

def fetch_rows(lang, n=60):
    ds, cfg, split, _ = DATASETS[lang]
    q = urllib.parse.urlencode({"dataset": ds, "config": cfg, "split": split, "offset": 0, "length": n})
    return get_json(f"https://datasets-server.huggingface.co/rows?{q}", 60)["rows"]


def download_clip(lang, row, clip_dir):
    rid = row["row"]["id"]
    out = clip_dir / f"{lang}_{rid}.wav"
    if not out.exists():
        src = row["row"]["audio"][0]["src"]
        tmp = clip_dir / f"tmp_{lang}_{rid}"
        urllib.request.urlretrieve(src, tmp)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-ar", str(RATE), "-ac", "1",
                        "-c:a", "pcm_s16le", str(out)], check=True)
        tmp.unlink()
    return out


def prepare_clips(clip_dir):
    """Returns list of (file, group, language, reference, source ids)."""
    clip_dir.mkdir(exist_ok=True)
    items = []
    for lang, (ds, _, _, field) in DATASETS.items():
        rows = fetch_rows(lang)
        # long: consecutive rows from the start (same speaker and chapter as far as possible)
        audio, refs, ids, done = [], [], [], set()
        for row in rows:
            p = download_clip(lang, row, clip_dir)
            audio.append(read_wav(p)); audio.append(np.zeros(int(0.3 * RATE), np.float32))
            refs.append(row["row"][field]); ids.append(row["row"]["id"])
            total = sum(len(a) for a in audio) / RATE
            for target in (30, 60):
                if total >= target and target not in done:
                    f = clip_dir / f"{lang}_long{target}.wav"
                    write_wav(f, np.concatenate(audio))
                    items.append((f, f"long{target}", lang, " ".join(refs), f"{ds}: {ids[0]} to {ids[-1]}"))
                    done.add(target)
            if len(done) == 2:
                break
        # short: first 5 rows with 8 to 20 s
        n = 0
        for row in rows:
            p = download_clip(lang, row, clip_dir)
            d = len(read_wav(p)) / RATE
            if 8 <= d <= 20:
                items.append((p, "short", lang, row["row"][field], f"{ds}: {row['row']['id']}"))
                n += 1
                if n == 5:
                    break
    return items


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--own-dir", default=str(Path.home() / "Documents/Capabilities/Speech_to_Text"))
    a = ap.parse_args()

    items = [(Path(a.own_dir) / f, "own", l, r, "own recording") for f, l, r in OWN if (Path(a.own_dir) / f).exists()]
    print("preparing clips ...", flush=True)
    items += prepare_clips(BASE / "clips")
    print(f"{len(items)} files", flush=True)

    t0 = time.perf_counter()
    vdevice = VDevice()
    model = Speech2Text(vdevice, HEF)
    print(f"model load: {time.perf_counter() - t0:.2f} s", flush=True)

    out = BASE / f"stt_results_{datetime.now():%Y%m%d_%H%M}.csv"
    rows = []
    try:
        for f, group, lang, ref, src in items:
            audio = read_wav(f).astype("<f4")
            dur = len(audio) / RATE
            for run in range(1, a.runs + 1):
                s0 = time.time(); p0 = time.perf_counter()
                segs = model.generate_all_segments(audio_data=audio, task=Speech2TextTask.TRANSCRIBE,
                                                   language=lang, timeout_ms=180000)
                sec = time.perf_counter() - p0; s1 = time.time()
                text = "".join(s.text for s in segs).strip() if segs else ""
                errs, n = wer(ref, text)
                cpu = netdata("system.cpu", int(s0), int(s1)); ram = netdata("system.ram", int(s0), int(s1))
                row = {"file": f.name, "group": group, "language": lang, "run": run, "audio_s": round(dur, 2),
                       "transcribe_s": round(sec, 3), "rtf": round(sec / dur, 4), "segments": len(segs or []),
                       "ref_words": n, "word_errors": errs, "wer": round(errs / n, 4) if n else "",
                       "temp_c": vc("measure_temp").replace("'C", ""), "throttled": vc("get_throttled"),
                       "cpu_total_pct": round(sum(v for v in cpu.values() if isinstance(v, (int, float))), 1) if cpu else "",
                       "ram_used_mib": round(ram.get("used", 0)) if ram else "",
                       "start_unix": int(s0), "end_unix": int(s1), "source": src, "reference": ref, "text": text}
                rows.append(row)
                print(f"{group:7s} {lang} {f.name[:28]:28s} {dur:5.1f} s  run {run}: {sec:5.2f} s  RTF {row['rtf']:.3f}  "
                      f"seg {row['segments']}  WER {row['wer']}  {row['temp_c']} °C {row['throttled']}", flush=True)
    finally:
        model.release(); vdevice.release()
        if rows:
            with open(out, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
            print("Results:", out)


if __name__ == "__main__":
    main()
