#!/usr/bin/env python3
"""Speech-to-text with Whisper-Base on the Hailo-10H: command line and small web UI.

Based on the official hailo-apps example simple_whisper_chat (MIT license), which
transcribes one WAV file in English. Additions:
  - choose the language (--language), the example has language="en" in the code
  - accepts WAV files with any sample rate, mono or stereo (converted to 16 kHz mono)
  - measures load time, transcription time and real-time factor
  - optional word error rate against a reference sentence
  - web UI: record with the USB microphone on the Pi, or upload a WAV file
  - every result is appended to logs/transcripts.csv

Original: hailo-apps 26.10.0 (commit c61f843), hailo_apps/python/gen_ai_apps/simple_whisper_chat/simple_whisper_chat.py
Copyright (c) 2024 Hailo, license: MIT (full text below), https://github.com/hailo-ai/hailo-apps/blob/main/LICENSE

Command line:  python3 stt_file.py test_en.wav --language en [--reference "..."]
Web UI:        ./venv/bin/python stt_file.py --serve --port 8020
"""

# The parts taken from simple_whisper_chat are under the following license:
#
# MIT License
#
# Copyright (c) 2024 Hailo
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


import argparse
import csv
import html
import io
import os
import re
import signal
import subprocess
import sys
import threading
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
REC_DIR = BASE_DIR / "recordings"
LOG_DIR.mkdir(exist_ok=True)
REC_DIR.mkdir(exist_ok=True)
# Must be set before hailo_platform is imported, otherwise HailoRT writes hailort.log
# into the current directory (or warns if it cannot).
os.environ.setdefault("HAILORT_LOGGER_PATH", str(LOG_DIR))

from hailo_platform import VDevice  # noqa: E402
from hailo_platform.genai import Speech2Text, Speech2TextTask  # noqa: E402

DEFAULT_HEF = "/usr/local/hailo/resources/models/hailo10h/Whisper-Base.hef"
DEFAULT_MIC = "plughw:CARD=USB,DEV=0"  # Jabra SPEAK 510, see `arecord -l`
TARGET_RATE = 16000
MAX_RECORD_S = 60  # a recording stops by itself after this time
CSV_PATH = LOG_DIR / "transcripts.csv"
CSV_FIELDS = ["timestamp", "source", "file", "language", "audio_s", "input_rate",
              "input_channels", "transcribe_s", "rtf", "wer", "reference", "text"]
LANGUAGES = {"de": "Deutsch", "en": "English", "fr": "Français", "it": "Italiano",
             "es": "Español", "pt": "Português", "nl": "Nederlands"}


# ---------------------------------------------------------------- audio helpers

def read_wav(data: bytes):
    """Read 16-bit PCM WAV bytes. Returns float32 mono at 16 kHz plus input info."""
    with wave.open(io.BytesIO(data), "rb") as wf:
        rate, channels, width = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if width != 2:
        raise ValueError(f"only 16-bit PCM WAV is supported (file has {8 * width} bit)")
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != TARGET_RATE and len(audio) > 1:
        # Linear interpolation, no anti-aliasing filter: good enough for tests,
        # record at 16 kHz for best results.
        n_out = int(round(len(audio) * TARGET_RATE / rate))
        x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
    return audio.astype("<f4"), {"input_rate": rate, "input_channels": channels}


def normalise_words(text: str):
    text = text.lower().replace("ß", "ss").replace("’", "'")  # Swiss spelling: ß counts as ss
    return re.sub(r"[^\w'\s]", " ", text).split()


def word_error_rate(reference: str, hypothesis: str):
    """WER = (substitutions + deletions + insertions) / words in the reference."""
    ref, hyp = normalise_words(reference), normalise_words(hypothesis)
    if not ref:
        return None
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)


def append_csv(row: dict):
    new = not CSV_PATH.exists()
    with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


# ---------------------------------------------------------------- Hailo model

class WhisperHailo:
    """Loads Whisper-Base once and keeps it on the Hailo-10H until close()."""

    def __init__(self, hef_path: str):
        if not Path(hef_path).is_file():
            sys.exit(f"HEF not found: {hef_path}\n"
                     "Download it with: hailo-download-resources --group whisper_chat --arch hailo10h")
        t0 = time.perf_counter()
        self.vdevice = VDevice()
        self.model = Speech2Text(self.vdevice, hef_path)
        self.load_s = time.perf_counter() - t0
        self.hef_path = hef_path
        self.lock = threading.Lock()  # the Hailo-10H handles one request at a time

    def transcribe(self, audio: np.ndarray, language: str, timeout_ms: int = 60000):
        with self.lock:
            t0 = time.perf_counter()
            segments = self.model.generate_all_segments(
                audio_data=audio, task=Speech2TextTask.TRANSCRIBE,
                language=language, timeout_ms=timeout_ms)
            seconds = time.perf_counter() - t0
        text = "".join(seg.text for seg in segments).strip() if segments else ""
        return text, seconds, len(segments or [])

    def close(self):
        for obj in (getattr(self, "model", None), getattr(self, "vdevice", None)):
            try:
                if obj is not None:
                    obj.release()
            except Exception as exc:  # cleanup must not hide the real error
                print(f"warning while releasing: {exc}", file=sys.stderr)


def run_once(whisper: WhisperHailo, data: bytes, source: str, name: str,
             language: str, reference: str = "") -> dict:
    audio, info = read_wav(data)
    audio_s = len(audio) / TARGET_RATE
    text, seconds, n_seg = whisper.transcribe(audio, language)
    wer = word_error_rate(reference, text) if reference.strip() else None
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "source": source,
           "file": name, "language": language, "audio_s": round(audio_s, 2),
           "transcribe_s": round(seconds, 2),
           "rtf": round(seconds / audio_s, 3) if audio_s else "",
           "wer": round(wer, 3) if wer is not None else "", "reference": reference.strip(),
           "text": text, **info}
    append_csv(row)
    row["segments"] = n_seg
    return row


# ---------------------------------------------------------------- web UI

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Speech-to-Text on Hailo-10H</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:920px;margin:24px auto;padding:0 16px;color:#222}
 h1{font-size:1.4rem} fieldset{border:1px solid #ccc;border-radius:8px;margin:12px 0;padding:12px}
 label{margin-right:12px} input[type=text]{width:100%;box-sizing:border-box;padding:6px}
 button{padding:6px 14px;margin-top:8px;cursor:pointer} #status{margin:10px 0;color:#555}
 #result{font-size:1.15rem;background:#f4f6f8;border-radius:8px;padding:12px;min-height:1.5em}
 table{border-collapse:collapse;width:100%;font-size:.85rem;margin-top:12px}
 td,th{border-bottom:1px solid #ddd;padding:4px 6px;text-align:left;vertical-align:top}
 .muted{color:#777;font-size:.85rem}
</style></head><body>
<h1>Speech-to-Text &middot; Whisper-Base on Hailo-10H</h1>
<p class="muted">Model: __HEF__ &middot; loaded in __LOAD__ s &middot; microphone: __MIC__</p>
<fieldset><legend>Settings</legend>
 <label>Language <select id="lang">__LANG_OPTIONS__</select></label>
 <p><label for="ref">Reference sentence (optional, for the word error rate)</label>
 <input type="text" id="ref" placeholder="exactly what is said"></p>
</fieldset>
<fieldset><legend>Record with the microphone on the Pi</legend>
 <button id="rec">Start recording</button>
 <span class="muted">Click again to stop and transcribe. Stops by itself after __MAX__ s.</span>
</fieldset>
<fieldset><legend>Upload a WAV file</legend>
 <input type="file" id="file" accept=".wav,audio/wav"> <button id="up">Transcribe file</button>
</fieldset>
<div id="status">Ready.</div>
<div id="result"></div>
<table><thead><tr><th>Time</th><th>Source</th><th>Lang</th><th>Audio s</th>
<th>Transcribe s</th><th>RTF</th><th>WER</th><th>Text</th></tr></thead><tbody id="hist"></tbody></table>
<script>
const $=id=>document.getElementById(id);
function params(extra){const p=new URLSearchParams({language:$('lang').value,reference:$('ref').value,...extra});return p.toString();}
function busy(on,msg){for(const b of ['rec','up'])$(b).disabled=on;$('status').textContent=msg;}
async function call(url,opts){
  const r=await fetch(url,opts);const j=await r.json();
  if(!r.ok)throw new Error(j.detail||r.statusText);return j;}
function show(j){
  $('result').textContent=j.text||'(no text)';
  $('status').textContent=`${j.audio_s} s audio, transcribed in ${j.transcribe_s} s (RTF ${j.rtf})`+
    (j.wer!==''?`, WER ${(j.wer*100).toFixed(1)} %`:'')+
    (j.input_rate!=16000||j.input_channels!=1?` · converted from ${j.input_rate} Hz, ${j.input_channels} ch`:'');
  loadHistory();}
let recTimer=null;
function recIdle(){clearInterval(recTimer);recTimer=null;$('rec').textContent='Start recording';
  for(const b of ['rec','up'])$(b).disabled=false;}
$('rec').onclick=async()=>{
  if(!recTimer){
    try{await call('/api/record/start',{method:'POST'});}catch(e){$('status').textContent='Error: '+e.message;return;}
    const t0=Date.now();$('rec').textContent='Stop and transcribe';$('up').disabled=true;
    const tick=()=>$('status').textContent=`Recording ... ${((Date.now()-t0)/1000).toFixed(0)} s, speak now`;
    tick();recTimer=setInterval(tick,500);
  }else{
    clearInterval(recTimer);$('rec').disabled=true;$('status').textContent='Transcribing ...';
    try{show(await call('/api/record/stop?'+params({}),{method:'POST'}));}catch(e){$('status').textContent='Error: '+e.message;}
    finally{recIdle();}
  }};
$('up').onclick=async()=>{const f=$('file').files[0];if(!f){$('status').textContent='Choose a WAV file first.';return;}
  busy(true,'Transcribing '+f.name+' ...');
  try{show(await call('/api/transcribe?'+params({name:f.name}),{method:'POST',body:f}));}catch(e){$('status').textContent='Error: '+e.message;}
  finally{for(const b of ['rec','up'])$(b).disabled=false;}};
async function loadHistory(){const rows=await call('/api/history');
  $('hist').innerHTML=rows.map(r=>`<tr><td>${r.timestamp.slice(11)}</td><td>${r.source}</td><td>${r.language}</td>`+
   `<td>${r.audio_s}</td><td>${r.transcribe_s}</td><td>${r.rtf}</td><td>${r.wer===''?'':(r.wer*100).toFixed(1)+' %'}</td>`+
   `<td>${r.text.replace(/</g,'&lt;')}</td></tr>`).join('');}
loadHistory();
</script></body></html>"""


def serve(whisper: WhisperHailo, host: str, port: int, mic: str):
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import HTMLResponse
    import uvicorn

    app = FastAPI(title="Speech-to-Text Hailo-10H")
    history = []
    options = "".join(f'<option value="{k}">{v} ({k})</option>' for k, v in LANGUAGES.items())
    page = (PAGE.replace("__HEF__", html.escape(Path(whisper.hef_path).name))
                .replace("__LOAD__", f"{whisper.load_s:.1f}")
                .replace("__MIC__", html.escape(mic))
                .replace("__MAX__", str(MAX_RECORD_S))
                .replace("__LANG_OPTIONS__", options))

    def check_language(language: str):
        if language not in LANGUAGES:
            raise HTTPException(400, f"unsupported language: {language}")

    def finish(row):
        history.insert(0, row)
        del history[20:]
        return row

    @app.get("/", response_class=HTMLResponse)
    def index():
        return page

    @app.get("/api/history")
    def get_history():
        return history

    @app.post("/api/transcribe")
    async def transcribe(request: Request, language: str = "de", reference: str = "",
                         name: str = "upload.wav"):
        check_language(language)
        data = await request.body()
        if not data:
            raise HTTPException(400, "empty upload")
        safe = re.sub(r"[^\w.\-]", "_", Path(name).name) or "upload.wav"
        try:
            # run in a worker thread so the server stays responsive
            from starlette.concurrency import run_in_threadpool
            row = await run_in_threadpool(run_once, whisper, data, "upload", safe, language, reference)
        except (ValueError, wave.Error, EOFError) as exc:
            raise HTTPException(400, f"cannot read WAV ({type(exc).__name__}): {exc}")
        (REC_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{safe}").write_bytes(data)  # keep valid uploads only
        return finish(row)

    rec = {"proc": None, "path": None}  # the running arecord process, one at a time
    rec_lock = threading.Lock()

    @app.post("/api/record/start")
    def record_start():
        with rec_lock:
            if rec["proc"] is not None:
                raise HTTPException(409, "a recording is already running")
            path = REC_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_rec.wav"
            cmd = ["arecord", "-q", "-D", mic, "-f", "S16_LE", "-r", str(TARGET_RATE),
                   "-c", "1", "-d", str(MAX_RECORD_S), str(path)]
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            except FileNotFoundError as exc:
                raise HTTPException(500, f"arecord failed: {exc}")
            time.sleep(0.3)  # arecord exits at once if the device is missing or busy
            if proc.poll() is not None:
                raise HTTPException(500, f"arecord failed: {proc.stderr.read().strip()}")
            rec["proc"], rec["path"] = proc, path
        return {"recording": True, "max_s": MAX_RECORD_S}

    @app.post("/api/record/stop")
    def record_stop(language: str = "de", reference: str = ""):
        check_language(language)
        with rec_lock:
            proc, path = rec["proc"], rec["path"]
            rec["proc"] = rec["path"] = None
        if proc is None:
            raise HTTPException(409, "no recording is running")
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)  # arecord closes the WAV file properly on SIGINT
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise HTTPException(500, "arecord did not stop")
        if not path.exists() or path.stat().st_size <= 44:  # 44 bytes = WAV header only
            raise HTTPException(500, f"no audio recorded: {proc.stderr.read().strip()}")
        final = path.with_name(path.stem + f"_{language}.wav")
        path.rename(final)
        row = run_once(whisper, final.read_bytes(), "mic", final.name, language, reference)
        return finish(row)

    print(f"Web UI on http://{host}:{port}  (Ctrl+C to stop and release the Hailo-10H)")
    uvicorn.run(app, host=host, port=port, log_level="warning")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Whisper-Base speech-to-text on the Hailo-10H")
    ap.add_argument("audio", nargs="?", help="WAV file to transcribe (command line mode)")
    ap.add_argument("--language", default="de", choices=sorted(LANGUAGES), help="spoken language (default: de)")
    ap.add_argument("--reference", default="", help="reference sentence for the word error rate")
    ap.add_argument("--hef-path", default=DEFAULT_HEF)
    ap.add_argument("--serve", action="store_true", help="start the web UI instead")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8020)
    ap.add_argument("--mic", default=DEFAULT_MIC, help=f"ALSA capture device (default: {DEFAULT_MIC})")
    args = ap.parse_args()
    if not args.serve and not args.audio:
        ap.error("give a WAV file or use --serve")

    whisper = WhisperHailo(args.hef_path)
    print(f"Model loaded in {whisper.load_s:.2f} s: {args.hef_path}")
    try:
        if args.serve:
            serve(whisper, args.host, args.port, args.mic)
        else:
            path = Path(args.audio)
            row = run_once(whisper, path.read_bytes(), "file", path.name, args.language, args.reference)
            print("-" * 60)
            print(row["text"] or "(no text)")
            print("-" * 60)
            print(f"audio {row['audio_s']} s ({row['input_rate']} Hz, {row['input_channels']} ch) · "
                  f"transcription {row['transcribe_s']} s · RTF {row['rtf']} · segments {row['segments']}"
                  + (f" · WER {row['wer'] * 100:.1f} %" if row["wer"] != "" else ""))
            print(f"logged to {CSV_PATH}")
    finally:
        whisper.close()


if __name__ == "__main__":
    main()
