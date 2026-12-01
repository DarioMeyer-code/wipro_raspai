#!/usr/bin/env python3
"""Same prompt set for every hailo-ollama model: response time, reply length, tokens if reported,
temperature, and CPU load and RAM from the Netdata API for each phase.
Usage on the Pi (hailo-ollama must be running):  python3 benchmark_llm.py [--models m1 m2 ...]
Writes llm_results_<date>.csv next to the script. Standard library only."""
import argparse, csv, json, os, subprocess, time, urllib.request
from datetime import datetime

OLLAMA = "http://localhost:8000"
NETDATA = "http://localhost:19999"
PROMPTS = [
    ("en_fact", "Explain in three sentences what an edge AI accelerator is."),
    ("en_translate", "Translate to French: The cat is on the table."),
    ("de_question", "Nenne drei Vorteile, wenn ein Sprachmodell lokal statt in der Cloud läuft. Antworte auf Deutsch."),
]

def post(path, body, timeout=600):
    req = urllib.request.Request(OLLAMA + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode()

def get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())

def temp():
    out = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True).stdout
    return out.strip().split("=")[-1].replace("'C", "")

def throttled():
    return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True).stdout.strip().split("=")[-1]

def netdata(chart, after, before):
    """Average per dimension over [after, before]; empty dict if Netdata does not answer."""
    try:
        d = get(f"{NETDATA}/api/v1/data?chart={chart}&after={after}&before={max(before, after + 1)}&points=1&group=average&format=json")
        return dict(zip(d["labels"][1:], d["data"][0][1:]))
    except Exception as e:
        return {"error": str(e)}

def run(model, name, prompt):
    t0 = time.time()
    try:
        raw = post("/api/chat", {"model": model, "stream": False, "messages": [{"role": "user", "content": prompt}]})
        err = ""
    except Exception as e:
        raw, err = "", str(e)
    t1 = time.time()
    try:
        d = json.loads(raw)
    except Exception:
        d = {}
    text = d.get("message", {}).get("content", "")
    cpu = netdata("system.cpu", int(t0), int(t1))
    ram = netdata("system.ram", int(t0), int(t1))
    return {
        "model": model, "prompt": name, "start_unix": int(t0), "end_unix": int(t1),
        "wall_s": round(t1 - t0, 2), "reply_chars": len(text), "reply_words": len(text.split()),
        "eval_count": d.get("eval_count", ""), "eval_duration_ns": d.get("eval_duration", ""),
        "keys": " ".join(sorted(d.keys())), "temp_c": temp(), "throttled": throttled(),
        "cpu_total_pct": round(sum(v for k, v in cpu.items() if k != "error" and isinstance(v, (int, float))), 1) if "error" not in cpu else cpu["error"],
        "ram_used_mib": round(ram.get("used", 0), 0) if "error" not in ram else ram["error"],
        "error": err, "reply_start": text[:200].replace("\n", " "),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help="default: all models from /hailo/v1/list")
    a = ap.parse_args()
    models = a.models or get(OLLAMA + "/hailo/v1/list")["models"]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"llm_results_{datetime.now():%Y%m%d_%H%M}.csv")
    rows = []
    for m in models:
        print(f"== {m}: pull", flush=True)
        t0 = time.time()
        try:
            post("/api/pull", {"model": m, "stream": False}, timeout=3600)
            print(f"   pull done in {time.time() - t0:.0f} s", flush=True)
        except Exception as e:
            print(f"   pull failed: {e}", flush=True)
        r = run(m, "warmup_load", PROMPTS[0][1])          # first request loads the model
        rows.append(r); print(f"   warmup (incl. load): {r['wall_s']} s {r['error']}", flush=True)
        for name, p in PROMPTS:
            r = run(m, name, p); rows.append(r)
            print(f"   {name:13s} {r['wall_s']:6.1f} s  {r['reply_words']:4d} words  eval_count={r['eval_count']}  "
                  f"CPU {r['cpu_total_pct']} %  RAM {r['ram_used_mib']} MiB  {r['temp_c']} °C  {r['throttled']} {r['error']}", flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("Results:", out)

if __name__ == "__main__":
    main()
