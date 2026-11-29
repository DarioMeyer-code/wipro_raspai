#!/usr/bin/env python3
"""QuartzNet 15x5 German on the Hailo-10H: runs the compiled parts one after another.

The model does not compile in one piece (T-STT-03), so it is split into parts
(part1.hef ... partN.hef). All parts are configured on one VDevice with the
round-robin scheduler, the same way the hailo-apps example speech_recognition
runs its separate Whisper encoder and decoder HEFs. The output of each part
(float32) is the input of the next part; HailoRT quantizes and dequantizes.

Preprocessing (64 mel bands as in NeMo) and CTC decoding run on the CPU and come
from quartznet_cpu.py, which must lie in the same folder.

Usage on the Pi (stop hailo-ollama and other Hailo programs first):
    python3 quartznet_hailo.py test_de.wav --reference "Hallo, ich heisse Fabio und wohne in Rothenburg."
    python3 quartznet_hailo.py test_de.wav --hef-dir ~/speechToTextExternalModels/quartznet_de
"""
import argparse
import os
import time
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("HAILORT_LOGGER_PATH", str(HERE))  # before hailo_platform is imported

import numpy as np  # noqa: E402
from hailo_platform import FormatType, HailoSchedulingAlgorithm, VDevice  # noqa: E402

from quartznet_cpu import (SAMPLE_RATE, ctc_greedy, load_vocab, read_wav,  # noqa: E402
                           windows_10s, word_error_rate)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav")
    ap.add_argument("--reference", default="")
    ap.add_argument("--hef-dir", default=str(Path.home() / "speechToTextExternalModels" / "quartznet_de"))
    ap.add_argument("--vocab", default=str(HERE / "vocab.txt"))
    ap.add_argument("--timeout-ms", type=int, default=10000)
    args = ap.parse_args()

    hefs = sorted(Path(args.hef_dir).glob("part*.hef"), key=lambda p: int(p.stem[4:]))
    if not hefs:
        raise SystemExit(f"no part*.hef in {args.hef_dir}")
    print("parts:", " -> ".join(p.name for p in hefs))

    vocab = load_vocab(args.vocab)
    audio = read_wav(args.wav)
    t0 = time.perf_counter()
    windows = windows_10s(audio)                          # [n, 64, 1000]
    t_pre = time.perf_counter() - t0

    params = VDevice.create_params()
    params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN

    with VDevice(params) as vdevice:
        t0 = time.perf_counter()
        models = []
        for hef in hefs:
            m = vdevice.create_infer_model(str(hef))
            m.input().set_format_type(FormatType.FLOAT32)
            m.output().set_format_type(FormatType.FLOAT32)
            models.append(m)
        with ExitStack() as stack:
            cfgs = [stack.enter_context(m.configure()) for m in models]
            bindings = [c.create_bindings() for c in cfgs]
            t_load = time.perf_counter() - t0

            texts, t_parts = [], np.zeros(len(models))
            t_start = time.perf_counter()
            for win in windows:
                x = np.ascontiguousarray(win.T)           # NHWC with H = 1: [1000, 64]
                for k, (m, c, b) in enumerate(zip(models, cfgs, bindings)):
                    tk = time.perf_counter()
                    b.input().set_buffer(np.ascontiguousarray(x.reshape(m.input().shape), dtype=np.float32))
                    b.output().set_buffer(np.empty(m.output().shape, dtype=np.float32))
                    c.run([b], args.timeout_ms)
                    x = b.output().get_buffer()
                    t_parts[k] += time.perf_counter() - tk
                logits = x.reshape(-1, x.shape[-1])            # [500, 32]
                texts.append(ctc_greedy(logits, vocab))
            t_infer = time.perf_counter() - t_start

    text = " ".join(t for t in texts if t)
    audio_s = len(audio) / SAMPLE_RATE
    print("-" * 60)
    print(text or "(no text)")
    print("-" * 60)
    print(f"audio {audio_s:.2f} s in {len(windows)} window(s) of 10 s")
    print(f"load {len(models)} parts: {t_load:.2f} s | preprocessing (CPU): {t_pre:.3f} s | "
          f"Hailo, all parts: {t_infer:.3f} s | real-time factor (pre + Hailo): {(t_pre + t_infer) / audio_s:.3f}")
    print("per part (s): " + ", ".join(f"{h.stem} {t:.3f}" for h, t in zip(hefs, t_parts)))
    if args.reference:
        print(f"WER: {word_error_rate(args.reference, text) * 100:.1f} %")


if __name__ == "__main__":
    main()
