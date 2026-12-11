"""Builds a calibration set for `hailo optimize`.

- Letterbox resize to 416x416 (aspect ratio kept, padding = 0)
- BGR like OpenCV (NanoDet from the OpenCV Zoo expects BGR)
- NO normalization: values 0..255, mean/std are in the model script
- Layout NHWC float32: (N, 416, 416, 3)

Usage:  python make_calib.py <image_dir> <output.npy> [--count 512] [--seed 0]
"""
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 416
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def letterbox(img: Image.Image, size: int = SIZE) -> np.ndarray:
    w, h = img.size
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = img.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    rgb = np.asarray(canvas, dtype=np.float32)
    return rgb[..., ::-1]  # RGB -> BGR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image_dir")
    ap.add_argument("output")
    ap.add_argument("--count", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    files = sorted(p for p in Path(args.image_dir).rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"No images found in {args.image_dir}")
    random.Random(args.seed).shuffle(files)
    files = files[: args.count]

    data = np.zeros((len(files), SIZE, SIZE, 3), dtype=np.float32)
    for i, f in enumerate(files):
        data[i] = letterbox(Image.open(f).convert("RGB"))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(files)}")

    np.save(args.output, data)
    print(f"Saved: {args.output}  shape={data.shape}  min={data.min():.0f} max={data.max():.0f}")


if __name__ == "__main__":
    main()
