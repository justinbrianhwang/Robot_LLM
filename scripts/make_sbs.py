"""Stitch two videos side-by-side with labels. Usage:
  python make_sbs.py left.mp4 "LEFT LABEL" right.mp4 "RIGHT LABEL" out.mp4
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont


def label(frame, text):
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 34)
    except Exception:
        font = ImageFont.load_default()
    d.rectangle([0, 0, 430, 50], fill=(0, 0, 0))
    d.text((14, 8), text, fill=(255, 255, 255), font=font)
    return np.asarray(img)


def read(path):
    return [f for f in imageio.get_reader(path, "ffmpeg")]


def main():
    lpath, ltxt, rpath, rtxt, out = sys.argv[1:6]
    L, R = read(lpath), read(rpath)
    n = max(len(L), len(R))
    L += [L[-1]] * (n - len(L))
    R += [R[-1]] * (n - len(R))
    w = imageio.get_writer(out, fps=30, macro_block_size=1)
    for lf, rf in zip(L, R):
        w.append_data(np.hstack([label(lf, ltxt), label(rf, rtxt)]))
    w.close()
    print(f"SAVED {out}", flush=True)


if __name__ == "__main__":
    main()
