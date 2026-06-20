"""Convert the demo videos in output/ into compact GIFs in assets/ for the README.
Run after generating the videos (compare_grasp.py, pick_place.py, make_sbs.py)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot_llm.paths import ROOT, OUTPUT_DIR

import numpy as np
import imageio.v2 as imageio
from PIL import Image

ASSETS = os.path.join(ROOT, "assets")
os.makedirs(ASSETS, exist_ok=True)

# (source mp4, output gif, target width px, output fps, frame stride)
JOBS = [
    ("pickplace_compare.mp4", "pickplace_compare.gif", 640, 10, 3),
    ("compare_sbs.mp4",       "grasp_compare.gif",     720, 12, 1),
    ("grasp_demo.mp4",        "grasp_demo.gif",        460, 15, 2),
]


def convert(src, dst, width, fps, stride):
    path = os.path.join(OUTPUT_DIR, src)
    if not os.path.exists(path):
        print(f"skip (missing): {src}")
        return
    reader = imageio.get_reader(path, "ffmpeg")
    frames = []
    for i, fr in enumerate(reader):
        if i % stride:
            continue
        img = Image.fromarray(fr)
        h = int(img.height * width / img.width)
        frames.append(np.asarray(img.resize((width, h), Image.BILINEAR)))
    out = os.path.join(ASSETS, dst)
    imageio.mimsave(out, frames, fps=fps, loop=0)
    mb = os.path.getsize(out) / 1e6
    print(f"SAVED {out}  ({len(frames)} frames, {mb:.1f} MB)")


if __name__ == "__main__":
    for src, dst, w, fps, stride in JOBS:
        convert(src, dst, w, fps, stride)
    print("GIFS_DONE")
