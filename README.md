# Robot_LLM — Dexterous Pick-and-Place: Hardcoded vs. a Local VLM

A 23-DoF **Franka Panda + LEAP Hand** in **MuJoCo** that grasps and sorts objects,
built to answer one research question:

> **What does a local Vision-Language Model (Qwen2.5-VL-7B) actually buy you for
> dexterous manipulation, compared to hand-written control?**

The same robot, scene, and grasp execution are driven two ways — by explicit code
and by a single natural-language instruction — and measured head-to-head.

<p align="center">
  <img src="assets/pickplace_compare.gif" width="100%"/>
  <br/>
  <em>"Put the red ball in the basket." Left: hardcoded color rule. Right: one VLM prompt. Same robot, different brain.</em>
</p>

---

## TL;DR — what we found

| Approach | Reach task | Grasp task | "Pick the red ball" | What it needs |
|---|---|---|---|---|
| **Hardcoded** (oracle) | pass | **3/3** | pass | an object list, an RGB color rule, exact coordinates — all in code |
| **VLM** (Qwen2.5-VL, zero-shot) | pass | **2/3** | pass | one English sentence |

- **The VLM does not make the robot more precise.** Zero-shot pixel grounding is
  only ~2–4 cm accurate, which is marginal against the grasp's ~2.5 cm tolerance —
  so on the raw grasp task it scores **2/3 vs. the oracle's 3/3**.
- **The VLM buys generality of intent.** One sentence (`"put the red ball in the
  basket"`) replaces an object table, a color rule, and a coordinate lookup, and
  re-targets to new colors/objects with **no code change**.
- A from-scratch **PPO** finger-control policy **does not** beat the scripted grasp
  (~15% vs. 100%) — with scripted perception, *learned control* is the bottleneck,
  the mirror image of *learned perception* being the bottleneck under scripted control.

For the full module map and measurements see [docs/INFRASTRUCTURE.md](docs/INFRASTRUCTURE.md);
for the extended write-up see [docs/COMPARISON.md](docs/COMPARISON.md).

---

## The difference, in one screen

Same task, same robot, same grasp execution. The only thing that changes is **how
the target is decided**.

**Hardcoded** — the *which*, the *color*, and the *where* are all spelled out in code:

```python
# 1. The set of objects must be known in advance.
BALLS = [("ball_red",   ..., [0.85, 0.30, 0.30, 1]),   # rgba listed by hand
         ("ball_green", ..., [0.30, 0.72, 0.36, 1]),
         ("ball_blue",  ..., [0.30, 0.45, 0.85, 1])]

# 2. "Red" has to be defined as a numeric rule over RGB.
best, best_score = None, -1
for name, _, rgba in BALLS:
    r, g, b = rgba[0], rgba[1], rgba[2]
    redness = r - 0.5 * (g + b)            # hand-written colour rule
    if redness > best_score:
        best_score, best = redness, name

# 3. Target + destination coordinates come from the known scene.
grasp_xy  = ball_pos(best)[:2]
basket_xy = BASKET_POS[:2]                 # basket location hard-coded
```

**VLM** — one English sentence; the model reads the image and decides:

```python
INSTRUCTION = "Put the red ball in the basket."

ball_xy   = vlm.locate("red ball")         # which blob is 'red' -> learned, zero-shot
basket_xy = vlm.locate("the basket")       # what a 'basket' looks like -> learned
```

To re-task — *the green ball into the bowl*, *the darkest cube*, *whatever is
nearest* — the hardcoded path needs new RGB literals, a new rule, and new
coordinates. The VLM path needs a **different sentence**. That is the whole point:
the VLM doesn't make the robot more precise, it moves the intelligence from the
programmer into language.

| | Hardcoded | VLM |
|---|---|---|
| Which objects exist | enumerated in code | discovered from the image |
| Meaning of "red" | `r - 0.5(g+b)` rule | learned visual concept |
| Meaning of "basket" | a fixed coordinate | learned visual concept |
| Re-task to new color/object | **edit code** | **edit the sentence** |
| Target precision | exact (ground truth) | coarse (~cm pixel grounding) |

---

## The grasp itself

The headline result depends on a grasp that actually **holds and lifts** the object
(an earlier version only "tapped" it). The fix was geometric, not learned: a
**top-down cage** where the fingers curl down and the thumb opposes, with the grip
center calibrated ~9 cm below the palm.

<p align="center">
  <img src="assets/grasp_demo.gif" width="48%"/>
  &nbsp;
  <img src="assets/grasp_compare.gif" width="48%"/>
  <br/>
  <em>Left: the validated top-down grasp (+0.22 m lift, 3/3). Right: hardcoded vs. VLM grasp — the VLM miss is a perception-precision error.</em>
</p>

---

## Project structure

```
robot_llm/            # reusable package
  model.py            # Franka+LEAP MuJoCo model (build_model, build_pickplace_model)
  grasp.py            # validated top-down grasp infra (GraspSystem, auto_grasp)
  env.py              # Gymnasium env for learned finger control (LeapGraspEnv)
  vlm.py              # local Qwen2.5-VL policy (grounding + primitive selection)
  paths.py            # repo-relative path resolution
scripts/              # runnable entry points
  pick_place.py       # pick the RED ball -> basket (hardcoded | vlm | both)
  compare_grasp.py    # hardcoded vs VLM grasp (lift) head-to-head
  compare_policies.py # hardcoded vs VLM reaching
  render_grasp_demo.py# record the working grasp video
  calib_aperture.py   # map the LEAP grasp aperture (how the cage forms)
  calib_search.py     # search orientation x grip-center x close -> the held config
  train_grasp.py      # PPO finger-control training
  eval_grasp.py       # evaluate / record the trained policy
  make_sbs.py         # stitch two videos side-by-side
  make_gifs.py        # build the README GIFs from output videos
docs/                 # INFRASTRUCTURE.md, COMPARISON.md
assets/               # GIFs used in this README
```

---

## Setup

Requires **Python 3.10/3.11** and (for the VLM) a CUDA GPU.

```bash
# 1. environment
conda create -n dexterous python=3.11 -y
conda activate dexterous

# 2. install a CUDA build of PyTorch for your GPU (example: CUDA 12.8)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 3. the rest of the deps
pip install -r requirements.txt
pip install -e .            # makes `import robot_llm` work from anywhere

# 4. robot assets (Franka + LEAP) from MuJoCo Menagerie
git clone https://github.com/google-deepmind/mujoco_menagerie.git
```

The Qwen2.5-VL-7B weights download automatically from Hugging Face on first use
(~16 GB). `robot_llm/paths.py` finds `mujoco_menagerie/` inside the repo, or a
sibling checkout next to it.

---

## Usage

```bash
# the headline demo: pick the red ball among red/green/blue, drop it in the basket
python scripts/pick_place.py both          # runs hardcoded AND vlm, writes output/pickplace_*.mp4

# grasp comparison (lift success): hardcoded vs VLM grounding
python scripts/compare_grasp.py both

# record the working grasp on its own
python scripts/render_grasp_demo.py

# rebuild the README GIFs from the videos in output/
python scripts/make_sbs.py output/pickplace_hardcoded.mp4 "HARDCODED" \
       output/pickplace_vlm.mp4 "VLM" output/pickplace_compare.mp4
python scripts/make_gifs.py

# (optional) reinforcement learning for finger control
python scripts/train_grasp.py
python scripts/eval_grasp.py
```

`hardcoded` runs need no model weights; `vlm`/`both` load Qwen2.5-VL.

---

## How the VLM run actually grasps (honest note)

Zero-shot Qwen grounding is only ~cm-coarse, so the `vlm` pipeline uses the standard
language-conditioned-manipulation split, the same one real VLA stacks use:

- **VLM = semantics / selection** — from language it decides *which* object is "the
  red ball" (its grounded point lands nearest the red ball, not the green or blue
  one) and that the destination is "the basket".
- **Scene perception = precision** — the coarse hit is snapped to the nearest actual
  object pose for the final grasp (a stand-in for depth/segmentation).

The hardcoded pipeline, by contrast, supplies *which*, *what color*, and *exactly
where* entirely from code. That difference is the whole point — see
[docs/COMPARISON.md](docs/COMPARISON.md).

---

## Acknowledgements

- [MuJoCo](https://github.com/google-deepmind/mujoco) and [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Franka Panda + LEAP Hand models)
- [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) for the local vision-language model
- [mink](https://github.com/kevinzakka/mink) for differential IK, [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) for PPO
