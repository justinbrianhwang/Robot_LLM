# Hardcoded vs VLM — "Put the red ball in the basket"

Same task, same robot (Franka + LEAP), same grasp/place execution, same MuJoCo
scene (a **red**, a **green**, and a **blue** ball on a table + a basket).
The only thing that differs is **how the target is decided**: hand-written code
vs. a single natural-language instruction to a local VLM (Qwen2.5-VL-7B).

- Code: [scripts/pick_place.py](../scripts/pick_place.py) · Scene: [robot_llm/model.py](../robot_llm/model.py) (`build_pickplace_model`)
- Demo: [assets/pickplace_compare.gif](../assets/pickplace_compare.gif) (videos are written to `output/` when you run the scripts)
- Result: **both succeed** (red ball ends in the basket); distractor balls untouched.

---

## The contrast in one screen

### Hardcoded — every step is programmed

```python
# 1. The set of objects must be known in code.
BALLS = [("ball_red", ..., [0.85, 0.30, 0.30, 1]),   # rgba literally listed
         ("ball_green", ..., [0.30, 0.72, 0.36, 1]),
         ("ball_blue", ..., [0.30, 0.45, 0.85, 1])]

# 2. "Red" must be defined as a numeric rule over RGB.
best, best_score = None, -1
for name, _, rgba in BALLS:
    r, g, b = rgba[0], rgba[1], rgba[2]
    redness = r - 0.5 * (g + b)          # hand-written colour rule
    if redness > best_score:
        best_score, best = redness, name

# 3. Target + destination coordinates come from the known scene.
grasp_xy  = ball_pos(best)[:2]
basket_xy = BASKET_POS[:2]               # basket location hard-coded
```

To add a *yellow* ball, a *mug* instead of a basket, or to accept the spoken
order "the darkest ball" — you edit code: new RGB literals, a new colour/shape
rule, new coordinates. The intelligence lives in the programmer.

### VLM — one instruction, the model decides

```python
INSTRUCTION = "Put the red ball in the basket."

# The VLM reads the image + the sentence and grounds the referents it names.
ball_xy   = vlm.locate("red ball")       # which blob is 'red' -> learned, zero-shot
basket_xy = vlm.locate("the basket")     # what a 'basket' looks like -> learned
```

No object list, no RGB math, no per-object coordinates. Change the task by
changing the **sentence** ("put the *green* ball in the *bowl*") — no code edit.
The intelligence lives in the model.

---

## What each component actually knows

| | Hardcoded | VLM |
|---|---|---|
| Which objects exist | enumerated in code (`BALLS`) | discovered from the image |
| Meaning of "red" | `r - 0.5(g+b)` rule | learned visual concept |
| Meaning of "basket" | a known coordinate | learned visual concept |
| Re-task to new color/object | **edit code** | **edit the sentence** |
| Target **precision** | exact (ground-truth pose) | coarse (~4 cm pixel grounding) |
| Robustness to unseen scenes | none | zero-shot generalization |

## Honest note on the hybrid (how the VLM run actually grasps)

Zero-shot Qwen2.5-VL pixel grounding is only **~cm-coarse** (here ~4 cm for the
ball, ~9 cm for the basket — see the measurements in
[INFRASTRUCTURE.md](INFRASTRUCTURE.md) and `compare_grasp.py`), which is wider
than the grasp's ~2.5 cm tolerance. So the VLM run uses the standard VLA-stack
split:

- **VLM = semantics / selection** — from language it decides *which* object is
  "the red ball" (its grounded point lands nearest `ball_red`, not the green or
  blue ball) and that the destination is "the basket".
- **Scene perception = precision** — the coarse hit is snapped to the nearest
  actual object pose for the final grasp (a stand-in for depth/segmentation in a
  real system).

This is the same division of labour used by real language-conditioned
manipulation systems: the language model supplies *what* and *why*; a geometric
perception layer supplies the *exact where*. The hardcoded pipeline, by
contrast, must supply all three from code.

## Takeaway

The VLM does not make the robot more precise — the earlier grasp study
(`compare_grasp.py`: hardcoded 3/3 vs VLM 2/3) shows perception precision is the
bottleneck. What the VLM buys is **generality of intent**: one English sentence
replaces an object table, a colour rule, and a coordinate lookup, and it
re-targets to new colours/objects with no code change. That is the axis on which
the VLM clearly wins.
