"""Map the LEAP grasp APERTURE: where each fingertip sits in the palm frame as
the hand closes. This reveals where the thumb opposes the fingers (the true grip
center) and at what close fraction an object would be caged.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import mujoco
from robot_llm.grasp import GraspSystem, TIPS, N_ARM

g = GraspSystem(obj_shape="sphere")
tipnames = ["index", "middle", "ring", "THUMB"]

for frac in [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]:
    g.d.qpos[:N_ARM] = g.home
    g.d.qpos[N_ARM:N_ARM + 16] = g.hand_ctrl(frac)
    g.d.ctrl[N_ARM:] = g.hand_ctrl(frac)
    mujoco.mj_forward(g.m, g.d)
    Rp = g.d.xmat[g.ee].reshape(3, 3)
    pp = g.d.xpos[g.ee]
    print(f"--- close={frac:.1f} (palm-frame x=fwd y=left z=up, cm) ---", flush=True)
    tips_pf = []
    for nm, t in zip(tipnames, g.tips):
        pf = (Rp.T @ (g.d.xpos[t] - pp)) * 100
        tips_pf.append(pf)
        print(f"   {nm:7s} {pf.round(1)}", flush=True)
    tips_pf = np.array(tips_pf)
    fingers_c = tips_pf[:3].mean(axis=0)
    thumb = tips_pf[3]
    gap = np.linalg.norm(fingers_c - thumb)
    mid = (fingers_c + thumb) / 2
    print(f"   finger_centroid={fingers_c.round(1)}  thumb={thumb.round(1)}  "
          f"opp_gap={gap:.1f}cm  midpoint={mid.round(1)}", flush=True)
print("APERTURE_DONE", flush=True)
