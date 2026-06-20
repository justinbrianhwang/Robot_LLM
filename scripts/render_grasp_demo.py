"""Record a video of the WORKING top-down grasp across a few object positions.
Uses the calibrated geometry: topdown orientation + cage-center goff.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot_llm.paths import ROOT, OUTPUT_DIR, MENAGERIE_DIR
import numpy as np
import mujoco
import imageio.v2 as imageio
from robot_llm.grasp import GraspSystem

TOPDOWN = np.column_stack([[1, 0, 0], [0, 1, 0], [0, 0, 1]]).astype(float)
GOFF = np.array([-0.03, -0.02, -0.10])
CLOSE = 0.9

g = GraspSystem(obj_shape="sphere")
r = mujoco.Renderer(g.m, 720, 1280)
cam = mujoco.mj_name2id(g.m, mujoco.mjtObj.mjOBJ_CAMERA, "demo")
render = lambda: (r.update_scene(g.d, camera=cam), r.render())[1]

out = os.path.join(OUTPUT_DIR, "grasp_demo.mp4")
writer = imageio.get_writer(out, fps=30, macro_block_size=1)

positions = [
    np.array([0.45, 0.00, 0.225]),
    np.array([0.42, 0.04, 0.225]),
    np.array([0.48, -0.04, 0.225]),
]
n_held = 0
for i, cube in enumerate(positions):
    dz, held = g.grasp_and_lift(cube, TOPDOWN, GOFF, CLOSE, writer=writer, render=render)
    cz = float(g.d.xpos[g.cube][2])
    n_held += int(held)
    print(f"pos{i} {cube.round(2)} final_z={cz:.3f} dz={dz:+.3f} held={held}", flush=True)
    # hold a beat at the top
    for _ in range(15):
        g.step(g.ik(cube + np.array([0, 0, 0.18]), TOPDOWN, GOFF, g.home), CLOSE, 2)
        writer.append_data(render())

writer.close()
print(f"HELD {n_held}/{len(positions)}  saved {out}", flush=True)
print("DEMO_DONE", flush=True)
