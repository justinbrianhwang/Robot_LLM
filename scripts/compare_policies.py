"""Compare a HARDCODED oracle policy vs the LLM (Qwen2.5-VL) zero-shot policy
on the same task, env, action interface, and metrics.

Task: move the dexterous hand to the red cube (reach), then grasp.
  - Hardcoded: chooses primitives from ground-truth cube/EE positions.
  - VLM:       chooses primitives from the camera image only.

Both emit the same discrete primitives and share the exact same IK execution +
metrics, so the only difference is the decision source.

Usage:
  python compare_policies.py hardcoded   # runs now, no weights needed
  python compare_policies.py vlm         # needs Qwen weights
  python compare_policies.py both        # run both and print comparison table
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot_llm.paths import ROOT, OUTPUT_DIR, MENAGERIE_DIR

import math
import os
import sys
import time

import numpy as np
import mujoco
import imageio.v2 as imageio

from robot_llm.model import build_model, home_arm_qpos

W, H, FPS = 1280, 720, 30
N_ARM = 7
STEP = 0.04
MAX_STEPS = 32
SETTLE_FRAMES = 16
SUCCESS_DIST = 0.10  # metres palm-to-cube to count as "reached" (LEAP palm ~8cm)

DELTAS = {
    "move_left": np.array([0.0, STEP, 0.0]),
    "move_right": np.array([0.0, -STEP, 0.0]),
    "move_forward": np.array([STEP, 0.0, 0.0]),
    "move_back": np.array([-STEP, 0.0, 0.0]),
    "move_up": np.array([0.0, 0.0, STEP]),
    "move_down": np.array([0.0, 0.0, -STEP]),
}
INSTRUCTION = "Move the hand to the red cube, then grasp it."


class Env:
    """Shared environment + identical primitive execution for both policies."""

    def __init__(self):
        self.home = home_arm_qpos()
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        self.lo = self.model.actuator_ctrlrange[:, 0].copy()
        self.hi = self.model.actuator_ctrlrange[:, 1].copy()
        self.ee = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "leap_palm")
        self.cube = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "object")
        self.renderer = mujoco.Renderer(self.model, height=H, width=W)
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "demo")
        self.substeps = max(1, round((1.0 / FPS) / self.model.opt.timestep))
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.arm_q = self.home.copy()
        self.hand_ctrl = self.lo[N_ARM:].copy()
        self.data.qpos[:N_ARM] = self.arm_q
        mujoco.mj_forward(self.model, self.data)
        self.target = self.ee_pos().copy()
        self.min_dist = self.dist()  # closest the palm gets to the cube this episode

    def ee_pos(self):
        return self.data.xpos[self.ee].copy()

    def cube_pos(self):
        return self.data.xpos[self.cube].copy()

    def dist(self):
        return float(np.linalg.norm(self.ee_pos() - self.cube_pos()))

    def render(self):
        self.renderer.update_scene(self.data, camera=self.cam_id)
        return self.renderer.render()

    def raycast_pixel(self, fx, fy):
        """Unproject a normalized [0,1] pixel through the demo camera into the
        scene; return the 3D hit point (or None). No object coordinates are used."""
        cid = self.cam_id
        cam_pos = self.data.cam_xpos[cid].copy()
        Rm = self.data.cam_xmat[cid].reshape(3, 3)
        right, upv, back = Rm[:, 0], Rm[:, 1], Rm[:, 2]
        forward = -back
        tan_v = math.tan(math.radians(self.model.cam_fovy[cid]) / 2)
        ndc_x, ndc_y = fx * 2 - 1, 1 - fy * 2
        ray = forward + ndc_x * (W / H) * tan_v * right + ndc_y * tan_v * upv
        ray = ray / np.linalg.norm(ray)
        geomid = np.zeros(1, dtype=np.int32)
        dist = mujoco.mj_ray(self.model, self.data, cam_pos, ray, None, 1, -1, geomid)
        if dist < 0:
            return None
        return cam_pos + dist * ray

    def servo_to(self, target, writer):
        """One IK macro-step toward a FIXED 3D target, recording frames."""
        self._ik(target)
        for _ in range(SETTLE_FRAMES):
            self.data.ctrl[:N_ARM] = self.arm_q
            self.data.ctrl[N_ARM:] = self.hand_ctrl
            for _ in range(self.substeps):
                mujoco.mj_step(self.model, self.data)
            self.min_dist = min(self.min_dist, self.dist())
            writer.append_data(self.render())

    def _ik(self, target, iters=20):
        """Iterate DLS-IK to converge arm_q onto target, without disturbing the
        live physics state (snapshot/restore qpos+qvel around the solve)."""
        qpos0, qvel0 = self.data.qpos.copy(), self.data.qvel.copy()
        aq = self.arm_q.copy()
        for _ in range(iters):
            self.data.qpos[:N_ARM] = aq
            mujoco.mj_forward(self.model, self.data)
            err = target - self.data.xpos[self.ee]
            if np.linalg.norm(err) < 1e-3:
                break
            jacp = np.zeros((3, self.model.nv))
            mujoco.mj_jacBody(self.model, self.data, jacp, None, self.ee)
            Ja = jacp[:, :N_ARM]
            dq = Ja.T @ np.linalg.solve(Ja @ Ja.T + 0.01 * np.eye(3), err)
            aq = aq + np.clip(dq, -0.1, 0.1)
        self.data.qpos[:] = qpos0
        self.data.qvel[:] = qvel0
        mujoco.mj_forward(self.model, self.data)
        self.arm_q = aq

    def apply(self, prim, writer):
        if prim == "grasp":
            self.hand_ctrl = self.hi[N_ARM:].copy()
        elif prim == "release":
            self.hand_ctrl = self.lo[N_ARM:].copy()
        elif prim in DELTAS:
            # servo relative to the CURRENT actual EE so the commanded step stays
            # achievable (accumulating an absolute target lets it run away)
            self.target = self.ee_pos() + DELTAS[prim]
            self._ik(self.target)
        for _ in range(SETTLE_FRAMES):
            self.data.ctrl[:N_ARM] = self.arm_q
            self.data.ctrl[N_ARM:] = self.hand_ctrl
            for _ in range(self.substeps):
                mujoco.mj_step(self.model, self.data)
            self.min_dist = min(self.min_dist, self.dist())
            writer.append_data(self.render())


def hardcoded_policy(env: Env):
    """Oracle: pick the primitive reducing the largest-axis EE->cube error."""
    err = env.cube_pos() - env.ee_pos()
    if np.linalg.norm(err) < SUCCESS_DIST:
        return "grasp"
    axis = int(np.argmax(np.abs(err)))
    if axis == 0:
        return "move_forward" if err[0] > 0 else "move_back"
    if axis == 1:
        return "move_left" if err[1] > 0 else "move_right"
    return "move_up" if err[2] > 0 else "move_down"


def run_episode(name, get_primitive, out_path):
    """get_primitive(env, frame) -> primitive string."""
    env = Env()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    writer = imageio.get_writer(out_path, fps=FPS, codec="libx264", quality=8)
    t0 = time.time()
    start_dist = env.dist()
    grasped = False
    steps = 0
    trace = []
    for steps in range(1, MAX_STEPS + 1):
        frame = env.render()
        prim = get_primitive(env, frame)
        trace.append(prim)
        print(f"[{name}] step {steps:2d}: {prim:<13} dist={env.dist():.3f}", flush=True)
        if prim == "grasp":
            grasped = True
        env.apply(prim, writer)
        if prim == "done" or (grasped and env.dist() < SUCCESS_DIST):
            break
    wall = time.time() - t0
    writer.close()
    result = {
        "policy": name,
        "steps": steps,
        "start_dist": round(start_dist, 3),
        "min_dist": round(env.min_dist, 3),
        "success": env.min_dist < SUCCESS_DIST,
        "wall_s": round(wall, 1),
        "video": out_path,
        "trace": trace,
    }
    return result


def run_grounding_episode(name, policy, out_path):
    """VLM grounds the target pixel -> raycast to 3D -> IK servo -> grasp.
    The 3D target comes from (VLM pixel) x (scene geometry); cube coords are
    never hardcoded."""
    env = Env()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    writer = imageio.get_writer(out_path, fps=FPS, codec="libx264", quality=8)
    t0 = time.time()
    start_dist = env.dist()

    frame = env.render()
    fxy = policy.locate_target(frame, "the small red cube on the floor")
    target3d = env.raycast_pixel(*fxy) if fxy else None
    print(f"[{name}] VLM grounded pixel={fxy} -> raycast 3D="
          f"{None if target3d is None else np.round(target3d, 3).tolist()} "
          f"(true cube={np.round(env.cube_pos(), 3).tolist()})", flush=True)

    steps = 0
    if target3d is not None:
        approach = np.array(target3d) + np.array([0.0, 0.0, 0.03])
        for steps in range(1, MAX_STEPS + 1):
            env.servo_to(approach, writer)
            print(f"[{name}] step {steps:2d}: servo dist={env.dist():.3f}", flush=True)
            if env.dist() < SUCCESS_DIST:
                break
        env.apply("grasp", writer)

    wall = time.time() - t0
    writer.close()
    return {
        "policy": name, "steps": steps,
        "start_dist": round(start_dist, 3), "min_dist": round(env.min_dist, 3),
        "success": env.min_dist < SUCCESS_DIST, "wall_s": round(wall, 1),
        "video": out_path, "trace": [f"ground={fxy}"],
    }


def print_table(rows):
    cols = ["policy", "success", "steps", "start_dist", "min_dist", "wall_s"]
    print("\n=== Hardcoded vs LLM comparison ===")
    print(" | ".join(f"{c:>13}" for c in cols))
    for r in rows:
        print(" | ".join(f"{str(r[c]):>13}" for c in cols))


OUT = OUTPUT_DIR


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    want_hard = mode in ("hardcoded", "both", "all")
    want_naive = mode in ("vlm", "vlm_naive", "both", "all")
    want_ground = mode in ("grounding", "all")
    rows = []
    if want_hard:
        rows.append(run_episode("hardcoded", lambda env, frame: hardcoded_policy(env),
                                 f"{OUT}/cmp_hardcoded.mp4"))
        print("[hardcoded] done")
    if want_naive or want_ground:
        from robot_llm.vlm import VLMPolicy
        policy = VLMPolicy()
        if want_naive:
            rows.append(run_episode(
                "vlm_naive",
                lambda env, frame: policy.predict_action(frame, INSTRUCTION)["primitive"],
                f"{OUT}/cmp_vlm.mp4"))
            print("[vlm_naive] done")
        if want_ground:
            rows.append(run_grounding_episode("vlm_grounding", policy, f"{OUT}/cmp_grounding.mp4"))
            print("[vlm_grounding] done")
    print_table(rows)
    print("COMPARE_OK")


if __name__ == "__main__":
    main()
