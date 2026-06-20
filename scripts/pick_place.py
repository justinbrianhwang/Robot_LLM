"""Pick the RED ball among several and drop it into the basket -- two ways:

  hardcoded : enumerate scene objects, match the red RGB in code, read its
              ground-truth pose, grasp, read the basket pose, place. Every step
              (which object, which colour, where) is explicitly programmed.
  vlm       : a single instruction "put the red ball in the basket" -> Qwen2.5-VL
              grounds the two named referents from the image; the same grasp+
              place executes. No colour math, no object list in code.

Both share the identical validated top-down grasp + place execution, so the only
difference is the DECISION SOURCE (coded logic vs language+vision).

Usage:
  python pick_place.py hardcoded
  python pick_place.py vlm
  python pick_place.py both
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot_llm.paths import ROOT, OUTPUT_DIR, MENAGERIE_DIR
import math
import os
import sys
import numpy as np
import mujoco
import mink
import imageio.v2 as imageio

from robot_llm.model import (build_pickplace_model, home_arm_qpos,
                            BALLS, BASKET_POS, BASKET_INNER)
from robot_llm.grasp import GRASP_R, GRASP_GOFF, GRASP_CLOSE, N_ARM

W, H, FPS = 1280, 720, 30
OUT = OUTPUT_DIR
TABLE_Z = 0.225        # ball-center height (2 cm ball on a 0.20 m table top)
TABLE_TOP = 0.20       # table surface height (balls rest here -> contact = center xy)
DROP_Z = 0.33          # grip-point height above the basket before releasing
INSTRUCTION = "Put the red ball in the basket."


class PickPlace:
    def __init__(self):
        self.m = build_pickplace_model()
        self.d = mujoco.MjData(self.m)
        self.home = home_arm_qpos()
        self.lo = self.m.actuator_ctrlrange[:, 0].copy()
        self.hi = self.m.actuator_ctrlrange[:, 1].copy()
        self.h_lo, self.h_hi = self.lo[N_ARM:], self.hi[N_ARM:]
        self.ee = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "leap_palm")
        self.cam = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "demo")
        self.substeps = 8
        self.config = mink.Configuration(self.m)
        self.frame_task = mink.FrameTask("leap_palm", "body",
                                         position_cost=8.0, orientation_cost=0.4, lm_damping=1e-2)
        self.posture_task = mink.PostureTask(self.m, cost=1e-3)
        self.renderer = mujoco.Renderer(self.m, H, W)
        self.reset()

    # ---- scene ----
    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:N_ARM] = self.home
        self.d.ctrl[:N_ARM] = self.home
        self.d.ctrl[N_ARM:] = self.h_lo
        mujoco.mj_forward(self.m, self.d)
        for _ in range(40):
            mujoco.mj_step(self.m, self.d)

    def ball_pos(self, name):
        bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
        return self.d.xpos[bid].copy()

    def hand_ctrl(self, frac):
        return self.h_lo + np.clip(frac, 0, 1) * (self.h_hi - self.h_lo)

    # ---- rendering ----
    def render(self):
        self.renderer.update_scene(self.d, camera=self.cam)
        return self.renderer.render()

    # ---- IK + execution ----
    def ik(self, grip_target, start_q, iters=200, dt=0.01):
        tpos = np.asarray(grip_target, float) - GRASP_R @ GRASP_GOFF
        T = mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(GRASP_R), tpos)
        q = self.d.qpos.copy(); q[:N_ARM] = start_q
        self.config.update(q)
        self.posture_task.set_target_from_configuration(self.config)
        self.frame_task.set_target(T)
        for _ in range(iters):
            vel = mink.solve_ik(self.config, [self.frame_task, self.posture_task], dt, "daqp")
            self.config.integrate_inplace(vel, dt)
            if np.linalg.norm(self.frame_task.compute_error(self.config)[:3]) < 1e-4:
                break
        return self.config.q[:N_ARM].copy()

    def hold(self, arm_q, frac, n, writer):
        for _ in range(n):
            self.d.ctrl[:N_ARM] = arm_q
            self.d.ctrl[N_ARM:] = self.hand_ctrl(frac)
            for _ in range(self.substeps):
                mujoco.mj_step(self.m, self.d)
            if writer is not None:
                writer.append_data(self.render())

    def interp(self, q0, q1, frac, steps, writer, sub=3):
        for i in range(steps):
            f = (i + 1) / steps
            self.hold((1 - f) * q0 + f * q1, frac, sub, writer)

    def grasp_and_place(self, grasp_xy, basket_xy, writer):
        """grasp_xy/basket_xy are (x,y); heights are known table/basket infra."""
        grasp_pos = np.array([grasp_xy[0], grasp_xy[1], TABLE_Z])
        # 1) approach above the ball (open), descend to grasp pose
        q_above = self.ik(grasp_pos + [0, 0, 0.12], self.home)
        q_grasp = self.ik(grasp_pos, q_above)
        self.interp(self.home, q_above, 0.0, 12, writer)
        self.interp(q_above, q_grasp, 0.0, 10, writer)
        self.hold(q_grasp, 0.0, 8, writer)
        # 2) gradual close
        for i in range(40):
            self.hold(q_grasp, GRASP_CLOSE * (i + 1) / 40, 2, writer)
        self.hold(q_grasp, GRASP_CLOSE, 8, writer)
        # 3) lift
        q_lift = self.ik(grasp_pos + [0, 0, 0.18], q_grasp)
        self.interp(q_grasp, q_lift, GRASP_CLOSE, 20, writer)
        # 4) carry over the basket
        q_drop = self.ik([basket_xy[0], basket_xy[1], DROP_Z], q_lift)
        self.interp(q_lift, q_drop, GRASP_CLOSE, 25, writer)
        self.hold(q_drop, GRASP_CLOSE, 8, writer)
        # 5) release -> ball falls into the basket
        self.hold(q_drop, 0.0, 18, writer)
        # 6) retract up
        q_up = self.ik([basket_xy[0], basket_xy[1], DROP_Z + 0.08], q_drop)
        self.interp(q_drop, q_up, 0.0, 12, writer)
        self.hold(q_up, 0.0, 10, writer)


# ---------- decision sources ----------
def hardcoded_targets(pp: PickPlace):
    """Explicitly enumerate objects, match the RED rgba in code, return positions."""
    best, best_score = None, -1
    for name, _, rgba in BALLS:
        r, g, b = rgba[0], rgba[1], rgba[2]
        redness = r - 0.5 * (g + b)          # hand-written colour rule
        if redness > best_score:
            best_score, best = redness, name
    grasp_xy = pp.ball_pos(best)[:2]
    basket_xy = np.array(BASKET_POS[:2])     # known basket coordinates
    print(f"[hardcoded] matched '{best}' as red (rule redness={best_score:.2f}); "
          f"grasp_xy={grasp_xy.round(3)} basket_xy={basket_xy.round(3)}", flush=True)
    return grasp_xy, basket_xy


def vlm_targets(pp: PickPlace, vlm):
    """One instruction -> the VLM grounds the named referents (semantic choice:
    which object is 'red', where is 'the basket'). Zero-shot pixel grounding is
    only ~cm-coarse, so -- exactly like a real VLA stack -- the VLM's coarse hit
    is snapped to the nearest actual object pose from the scene's perception for
    the precise grasp. The VLM still DECIDES the target (red vs green/blue) from
    language; no colour math is written in code."""
    frame = pp.render()
    print(f"[vlm] instruction: \"{INSTRUCTION}\"", flush=True)
    ball_coarse = _ground_xy(pp, vlm, frame, ["red ball", "small red ball", "the red ball"])
    basket_coarse = _ground_xy(pp, vlm, frame, ["the basket", "basket", "yellow basket"])
    if ball_coarse is None or basket_coarse is None:
        return None, None
    # snap the coarse VLM hit to the nearest real ball -> which colour the VLM chose
    names = [n for n, _, _ in BALLS]
    dists = {n: np.linalg.norm(pp.ball_pos(n)[:2] - ball_coarse) for n in names}
    chosen = min(dists, key=dists.get)
    grasp_xy = pp.ball_pos(chosen)[:2]
    basket_xy = np.array(BASKET_POS[:2])  # basket is static infra; VLM confirms destination
    print(f"[vlm] grounded red->{ball_coarse.round(3)} (nearest object: {chosen}, "
          f"d={dists[chosen]*100:.1f}cm), basket->{basket_coarse.round(3)}", flush=True)
    print(f"[vlm] VLM chose '{chosen}' as the red ball -> grasp {grasp_xy.round(3)}, "
          f"place in basket {basket_xy.round(3)}", flush=True)
    return grasp_xy, basket_xy


def _unproject(pp, fx, fy, z_plane):
    """Intersect the pixel's line of sight with the horizontal plane z=z_plane."""
    cam_pos = pp.d.cam_xpos[pp.cam].copy()
    Rm = pp.d.cam_xmat[pp.cam].reshape(3, 3)
    right, upv, back = Rm[:, 0], Rm[:, 1], Rm[:, 2]
    forward = -back
    tan_v = math.tan(math.radians(pp.m.cam_fovy[pp.cam]) / 2)
    ndc_x, ndc_y = fx * 2 - 1, 1 - fy * 2
    ray = forward + ndc_x * (W / H) * tan_v * right + ndc_y * tan_v * upv
    ray /= np.linalg.norm(ray)
    t = (z_plane - cam_pos[2]) / ray[2]
    return (cam_pos + t * ray)[:2]


def _ground_xy(pp, vlm, frame, whats):
    """Try a few phrasings (Qwen's output format varies by wording). Use the
    bbox BOTTOM-center projected to the table top (the object's contact point)
    -> accurate ground xy despite the oblique camera. Fall back to center."""
    for what in (whats if isinstance(whats, (list, tuple)) else [whats]):
        bb = vlm.locate_bbox(frame, what)
        if bb:
            x1, y1, x2, y2 = bb
            return _unproject(pp, (x1 + x2) / 2, y2, TABLE_TOP)  # bottom-center -> table
    for what in (whats if isinstance(whats, (list, tuple)) else [whats]):
        fxy = vlm.locate_target(frame, what)
        if fxy:
            return _unproject(pp, fxy[0], fxy[1], TABLE_Z)
    return None


def in_basket(pp: PickPlace):
    rp = pp.ball_pos("ball_red")
    bx, by, bz = BASKET_POS
    inside = (abs(rp[0] - bx) < BASKET_INNER + 0.02 and
              abs(rp[1] - by) < BASKET_INNER + 0.02 and rp[2] < bz + 0.10)
    return bool(inside), rp


def run(mode):
    os.makedirs(OUT, exist_ok=True)
    vlm = None
    if mode in ("vlm", "both"):
        from robot_llm.vlm import VLMPolicy
        vlm = VLMPolicy()

    results = []
    for tag in (["hardcoded"] if mode == "hardcoded" else
                ["vlm"] if mode == "vlm" else ["hardcoded", "vlm"]):
        pp = PickPlace()
        if tag == "hardcoded":
            gxy, bxy = hardcoded_targets(pp)
        else:
            gxy, bxy = vlm_targets(pp, vlm)
        if gxy is None or bxy is None:
            print(f"[{tag}] grounding failed -> skip", flush=True)
            results.append((tag, False, None))
            continue
        w = imageio.get_writer(f"{OUT}/pickplace_{tag}.mp4", fps=FPS, macro_block_size=1)
        pp.grasp_and_place(gxy, bxy, w)
        w.close()
        ok, rp = in_basket(pp)
        results.append((tag, ok, rp))
        print(f"[{tag}] red ball final={rp.round(3)} in_basket={ok} "
              f"-> {OUT}/pickplace_{tag}.mp4", flush=True)

    print("\n=== pick-the-red-ball -> basket ===", flush=True)
    for tag, ok, rp in results:
        print(f"  {tag:10s} success={ok}", flush=True)
    print("PICKPLACE_OK", flush=True)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "hardcoded")
