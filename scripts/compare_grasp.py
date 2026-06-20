"""HARDCODED vs VLM, but for REAL GRASPING (lift), not just reaching.

Both use the identical validated top-down grasp (grasp_lib.auto_grasp geometry).
The ONLY difference is where the hand is AIMED:
  - hardcoded: the ground-truth object position.
  - vlm:       Qwen2.5-VL grounds the object pixel -> raycast to 3D -> aim there.

The object always stays at its TRUE position; only the aim differs, so the metric
(did the object get lifted) isolates how perception error propagates to grasping.
Grasping needs ~cm aim accuracy, far tighter than reaching (~10cm), so this probes
whether zero-shot VLM localization is precise enough to actually grasp.

Usage:
  python compare_grasp.py hardcoded   # no weights needed
  python compare_grasp.py both        # hardcoded + vlm (needs Qwen weights)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot_llm.paths import ROOT, OUTPUT_DIR, MENAGERIE_DIR
import math
import os
import sys
import numpy as np
import mujoco
import imageio.v2 as imageio

from robot_llm.grasp import GraspSystem, GRASP_R, GRASP_GOFF, GRASP_CLOSE, N_ARM

W, H, FPS = 1280, 720, 30
OUT = OUTPUT_DIR
TABLE_Z = 0.225  # object-center height on the table (known infra, not perceived)
GRIP_TOL = 0.035  # aim error (m) beyond which the cage misses the object

TEST_POSITIONS = [
    np.array([0.45, 0.00, TABLE_Z]),
    np.array([0.43, 0.05, TABLE_Z]),
    np.array([0.47, -0.05, TABLE_Z]),
]


def pixel_ray(g, cam_id, fx, fy):
    """Return (cam_pos, ray_dir) for a normalized [0,1] pixel through the demo cam."""
    cam_pos = g.d.cam_xpos[cam_id].copy()
    Rm = g.d.cam_xmat[cam_id].reshape(3, 3)
    right, upv, back = Rm[:, 0], Rm[:, 1], Rm[:, 2]
    forward = -back
    tan_v = math.tan(math.radians(g.m.cam_fovy[cam_id]) / 2)
    ndc_x, ndc_y = fx * 2 - 1, 1 - fy * 2
    ray = forward + ndc_x * (W / H) * tan_v * right + ndc_y * tan_v * upv
    return cam_pos, ray / np.linalg.norm(ray)


def raycast_pixel(g, cam_id, fx, fy, z_plane=None):
    """Unproject a pixel. If z_plane is given, intersect the ray with the
    horizontal plane z=z_plane (object-center height) -> removes the systematic
    'ray hits the near surface' bias that pulls the hit toward the camera.
    Otherwise fall back to the first geom the ray strikes."""
    cam_pos, ray = pixel_ray(g, cam_id, fx, fy)
    if z_plane is not None:
        if abs(ray[2]) < 1e-6:
            return None
        t = (z_plane - cam_pos[2]) / ray[2]
        if t <= 0:
            return None
        return cam_pos + t * ray
    geomid = np.zeros(1, dtype=np.int32)
    dist = mujoco.mj_ray(g.m, g.d, cam_pos, ray, None, 1, -1, geomid)
    if dist < 0:
        return None
    return cam_pos + dist * ray


def grasp_execute(g, true_pos, aim_pos, writer=None, render=None):
    """Object sits at true_pos; the hand is AIMED at aim_pos (validated top-down
    grasp). Gradual close + lift. Returns (lift, held, final_z)."""
    arm_grasp = g.ik(aim_pos, GRASP_R, GRASP_GOFF, g.home)
    arm_lift = g.ik(aim_pos + np.array([0, 0, 0.18]), GRASP_R, GRASP_GOFF, arm_grasp)
    # set arm at grasp pose, hand open, object at its TRUE position
    g.d.qpos[:] = 0
    g.d.qpos[:N_ARM] = arm_grasp
    g.d.qpos[N_ARM:N_ARM + 16] = g.hand_ctrl(0.0)
    g.d.qpos[g.cube_qadr:g.cube_qadr + 3] = true_pos
    g.d.qpos[g.cube_qadr + 3:g.cube_qadr + 7] = [1, 0, 0, 0]
    g.d.qvel[:] = 0
    g.d.ctrl[:N_ARM] = arm_grasp
    g.d.ctrl[N_ARM:] = g.hand_ctrl(0.0)
    mujoco.mj_forward(g.m, g.d)
    rec = lambda: writer.append_data(render()) if writer else None
    g.step(arm_grasp, 0.0, 12); rec()
    cz0 = float(g.d.xpos[g.cube][2])
    for i in range(40):
        g.step(arm_grasp, GRASP_CLOSE * (i + 1) / 40, 2)
        if i % 8 == 0:
            rec()
    g.step(arm_grasp, GRASP_CLOSE, 10); rec()
    for i in range(25):
        f = (i + 1) / 25
        g.step((1 - f) * arm_grasp + f * arm_lift, GRASP_CLOSE, 3)
        rec()
    g.step(arm_lift, GRASP_CLOSE, 20); rec()
    cz1 = float(g.d.xpos[g.cube][2])
    held = (cz1 > 0.33) and (g.cube_speed() < 0.5)
    return cz1 - cz0, held, cz1


def render_scene(g, r, cam_id):
    r.update_scene(g.d, camera=cam_id)
    return r.render()


def run(mode):
    g = GraspSystem(obj_shape="sphere")
    r = mujoco.Renderer(g.m, H, W)
    cam_id = mujoco.mj_name2id(g.m, mujoco.mjtObj.mjOBJ_CAMERA, "demo")

    vlm = None
    if mode in ("vlm", "both"):
        from robot_llm.vlm import VLMPolicy
        vlm = VLMPolicy()

    rows = []
    for i, true_pos in enumerate(TEST_POSITIONS):
        # render the pre-grasp scene (hand at home so the object is visible)
        g.set_state(g.home, 0.0, true_pos)
        g.step(g.home, 0.0, 8)
        frame = render_scene(g, r, cam_id)

        if mode in ("hardcoded", "both"):
            w = imageio.get_writer(f"{OUT}/grasp_hard_{i}.mp4", fps=FPS, macro_block_size=1)
            lift, held, cz = grasp_execute(g, true_pos, true_pos.copy(), w,
                                           lambda: render_scene(g, r, cam_id))
            w.close()
            rows.append(("hardcoded", i, 0.0, lift, held, cz))
            print(f"[hardcoded] pos{i} aim_err=0.000 lift={lift:+.3f} held={held}", flush=True)

        if mode in ("vlm", "both"):
            fxy = vlm.locate_target(frame, "the small red ball on the table")
            # intersect the line of sight with the object-center height plane
            # (table height is known infra) -> unbiased ground localization.
            hit = raycast_pixel(g, cam_id, *fxy, z_plane=TABLE_Z) if fxy else None
            if hit is None:
                rows.append(("vlm", i, None, 0.0, False, 0.0))
                print(f"[vlm] pos{i} grounding FAILED", flush=True)
                continue
            aim = np.array([hit[0], hit[1], TABLE_Z])  # VLM xy, known table height
            aim_err = float(np.linalg.norm(aim[:2] - true_pos[:2]))
            w = imageio.get_writer(f"{OUT}/grasp_vlm_{i}.mp4", fps=FPS, macro_block_size=1)
            lift, held, cz = grasp_execute(g, true_pos, aim, w,
                                           lambda: render_scene(g, r, cam_id))
            w.close()
            rows.append(("vlm", i, aim_err, lift, held, cz))
            print(f"[vlm] pos{i} pixel={tuple(round(v,3) for v in fxy)} "
                  f"aim_err={aim_err:.3f}m lift={lift:+.3f} held={held}", flush=True)

    print("\n=== HARDCODED vs VLM grasping ===", flush=True)
    print(f"{'policy':>10} {'pos':>3} {'aim_err':>8} {'lift':>7} {'held':>5} {'final_z':>8}", flush=True)
    for p, i, ae, lf, hd, cz in rows:
        aes = "  n/a " if ae is None else f"{ae:.3f}m"
        print(f"{p:>10} {i:>3} {aes:>8} {lf:>+7.3f} {str(hd):>5} {cz:>8.3f}", flush=True)
    for pol in ("hardcoded", "vlm"):
        sub = [r for r in rows if r[0] == pol]
        if sub:
            sr = np.mean([r[4] for r in sub])
            print(f"  {pol} success_rate={sr:.2f} ({sum(r[4] for r in sub)}/{len(sub)})", flush=True)
    print("COMPARE_GRASP_OK", flush=True)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "hardcoded")
