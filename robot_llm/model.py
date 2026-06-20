"""Combine Franka Panda arm + LEAP Hand via MjSpec, render a demo video.

Attaches the LEAP right hand to the Panda flange (attachment_site),
sets the arm to its home pose, animates the fingers, renders mp4.
Output: output/franka_leap_demo.mp4 (+ a verification PNG).
"""
import os
from robot_llm.paths import ROOT, OUTPUT_DIR, MENAGERIE_DIR

import numpy as np
import mujoco
import imageio.v2 as imageio

MEN = MENAGERIE_DIR
ARM = f"{MEN}/franka_emika_panda/panda_nohand.xml"
HAND = f"{MEN}/leap_hand/right_hand.xml"
OUT = os.path.join(OUTPUT_DIR, "franka_leap_demo.mp4")
PNG = os.path.join(OUTPUT_DIR, "franka_leap_frame.png")
W, H, FPS, SECONDS = 1280, 720, 30, 8


def home_arm_qpos():
    """Get the Panda 'home' keyframe qpos (7 arm joints)."""
    m = mujoco.MjSpec.from_file(ARM).compile()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    return d.qpos[:7].copy()


def build_model(tabletop=False, obj_shape="box"):
    arm = mujoco.MjSpec.from_file(ARM)
    hand = mujoco.MjSpec.from_file(HAND)

    # drop arm keyframes (would mismatch combined nq after adding hand joints)
    while arm.keys:
        arm.delete(arm.keys[0])

    # attach hand palm to the arm flange site
    site = arm.site("attachment_site")
    site.attach_body(hand.body("palm"), "leap_", "")
    # LEAP palm carries a built-in pos="0 0 0.1" offset -> zero it so the hand
    # seats flush on the flange instead of floating 10cm away
    palm = arm.body("leap_palm")
    palm.pos = [0, 0, 0]

    # scene: ground + a small object (set attributes post-creation for API safety;
    # lighting uses the renderer default headlight, camera is a free MjvCamera)
    wb = arm.worldbody
    floor = wb.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [2, 2, 0.1]
    floor.pos = [0, 0, 0]
    floor.rgba = [0.5, 0.6, 0.7, 1]

    if tabletop:
        # static table so the object sits at a graspable height (~0.22 m)
        table = wb.add_geom()
        table.name = "table"
        table.type = mujoco.mjtGeom.mjGEOM_BOX
        table.size = [0.18, 0.18, 0.10]
        table.pos = [0.45, 0.0, 0.10]
        table.rgba = [0.55, 0.45, 0.35, 1]
        cube_pos = [0.45, 0.0, 0.225]
        cube_half = [0.02, 0.02, 0.025]  # 4x4x5 cm, easy to grasp
    else:
        cube_pos = [0.45, 0.0, 0.05]
        cube_half = [0.025, 0.025, 0.05]

    obj = wb.add_body()
    obj.name = "object"
    obj.pos = cube_pos
    obj.add_freejoint()
    g = obj.add_geom()
    if obj_shape == "sphere":
        g.type = mujoco.mjtGeom.mjGEOM_SPHERE
        g.size = [min(cube_half), 0, 0]
    else:
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = cube_half
    g.rgba = [0.85, 0.3, 0.3, 1]
    if tabletop:
        g.friction = [2.0, 0.05, 0.01]  # high friction so fingers can grip
        g.condim = 6
        g.priority = 1

    # fixed camera framing the arm + cube (used for rendering AND pixel raycasting)
    cam_pos = np.array([1.15, 0.95, 0.85])
    target = np.array([0.30, 0.0, 0.22])
    fwd = target - cam_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    # camera frame: x=right, y=up, z=-forward (MuJoCo cameras look down -z)
    R = np.column_stack([right, up, -fwd])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.flatten())
    cam = wb.add_camera()
    cam.name = "demo"
    cam.pos = cam_pos.tolist()
    cam.quat = quat.tolist()

    # restore LEAP's contact-stability options (lost when Franka is the parent spec):
    # elliptic friction cone + high impratio + implicit integrator -> stable grasps
    arm.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    arm.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    arm.option.impratio = 100.0
    arm.option.timestep = 0.002

    m = arm.compile()
    m.vis.global_.offwidth = W
    m.vis.global_.offheight = H
    return m


# pick-and-place scene: several coloured balls + a basket. Used by pick_place.py
# to contrast a hardcoded color-matching pipeline against a single VLM prompt.
# well-separated balls so picking the RED one is an unambiguous semantic choice.
BALL_R = 0.020
BALLS = [
    ("ball_red",   [0.46, -0.06, 0.225], [0.85, 0.30, 0.30, 1]),
    ("ball_green", [0.40,  0.05, 0.225], [0.30, 0.72, 0.36, 1]),
    ("ball_blue",  [0.52,  0.03, 0.225], [0.30, 0.45, 0.85, 1]),
]
BASKET_POS = [0.40, 0.16, 0.20]   # center on the table surface
BASKET_INNER = 0.05               # half-width of the opening
BASKET_WALL_H = 0.045


def _add_ball(wb, name, pos, rgba):
    b = wb.add_body()
    b.name = name
    b.pos = pos
    b.add_freejoint()
    g = b.add_geom()
    g.type = mujoco.mjtGeom.mjGEOM_SPHERE
    g.size = [BALL_R, 0, 0]
    g.rgba = rgba
    g.friction = [2.0, 0.05, 0.01]
    g.condim = 6
    g.priority = 1
    return b


def _add_basket(wb, center):
    """Static open-top box (base + 4 thin walls) the arm can drop a ball into."""
    cx, cy, cz = center
    iw, h, t = BASKET_INNER, BASKET_WALL_H, 0.006
    rgba = [0.80, 0.68, 0.25, 1]   # tan/yellow, distinct from the brown table
    parts = [
        ("basket_base", [cx, cy, cz + t], [iw + t, iw + t, t]),
        ("basket_wy+",  [cx, cy + iw + t, cz + h], [iw + t, t, h]),
        ("basket_wy-",  [cx, cy - iw - t, cz + h], [iw + t, t, h]),
        ("basket_wx+",  [cx + iw + t, cy, cz + h], [t, iw + t, h]),
        ("basket_wx-",  [cx - iw - t, cy, cz + h], [t, iw + t, h]),
    ]
    for name, p, s in parts:
        g = wb.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = p
        g.size = s
        g.rgba = rgba


def build_pickplace_model():
    """Franka+LEAP over a table with red/green/blue balls and a basket."""
    arm = mujoco.MjSpec.from_file(ARM)
    hand = mujoco.MjSpec.from_file(HAND)
    while arm.keys:
        arm.delete(arm.keys[0])
    site = arm.site("attachment_site")
    site.attach_body(hand.body("palm"), "leap_", "")
    arm.body("leap_palm").pos = [0, 0, 0]

    wb = arm.worldbody
    floor = wb.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [2, 2, 0.1]
    floor.pos = [0, 0, 0]
    floor.rgba = [0.5, 0.6, 0.7, 1]

    table = wb.add_geom()
    table.name = "table"
    table.type = mujoco.mjtGeom.mjGEOM_BOX
    table.size = [0.18, 0.20, 0.10]
    table.pos = [0.45, 0.04, 0.10]
    table.rgba = [0.55, 0.45, 0.35, 1]

    for name, pos, rgba in BALLS:
        _add_ball(wb, name, pos, rgba)
    _add_basket(wb, BASKET_POS)

    cam_pos = np.array([1.15, 0.95, 0.85])
    target = np.array([0.32, 0.05, 0.20])
    fwd = target - cam_pos; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    R = np.column_stack([right, up, -fwd])
    quat = np.zeros(4); mujoco.mju_mat2Quat(quat, R.flatten())
    cam = wb.add_camera()
    cam.name = "demo"
    cam.pos = cam_pos.tolist()
    cam.quat = quat.tolist()

    arm.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    arm.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    arm.option.impratio = 100.0
    arm.option.timestep = 0.002
    m = arm.compile()
    m.vis.global_.offwidth = W
    m.vis.global_.offheight = H
    return m


def main():
    home = home_arm_qpos()
    model = build_model()
    data = mujoco.MjData(model)
    print(f"[ARM+HAND] nq={model.nq} nu={model.nu} nbody={model.nbody}", flush=True)

    # hand actuator ctrl range (last 16 actuators are the hand)
    n_arm = 7
    lo = model.actuator_ctrlrange[:, 0].copy()
    hi = model.actuator_ctrlrange[:, 1].copy()

    # set arm to home pose and hold it
    data.qpos[:n_arm] = home
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=H, width=W)
    cam = mujoco.MjvCamera()
    cam.azimuth = 140.0
    cam.elevation = -20.0
    cam.distance = 1.6
    cam.lookat[:] = [0.25, 0.0, 0.4]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    writer = imageio.get_writer(OUT, fps=FPS, codec="libx264", quality=8)

    timestep = model.opt.timestep
    substeps = max(1, round((1.0 / FPS) / timestep))
    n_frames = FPS * SECONDS

    for f in range(n_frames):
        # hold arm at home (position actuators), animate fingers open<->close
        data.ctrl[:n_arm] = home
        phase = 0.5 - 0.5 * np.cos(2 * np.pi * f / (FPS * 2.0))
        data.ctrl[n_arm:] = lo[n_arm:] + phase * (hi[n_arm:] - lo[n_arm:])
        for _ in range(substeps):
            mujoco.mj_step(model, data)

        renderer.update_scene(data, camera=cam)
        frame = renderer.render()
        writer.append_data(frame)
        if f == n_frames // 2:
            imageio.imwrite(PNG, frame)
        if f % 30 == 0:
            print(f"[ARM+HAND] frame {f}/{n_frames} grasp={phase:.2f}", flush=True)

    writer.close()
    print(f"[ARM+HAND] wrote {n_frames} frames -> {OUT}", flush=True)
    print("ARM_HAND_OK", flush=True)


if __name__ == "__main__":
    main()
