"""Reusable grasp infrastructure for the Franka+LEAP system.

Key idea: the GRIP POINT (where fingertips converge when the hand is partially
closed) is computed and aligned to the object via mink IK, then the hand
approaches OPEN and closes -> fingertips converge onto the object.

This module is deterministic (no learning) and is meant as the verified base
that an RL / VLM policy can later generalize.
"""
import numpy as np
import mujoco
import mink

from robot_llm.model import build_model, home_arm_qpos

N_ARM = 7
TIPS = ["leap_if_ds", "leap_mf_ds", "leap_rf_ds", "leap_th_ds"]

# candidate end-effector orientations (columns = palm x,y,z axes in world)
ORIENTATIONS = {
    # VALIDATED top-down grasp (calib_search.py): palm +z up, fingers curl down,
    # thumb opposes -> a real cage. Holds across all close fracs (3/3 lifts).
    "topdown": np.column_stack([[1, 0, 0], [0, 1, 0], [0, 0, 1]]).astype(float),
    "side_y": np.column_stack([[0, 1, 0], [0, 0, 1], [-1, 0, 0]]).astype(float),
    "side_x": np.column_stack([[1, 0, 0], [0, 0, 1], [0, -1, 0]]).astype(float),
    "down": np.column_stack([[1, 0, 0], [0, -1, 0], [0, 0, -1]]).astype(float),
}

# The validated grasp: top-down orientation + cage-center grip offset (palm frame).
# Use GraspSystem.auto_grasp() to apply it without re-deriving the magic numbers.
GRASP_R = ORIENTATIONS["topdown"]
GRASP_GOFF = np.array([-0.03, -0.02, -0.10])
GRASP_CLOSE = 0.9


class GraspSystem:
    def __init__(self, obj_shape="box"):
        self.m = build_model(tabletop=True, obj_shape=obj_shape)
        self.d = mujoco.MjData(self.m)
        self.home = home_arm_qpos()
        self.lo = self.m.actuator_ctrlrange[:, 0].copy()
        self.hi = self.m.actuator_ctrlrange[:, 1].copy()
        self.h_lo, self.h_hi = self.lo[N_ARM:], self.hi[N_ARM:]
        self.ee = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "leap_palm")
        self.cube = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "object")
        self.tips = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, t) for t in TIPS]
        self.cube_qadr = self.m.jnt_qposadr[self.m.body_jntadr[self.cube]]
        self.substeps = 8
        self.config = mink.Configuration(self.m)
        self.frame_task = mink.FrameTask("leap_palm", "body",
                                         position_cost=8.0, orientation_cost=0.4, lm_damping=1e-2)
        self.posture_task = mink.PostureTask(self.m, cost=1e-3)

    def hand_ctrl(self, frac):
        return self.h_lo + np.clip(frac, 0, 1) * (self.h_hi - self.h_lo)

    def grip_offset(self, grip_frac):
        """Palm-frame offset of the fingertip centroid at partial close."""
        self.d.qpos[:N_ARM] = self.home
        self.d.ctrl[N_ARM:] = self.hand_ctrl(grip_frac)
        self.d.qpos[N_ARM:N_ARM + 16] = self.hand_ctrl(grip_frac)
        mujoco.mj_forward(self.m, self.d)
        grip = np.mean([self.d.xpos[t] for t in self.tips], axis=0)
        Rp = self.d.xmat[self.ee].reshape(3, 3)
        return Rp.T @ (grip - self.d.xpos[self.ee])

    def set_state(self, arm_q, hand_frac, cube_pos):
        self.d.qpos[:] = 0
        self.d.qpos[:N_ARM] = arm_q
        self.d.qpos[N_ARM:N_ARM + 16] = self.hand_ctrl(hand_frac)
        self.d.qpos[self.cube_qadr:self.cube_qadr + 3] = cube_pos
        self.d.qpos[self.cube_qadr + 3:self.cube_qadr + 7] = [1, 0, 0, 0]
        self.d.qvel[:] = 0
        self.d.ctrl[:N_ARM] = arm_q
        self.d.ctrl[N_ARM:] = self.hand_ctrl(hand_frac)
        mujoco.mj_forward(self.m, self.d)

    def ik(self, grip_target, R_des, goff, start_q, iters=200, dt=0.01):
        tpos = np.asarray(grip_target, float) - R_des @ goff
        T = mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R_des), tpos)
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

    def step(self, arm_ctrl, hand_frac, n):
        for _ in range(n):
            self.d.ctrl[:N_ARM] = arm_ctrl
            self.d.ctrl[N_ARM:] = self.hand_ctrl(hand_frac)
            for _ in range(self.substeps):
                mujoco.mj_step(self.m, self.d)

    def cube_speed(self):
        return float(np.linalg.norm(self.d.qvel[self.cube_qadr:self.cube_qadr + 3]))

    def grasp_and_lift(self, cube_pos, R_des, goff, close_frac, writer=None, render=None):
        """Teleport open hand with grip point at cube -> settle -> GRADUAL close -> lift."""
        arm_grasp = self.ik(cube_pos, R_des, goff, self.home)
        arm_lift = self.ik(cube_pos + np.array([0, 0, 0.18]), R_des, goff, arm_grasp)
        self.set_state(arm_grasp, 0.0, cube_pos)  # open hand at grip pose
        rec = lambda: writer.append_data(render()) if writer else None
        self.step(arm_grasp, 0.0, 12); rec()       # settle open
        cz0 = float(self.d.xpos[self.cube][2])
        # gradual close to avoid penetration->launch
        for i in range(40):
            f = close_frac * (i + 1) / 40
            self.step(arm_grasp, f, 2)
            if i % 8 == 0:
                rec()
        self.step(arm_grasp, close_frac, 10); rec()
        # lift: interpolate arm up
        for i in range(25):
            f = (i + 1) / 25
            self.step((1 - f) * arm_grasp + f * arm_lift, close_frac, 3)
            rec()
        self.step(arm_lift, close_frac, 20); rec()
        cz1 = float(self.d.xpos[self.cube][2])
        held = (0.33 < cz1 < 0.50) and (self.cube_speed() < 0.5)  # real grasp, not a launch
        return cz1 - cz0, held

    def auto_grasp(self, cube_pos, writer=None, render=None):
        """Apply the VALIDATED top-down grasp at cube_pos. Returns (lift, held)."""
        return self.grasp_and_lift(np.asarray(cube_pos, float), GRASP_R, GRASP_GOFF,
                                   GRASP_CLOSE, writer=writer, render=render)
