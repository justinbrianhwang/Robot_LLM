"""Gymnasium env: learn LEAP finger control to grasp & lift a cube.

The arm is positioned by mink IK (not learned): reset teleports the hand to a
pre-grasp pose with the cube in the open finger/thumb gap (avoids descent-knock).
The POLICY controls the 16 finger joints. A scripted lift phase raises the arm;
reward rewards holding the cube up. 16-D continuous action, dense reward.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mink

from robot_llm.model import build_model, home_arm_qpos

N_ARM = 7
TIPS = ["leap_if_ds", "leap_mf_ds", "leap_rf_ds", "leap_th_ds"]
# CALIBRATED top-down grasp (calib_search.py): palm hovers above the object,
# fingers curl down + thumb opposes -> a real cage. side_y had no opposition.
R_DES = np.column_stack([[1, 0, 0], [0, 1, 0], [0, 0, 1]]).astype(float)
GOFF = np.array([-0.03, -0.02, -0.10])  # cage center in palm frame (object sits here)
GRASP_STEPS = 40
LIFT_STEPS = 40
LIFT_HEIGHT = 0.18


class LeapGraspEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, render_mode=None, seed=0, obj_shape="sphere"):
        super().__init__()
        self.m = build_model(tabletop=True, obj_shape=obj_shape)
        self.d = mujoco.MjData(self.m)
        self.home = home_arm_qpos()
        self.lo = self.m.actuator_ctrlrange[:, 0].copy()
        self.hi = self.m.actuator_ctrlrange[:, 1].copy()
        self.h_lo, self.h_hi = self.lo[N_ARM:], self.hi[N_ARM:]
        self.ee = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "leap_palm")
        self.cube = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "object")
        self.cube_geom = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "object")
        self.tips = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, t) for t in TIPS]
        self.cube_qadr = self.m.jnt_qposadr[self.m.body_jntadr[self.cube]]
        self.substeps = 8
        self.render_mode = render_mode
        self._renderer = None

        # mink IK (position-priority)
        self.config = mink.Configuration(self.m)
        self.frame_task = mink.FrameTask("leap_palm", "body",
                                         position_cost=8.0, orientation_cost=0.4, lm_damping=1e-2)
        self.posture_task = mink.PostureTask(self.m, cost=1e-3)

        # grip-point offset in palm frame: calibrated cage center (see calib_search.py)
        self.goff = GOFF.copy()

        self.action_space = spaces.Box(-1.0, 1.0, (16,), np.float32)
        obs_dim = 16 + 16 + 12 + 3 + 1
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self._rng = np.random.default_rng(seed)

    # ---- helpers ----
    def _set_state(self, arm_q, hand_ctrl, cube_pos):
        self.d.qpos[:N_ARM] = arm_q
        if cube_pos is not None:
            self.d.qpos[self.cube_qadr:self.cube_qadr + 3] = cube_pos
            self.d.qpos[self.cube_qadr + 3:self.cube_qadr + 7] = [1, 0, 0, 0]
        self.d.qvel[:] = 0
        self.d.ctrl[:N_ARM] = arm_q
        self.d.ctrl[N_ARM:] = hand_ctrl
        mujoco.mj_forward(self.m, self.d)

    def _ik_armq(self, gc_target, start_q, iters=200, dt=0.01):
        tpos = np.asarray(gc_target, float) - R_DES @ self.goff
        T = mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R_DES), tpos)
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

    def _tip_dists(self):
        cp = self.d.xpos[self.cube]
        return np.array([np.linalg.norm(self.d.xpos[t] - cp) for t in self.tips])

    def _obs(self):
        hand_q = self.d.qpos[N_ARM:N_ARM + 16]
        hand_v = self.d.qvel[N_ARM - 0:][:16] if False else self.d.qvel[6:6 + 16]
        cp = self.d.xpos[self.cube]
        tip_vecs = np.concatenate([self.d.xpos[t] - cp for t in self.tips])
        rel = cp - self.d.xpos[self.ee]
        phase = np.array([1.0 if self.t >= GRASP_STEPS else 0.0])
        return np.concatenate([hand_q, hand_v, tip_vecs, rel, phase]).astype(np.float32)

    def _contacts(self):
        n = 0
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if c.geom1 == self.cube_geom or c.geom2 == self.cube_geom:
                other = c.geom2 if c.geom1 == self.cube_geom else c.geom1
                bid = self.m.geom_bodyid[other]
                # count only hand/finger contacts (body name starts with 'leap')
                nm = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, bid)
                if nm and nm.startswith("leap"):
                    n += 1
        return n

    # ---- gym API ----
    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        for _ in range(8):
            cx = 0.45 + self._rng.uniform(-0.04, 0.04)
            cy = 0.0 + self._rng.uniform(-0.04, 0.04)
            cube_pos = np.array([cx, cy, 0.225])
            # top-down: palm hovers ABOVE the object, open fingers splayed up/clear.
            self.arm_grasp = self._ik_armq(cube_pos, self.home)
            self.arm_lift = self._ik_armq(cube_pos + [0, 0, LIFT_HEIGHT], self.arm_grasp)
            # teleport open hand to the grasp pose and settle (palm clears the object)
            self._set_state(self.arm_grasp, self.h_lo, cube_pos)
            for _ in range(12):
                self.d.ctrl[:N_ARM] = self.arm_grasp
                self.d.ctrl[N_ARM:] = self.h_lo
                for _ in range(self.substeps):
                    mujoco.mj_step(self.m, self.d)
            if self.d.xpos[self.cube][2] > 0.18:  # object stayed put -> good reset
                break
        self.cube0_z = float(self.d.xpos[self.cube][2])
        self.hand_cur = self.h_lo.copy()  # rate-limited finger target starts open
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        a = np.clip(action, -1, 1)
        # Center the action on the WORKING close region (~70%): neutral action
        # (0) -> 0.7 close, a=+1 -> fully closed, a=-1 -> 0.3. This warm-starts
        # PPO in the basin that holds the object instead of around 50% (open-ish).
        frac = np.clip(0.7 + 0.4 * a, 0.0, 1.0)
        hand_target = self.h_lo + frac * (self.h_hi - self.h_lo)
        # rate-limit finger motion (real hands close at finite speed): this makes
        # the close GRADUAL, which is what holds the object instead of ejecting it.
        max_delta = (self.h_hi - self.h_lo) * 0.08
        self.hand_cur = self.hand_cur + np.clip(hand_target - self.hand_cur,
                                                -max_delta, max_delta)
        hand_ctrl = self.hand_cur
        # arm: hold grasp pose, then interpolate up during lift phase
        if self.t < GRASP_STEPS:
            arm_ctrl = self.arm_grasp
        else:
            f = min(1.0, (self.t - GRASP_STEPS) / LIFT_STEPS)
            arm_ctrl = (1 - f) * self.arm_grasp + f * self.arm_lift
        self.d.ctrl[:N_ARM] = arm_ctrl
        self.d.ctrl[N_ARM:] = hand_ctrl
        for _ in range(self.substeps):
            mujoco.mj_step(self.m, self.d)
        self.t += 1

        cube_z = float(self.d.xpos[self.cube][2])
        lift = cube_z - self.cube0_z
        tipd = self._tip_dists().mean()
        ncon = self._contacts()
        # LIFT must dominate. A small contact shaping term (capped) nudges the
        # fingers onto the object, but the previous 0.3*ncon swamped the lift
        # term, so the policy learned to TOUCH forever without lifting. Make lift
        # the objective and add a terminal bonus for a held lift.
        reward = 0.05 * min(ncon, 4) + 20.0 * max(0.0, lift)
        knocked = cube_z < 0.10  # fell off the table
        terminated = knocked
        if knocked:
            reward -= 3.0
        truncated = self.t >= (GRASP_STEPS + LIFT_STEPS)
        success = lift > 0.05
        if truncated and success:
            reward += 10.0  # terminal bonus for actually holding the lift
        info = {"lift": lift, "success": success, "contacts": ncon}
        return self._obs(), reward, terminated, truncated, info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, 720, 1280)
            self._cam = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "demo")
        self._renderer.update_scene(self.d, camera=self._cam)
        return self._renderer.render()


if __name__ == "__main__":
    env = LeapGraspEnv()
    obs, _ = env.reset()
    print("obs_dim", obs.shape, "action_dim", env.action_space.shape, flush=True)
    ret = 0.0
    for i in range(GRASP_STEPS + LIFT_STEPS):
        # heuristic test: close fingers
        a = np.ones(16, dtype=np.float32)
        obs, r, term, trunc, info = env.step(a)
        ret += r
        if term or trunc:
            break
    print(f"heuristic(all-close) return={ret:.2f} final lift={info['lift']:.3f} "
          f"success={info['success']} contacts={info['contacts']}", flush=True)
    print("ENV_OK", flush=True)
