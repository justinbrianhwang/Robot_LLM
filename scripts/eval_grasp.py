"""Evaluate the trained PPO grasp policy: success rate over N episodes +
record a rollout video. Also reports the naive all-close baseline for contrast.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot_llm.paths import ROOT, OUTPUT_DIR, MENAGERIE_DIR
import sys

import numpy as np
import imageio.v2 as imageio
from stable_baselines3 import PPO

from robot_llm.env import LeapGraspEnv, GRASP_STEPS, LIFT_STEPS

N_EVAL = 30
EP_LEN = GRASP_STEPS + LIFT_STEPS


def run(policy, env, seed, record=None):
    obs, _ = env.reset(seed=seed)
    writer = imageio.get_writer(record, fps=20, codec="libx264", quality=8) if record else None
    info = {}
    for _ in range(EP_LEN):
        a = policy(obs)
        obs, r, term, trunc, info = env.step(a)
        if writer:
            writer.append_data(env.render())
        if term or trunc:
            break
    if writer:
        writer.close()
    return float(info.get("success", 0.0)), float(info.get("lift", 0.0))


def main():
    env = LeapGraspEnv(render_mode="rgb_array")
    model = PPO.load(os.path.join(ROOT, "grasp_ppo"), device="cuda")

    def learned(obs):
        return model.predict(obs, deterministic=True)[0]

    def naive(obs):
        return np.ones(16, dtype=np.float32)

    for name, pol in [("naive", naive), ("learned", learned)]:
        succ, lifts = [], []
        for s in range(N_EVAL):
            ok, lift = run(pol, env, seed=1000 + s)
            succ.append(ok); lifts.append(lift)
        print(f"[eval] {name}: success={np.mean(succ):.2f} ({int(sum(succ))}/{N_EVAL}) "
              f"mean_lift={np.mean(lifts):.3f}", flush=True)
        # record one rollout
        run(pol, env, seed=1234, record=fos.path.join(OUTPUT_DIR, "grasp_{name}.mp4"))
    print("EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
