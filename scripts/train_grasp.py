"""Train a LEAP finger-grasp policy with PPO on LeapGraspEnv.

Policy controls the 16 finger joints to grasp & lift the cube across randomized
cube positions. Logs success rate + mean lift. Saves the model.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot_llm.paths import ROOT, OUTPUT_DIR, MENAGERIE_DIR
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from robot_llm.env import LeapGraspEnv

TOTAL_STEPS = 300_000
N_ENVS = 8


class StatsCallback(BaseCallback):
    """Print rolling success rate + mean lift from the Monitor ep buffer."""
    def __init__(self, every=20_000):
        super().__init__()
        self.every = every
        self._next = every

    def _on_step(self):
        if self.num_timesteps >= self._next:
            self._next += self.every
            buf = self.model.ep_info_buffer
            if buf:
                succ = np.mean([e.get("success", 0.0) for e in buf])
                lift = np.mean([e.get("lift", 0.0) for e in buf])
                rew = np.mean([e.get("r", 0.0) for e in buf])
                print(f"[train] steps={self.num_timesteps} success={succ:.2f} "
                      f"mean_lift={lift:.3f} ep_rew={rew:.1f}", flush=True)
        return True


def main():
    env = make_vec_env(
        LeapGraspEnv, n_envs=N_ENVS, vec_env_cls=SubprocVecEnv,
        monitor_kwargs={"info_keywords": ("success", "lift")},
    )
    model = PPO("MlpPolicy", env, n_steps=512, batch_size=2048, n_epochs=10,
                gamma=0.99, gae_lambda=0.95, ent_coef=0.005, learning_rate=3e-4,
                policy_kwargs={"net_arch": [256, 256]}, verbose=0, device="cuda")
    print(f"[train] start: {TOTAL_STEPS} steps, {N_ENVS} envs", flush=True)
    model.learn(total_timesteps=TOTAL_STEPS, callback=StatsCallback())
    model.save(os.path.join(ROOT, "grasp_ppo"))
    print("TRAIN_DONE saved grasp_ppo.zip", flush=True)


if __name__ == "__main__":
    main()
