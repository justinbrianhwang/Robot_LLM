"""Robot_LLM: dexterous pick-and-place with a Franka + LEAP hand in MuJoCo,
comparing hardcoded control against a local VLM (Qwen2.5-VL) policy.

Submodules are imported explicitly to avoid pulling heavy deps (torch,
stable-baselines3) unless they're actually used:

    from robot_llm.model import build_model, build_pickplace_model
    from robot_llm.grasp import GraspSystem
    from robot_llm.env import LeapGraspEnv
    from robot_llm.vlm import VLMPolicy
"""
__version__ = "0.1.0"
