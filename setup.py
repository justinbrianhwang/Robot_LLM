from setuptools import setup, find_packages

setup(
    name="robot_llm",
    version="0.1.0",
    description="Dexterous pick-and-place with a Franka + LEAP hand in MuJoCo: "
                "hardcoded control vs. a local VLM (Qwen2.5-VL) policy.",
    author="justinbrianhwang",
    packages=find_packages(),
    python_requires=">=3.10",
)
