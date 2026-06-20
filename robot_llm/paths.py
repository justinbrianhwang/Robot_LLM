"""Project paths. Everything is resolved relative to the repo root so the code
runs from anywhere without hard-coded absolute paths."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT, "output")

# MuJoCo Menagerie (Franka Panda + LEAP hand assets). Preferred location is
# inside the repo; fall back to a sibling checkout next to the repo so a single
# local clone can be shared. See the README for the one-line clone command.
_in_repo = os.path.join(ROOT, "mujoco_menagerie")
_sibling = os.path.join(os.path.dirname(ROOT), "mujoco_menagerie")
MENAGERIE_DIR = _in_repo if os.path.isdir(_in_repo) else _sibling

os.makedirs(OUTPUT_DIR, exist_ok=True)
