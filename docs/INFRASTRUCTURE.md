# Infrastructure

> **Note on layout.** This document describes the architecture using the original
> flat filenames. In the packaged project they map as:
> `build_arm_hand.py -> robot_llm/model.py`, `grasp_lib.py -> robot_llm/grasp.py`,
> `leap_grasp_env.py -> robot_llm/env.py`, `vlm_policy.py -> robot_llm/vlm.py`, and
> all other scripts live under `scripts/`. Run entry points as
> `python scripts/<name>.py` (not the per-module commands shown below).

## Project goal

This codebase supports local-VLM zero-shot dexterous manipulation research with Qwen2.5-VL. The robot is a 23-DoF Franka Panda arm plus LEAP hand, simulated in MuJoCo on an RTX 5090. Isaac Lab was tried and then dropped because of a Blackwell/driver Vulkan render crash; MuJoCo is the renderer used here.

## Modules

### build_arm_hand.py

Purpose: builds the combined Franka Panda + right LEAP hand MuJoCo model with `MjSpec`, attaches the LEAP palm to the Panda flange, adds the scene object/table/camera, restores LEAP contact-stability options, and can render a demo video.

Key classes/functions:
- `home_arm_qpos()`: loads the Panda home keyframe and returns the 7 arm joint positions.
- `build_model(tabletop=False)`: returns the compiled MuJoCo model; `tabletop=True` adds the table and graspable cube setup used by grasp code.
- `main()`: animates the hand, holds the arm at home, and writes `output/franka_leap_demo.mp4` plus a PNG frame.

Run:

```powershell
conda run -n dexterous python build_arm_hand.py
```

### vlm_policy.py

Purpose: wraps local `Qwen/Qwen2.5-VL-7B-Instruct` as a zero-shot visual policy. It supports both high-level primitive selection from an RGB frame and target-object visual grounding.

Key classes/functions:
- `VLMPolicy`: loads the Qwen2.5-VL processor/model on CUDA.
- `predict_action(rgb, instruction)`: asks the VLM for one JSON primitive such as `move_left`, `grasp`, or `done`.
- `locate_target(rgb, what)`: asks the VLM to locate an object and parses either `bbox_2d` pixels or `{x, y}` point output into normalized image coordinates.
- `_parse(text)`: extracts and validates JSON primitive output.

Run:

```powershell
conda run -n dexterous python vlm_policy.py
```

### compare_policies.py

Purpose: compares oracle, naive VLM, and VLM-grounding policies in the same MuJoCo environment with the same primitive execution, IK controller, metrics, and video output.

Key classes/functions:
- `Env`: shared simulation wrapper for reset, rendering, pixel raycasting, IK, servoing, and primitive application.
- `hardcoded_policy(env)`: oracle policy using ground-truth cube and palm positions.
- `run_episode(...)`: runs primitive policies and records success metrics/video.
- `run_grounding_episode(...)`: uses `VLMPolicy.locate_target()`, raycasts the grounded pixel into 3D scene geometry, servo-controls to the target, then grasps.
- `main()`: selects modes and prints the comparison table.

Run:

```powershell
conda run -n dexterous python compare_policies.py all
```

Other accepted modes in the code are `hardcoded`, `vlm`, `vlm_naive`, `grounding`, and `both`.

### grasp_lib.py

Purpose: provides deterministic grasp infrastructure for the tabletop Franka+LEAP model. It computes a palm-frame grip offset from fingertip positions, solves arm IK with `mink`, closes the hand gradually, and tests lift success.

Key classes/functions:
- `ORIENTATIONS`: candidate palm orientations; **`topdown` is the validated one** (palm +z up, fingers curl down, thumb opposes -> a real cage). `side_y`/`side_x`/`down` are kept for reference but do NOT grasp.
- `GRASP_R`, `GRASP_GOFF=[-0.03,-0.02,-0.10]`, `GRASP_CLOSE=0.9`: the calibrated top-down grasp constants (found by `calib_search.py`). `GRASP_GOFF` is the cage-center grip offset in the palm frame (~9 cm below the palm), NOT the old fingertip-centroid heuristic.
- `GraspSystem`: owns the tabletop MuJoCo model, data, actuator ranges, body IDs, IK tasks, and grasp helpers.
- `hand_ctrl(frac)`: maps a close fraction to LEAP actuator controls.
- `grip_offset(grip_frac)`: (legacy) fingertip-centroid heuristic; superseded by the calibrated `GRASP_GOFF`.
- `ik(...)`: solves Panda arm IK to place the grip point at the cube.
- `grasp_and_lift(...)`: deterministic open-settle-GRADUAL close-lift trial returning lift height and held/not-held status.
- `auto_grasp(cube_pos, ...)`: applies the validated top-down grasp (3/3 held, +0.22 m lift). Use this instead of re-deriving the geometry.

The grasp geometry was the root cause of earlier "tap, don't grasp" failures: the old `side_y` orientation left the thumb ~21 cm from the object (no opposition), so closing the fingers only batted the object away. `calib_aperture.py` mapped the fingertip positions per close fraction (revealing the cage center ~9 cm below the palm) and `calib_search.py` found `topdown` + `GRASP_GOFF` holds across all close fractions.

Run:

```powershell
conda run -n dexterous python grasp_lib.py
```

This module has no `main()` block, so the command imports definitions and exits without running a grasp trial.

### grasp_sweep.py

Purpose: searches for a reliable deterministic grasp by sweeping orientation, grip fraction, and close fraction over nine tabletop cube positions.

Key classes/functions:
- `POSITIONS`: 3x3 grid of cube positions around the tabletop center.
- `main()`: constructs `GraspSystem`, evaluates each orientation/grip/close configuration, prints success rate and mean lift, then reports the best configuration.

Run:

```powershell
conda run -n dexterous python grasp_sweep.py
```

### compare_grasp.py

Purpose: the headline research comparison — **HARDCODED vs VLM for real GRASPING (lift)**, not just reaching. Both paths use the identical validated top-down grasp; the only difference is where the hand is aimed (ground-truth position vs VLM-grounded pixel raycast to 3D). The object always stays at its true position, so the metric (did the object lift) isolates how perception error propagates into grasping.

Key functions:
- `grasp_execute(g, true_pos, aim_pos, ...)`: object at `true_pos`, hand aimed at `aim_pos`; gradual close + lift; returns `(lift, held, final_z)`.
- `raycast_pixel(...)`: unprojects a VLM pixel through the demo camera to a 3D hit.
- `run(mode)`: runs `hardcoded` and/or `vlm` over fixed test positions, records per-policy videos, prints the success table.

Run:

```powershell
conda run -n dexterous python compare_grasp.py both
```

Result (sphere): hardcoded **3/3 held**, VLM **2/3 held**. The VLM miss had a 2.6 cm aim error vs a ~2.5 cm grip tolerance; the two successes had ~2.0 cm error. Zero-shot VLM localization is precise enough for reaching (~10 cm tolerance) but marginal for grasping (~2-3 cm tolerance).

### leap_grasp_env.py

Purpose: defines a Gymnasium environment for learning LEAP finger control. The arm pose is scripted by `mink` IK; the policy controls the 16 LEAP finger joints during grasp and lift.

Key classes/functions:
- `LeapGraspEnv`: Gym environment with 16-D continuous action space and observations containing hand state, fingertip-to-cube vectors, palm/cube relation, and phase.
- `reset(...)`: randomizes cube position, solves grasp/lift arm poses, and settles the open hand around the cube.
- `step(action)`: maps normalized actions to finger controls, holds or lifts the arm, computes dense reward, and reports lift/success/contact info.
- `render()`: returns RGB frames from the fixed MuJoCo `demo` camera.

Run:

```powershell
conda run -n dexterous python leap_grasp_env.py
```

### train_grasp.py

Purpose: trains a PPO policy with Stable-Baselines3 to control LEAP finger joints in `LeapGraspEnv` across randomized cube positions.

Key classes/functions:
- `StatsCallback`: periodically prints rolling success, lift, and episode reward.
- `main()`: creates 8 subprocess environments, trains PPO for `300_000` timesteps on CUDA, and saves `grasp_ppo.zip`.

Run:

```powershell
conda run -n dexterous python train_grasp.py
```

### eval_grasp.py

Purpose: evaluates the saved PPO grasp policy against a naive all-close baseline and records rollout videos.

Key classes/functions:
- `run(policy, env, seed, record=None)`: runs one episode, optionally writing a video.
- `main()`: loads `grasp_ppo`, evaluates both naive and learned policies over 30 seeds, prints success/lift metrics, and records `output/grasp_naive.mp4` and `output/grasp_learned.mp4`.

Run:

```powershell
conda run -n dexterous python eval_grasp.py
```

## Data flow / how it fits together

`build_arm_hand.py` is the shared model source. It composes the Panda and LEAP XML assets from MuJoCo Menagerie, adds the scene geometry and fixed `demo` camera, and sets MuJoCo options needed for stable contacts.

For VLM grounding comparison, `compare_policies.py` calls `build_model()` and `home_arm_qpos()` to create the shared environment. The oracle path chooses primitives from ground-truth positions. The VLM path loads `VLMPolicy` from `vlm_policy.py`; the naive mode asks for discrete primitives directly, while the grounding mode asks the VLM for a target pixel, raycasts that pixel through the MuJoCo camera into 3D, and uses the same IK/servo/grasp execution as the oracle comparison.

For grasp work, `grasp_lib.py` and `leap_grasp_env.py` both call `build_model(tabletop=True)` to use the tabletop cube setup. `grasp_lib.py` provides deterministic grip-offset, IK, close, and lift routines; `grasp_sweep.py` uses it to evaluate hand orientation and closing parameters. `leap_grasp_env.py` turns the same model into a Gymnasium task where the arm is scripted by IK and the policy controls the 16 finger actions. `train_grasp.py` trains PPO on that environment, and `eval_grasp.py` loads the saved policy for quantitative evaluation and videos.

## Status

**Deterministic grasp: WORKING.** The root cause of the earlier "tap, don't grasp" behaviour was grip geometry, not physics or RL: the `side_y` orientation never opposed the thumb. With the calibrated top-down grasp (`grasp_lib.auto_grasp`, `GRASP_R`/`GRASP_GOFF`/`GRASP_CLOSE`), the hand lifts the sphere +0.22 m, 3/3 across randomized positions. Demo: `output/grasp_demo.mp4`.

**Hardcoded vs VLM (headline result): DONE.** `compare_grasp.py both` — hardcoded 3/3, VLM (Qwen2.5-VL zero-shot grounding) 2/3. The single VLM failure was a 2.6 cm localization error against a ~2.5 cm grip tolerance. Finding: zero-shot VLM perception suffices for reaching but is marginal for grasping precision.

**RL (learned finger control): NOT converging from scratch.** `train_grasp.py` on the corrected `LeapGraspEnv` plateaus at ~15% success (vs ~25% for a fixed close, 100% for the scripted grasp). Reward reshaping (drop the hover term, lift-dominant, terminal bonus) raised episode reward but not lift. The control-learning problem is hard from a random init; the recommended fix is to warm-start via behaviour cloning from the deterministic grasp, then PPO fine-tune. This is itself a legitimate comparison result: with scripted perception, learned control is the bottleneck, mirroring how with scripted control, learned (VLM) perception is the bottleneck.

### Calibration / diagnostic scripts
- `diag_ceiling.py` — is a successful grasp reachable from the reset pose (success ceiling of fixed finger patterns)?
- `calib_aperture.py` — maps each fingertip's palm-frame position per close fraction (reveals the cage center).
- `calib_search.py` — searches (orientation × grip-center × close) for a held grasp; found the validated `topdown` + `GRASP_GOFF`.
- `render_grasp_demo.py` — records `output/grasp_demo.mp4` of the working grasp.
