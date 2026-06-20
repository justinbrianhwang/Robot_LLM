"""Search (orientation x grip-center x close-fraction) for a REAL held grasp,
using the empirically-found cage center (~9cm below palm) instead of the broken
fingertip-centroid heuristic. Reports every held config so we can lock in goff.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from robot_llm.grasp import GraspSystem

g = GraspSystem(obj_shape="sphere")
cube = np.array([0.45, 0.0, 0.225])

# orientations: columns = palm x,y,z axes in world.
# We want the grip center (palm-frame -z, ~9cm below palm) to sit at the object
# with the palm hovering above -> need palm +z pointing UP (top-down cage).
ORI = {
    "topdown":   np.column_stack([[1, 0, 0], [0, 1, 0], [0, 0, 1]]).astype(float),
    "topdown_x": np.column_stack([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]).astype(float),
    "side_y":    np.column_stack([[0, 1, 0], [0, 0, 1], [-1, 0, 0]]).astype(float),
    "down":      np.column_stack([[1, 0, 0], [0, -1, 0], [0, 0, -1]]).astype(float),
}

# grip center in palm frame (cage center from aperture map), meters
GOFFS = [
    np.array([-0.02, -0.02, -0.090]),
    np.array([-0.01, -0.02, -0.080]),
    np.array([-0.03, -0.02, -0.100]),
    np.array([ 0.00, -0.02, -0.075]),
]
CLOSES = [0.7, 0.85, 1.0]

held_list = []
for oname, R in ORI.items():
    for gi, goff in enumerate(GOFFS):
        for cf in CLOSES:
            try:
                dz, held = g.grasp_and_lift(cube, R, goff, cf)
            except Exception as e:
                print(f"{oname:9s} goff{gi} close={cf} ERR {e}", flush=True)
                continue
            cz = float(g.d.xpos[g.cube][2])
            spd = g.cube_speed()
            flag = "  <== HELD" if held else ""
            print(f"{oname:9s} goff{gi}{goff.round(3)} close={cf} "
                  f"final_z={cz:.3f} spd={spd:.2f} held={held}{flag}", flush=True)
            if held:
                held_list.append((oname, gi, goff.tolist(), cf, cz))
print("=== HELD CONFIGS ===", flush=True)
for h in held_list:
    print(h, flush=True)
print("SEARCH_DONE", flush=True)
