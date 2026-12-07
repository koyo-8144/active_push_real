# import numpy as np
# import panda_py
# import sys
# from pathlib import Path

# # Add root directory to sys.path if run directly
# sys.path.append(str(Path(__file__).resolve().parent.parent))
# from .utils import HOSTNAME

# # cube, tincan, placon
# OBJ = "placon"
# M_GT = 0.297
# # M_GT = 0.0
# # rubber, woodsmooth, woodrough
# SURFACE = "rubber"

# USE_MANUAL_ACTIONS = True
# CLOSE_GRIPPER_EVAL = True

# if OBJ == "cube":
#     FIXED_Z = 0.09
#     OBJ_SIZE = 0.15 # cube:15cm^3, tincan: 10cm^3, placon: 12cm^3

#     if SURFACE == "rubber":
#         MU_GT = 0.4334
#     elif SURFACE == "woodsmooth":
#         MU_GT = 0.3421
#     elif SURFACE == "woodrough":
#         MU_GT = 0.2550
# elif OBJ == "tincan":
#     FIXED_Z = 0.07
#     OBJ_SIZE = 0.10

#     if SURFACE == "rubber":
#         MU_GT = 0.3654
#     elif SURFACE == "woodsmooth":
#         MU_GT = 0.2724
#     elif SURFACE == "woodrough":
#         MU_GT = 0.3747
# elif OBJ == "placon":
#     FIXED_Z = 0.07
#     OBJ_SIZE = 0.12

#     if SURFACE == "rubber":
#         MU_GT = 0.2987
#     elif SURFACE == "woodsmooth":
#         MU_GT = 0.1580
#     elif SURFACE == "woodrough":
#         MU_GT = 0.1799


# OBJ_SURFACE_PAIR = f"{OBJ}{M_GT}-{SURFACE}_{MU_GT}"


# G = 9.81

# # Real-World Ranges
# REAL_M_MAX = 1.980
# REAL_M_MIN = 0.211
# REAL_MU_MAX = 0.4334
# REAL_MU_MIN = 0.1580
# REAL_M_RANGE = REAL_M_MAX - REAL_M_MIN
# REAL_MU_RANGE = REAL_MU_MAX - REAL_MU_MIN
# REAL_FRIC_RANGE = (REAL_M_MAX * REAL_MU_MAX * G) - (REAL_M_MIN * REAL_MU_MIN * G)


# OBJ_POS = np.array([0.3, 0.0, FIXED_Z])

# def move_to_xyz():
#     print(f"Connecting to {HOSTNAME}...")
#     panda = panda_py.Panda(HOSTNAME)
    
#     # 1. Reset to neutral to guarantee a safe, downward-facing wrist orientation
#     panda.move_to_start()
    
#     # 2. Copy the current pose to retain the safe rotation matrix
#     target_pose = panda.get_pose()
    
#     # 3. Overwrite the translation column with your target XYZ
#     target_pose[0:3, 3] = OBJ_POS
    
#     # 4. Solve Inverse Kinematics using current joints as the seed
#     curr_q = panda.get_state().q
#     q_target = panda_py.ik(target_pose, q_init=curr_q)
    
#     # 5. Execute the move if reachable
#     if q_target is not None and not np.isnan(q_target).any():
#         print(f"Trajectory found. Moving to {OBJ_POS}...")
#         panda.move_to_joint_position(q_target, speed_factor=0.2)
#         print("Movement complete.")
#     else:
#         print("IK Failed: The requested position is outside the workspace limits.")

# def move_to_xyz_set():
#     print(f"Connecting to {HOSTNAME}...")
#     panda = panda_py.Panda(HOSTNAME)
    
#     # 1. Reset to neutral to guarantee a safe, downward-facing wrist orientation
#     panda.move_to_start()
    
#     # 2. Copy the current pose to retain the safe rotation matrix
#     target_pose = panda.get_pose()
    
#     # 3. Overwrite the translation column with your target XYZ
#     OBJ_POS[2] += 0.1
#     target_pose[0:3, 3] = OBJ_POS
    
#     # 4. Solve Inverse Kinematics using current joints as the seed
#     curr_q = panda.get_state().q
#     q_target = panda_py.ik(target_pose, q_init=curr_q)
    
#     # 5. Execute the move if reachable
#     if q_target is not None and not np.isnan(q_target).any():
#         print(f"Trajectory found. Moving to {OBJ_POS}...")
#         panda.move_to_joint_position(q_target, speed_factor=0.2)
#         print("Movement complete.")
#     else:
#         print("IK Failed: The requested position is outside the workspace limits.")

# if __name__ == "__main__":
#     move_to_xyz()
#     move_to_xyz_set()