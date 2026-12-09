import os

import numpy as np

hostname_vincent = '172.22.2.3'
hostname_bob = '172.22.2.4'

USER_NAME = 'cobotmakerspace'
PASSWORD = 'cobotmakerspace'



PUSHSET_POSE_V1 = np.array([
    [ 0.,  1., 0.,  0.41308047,],
    [ 0.,  0., 1., -0.01612842,],
    [ 1.,  0., 0.,  0.07658673,],
    [ 0.,  0., 0.,          1.,]
])




PUSHSET_Q_V1 = np.array([
    -0.852148751337913, 1.1573284969047053, -0.12168608730060357, -1.2507769851512773, 0.7917023137013117, 0.986492392027983, -1.9371021080181205
])



PUSHSET_Q = PUSHSET_Q_V1

PUSHSET_POSE = PUSHSET_POSE_V1
USE_IK = 1
NUM_ACTION = 1

HOSTNAME = hostname_vincent
# HOSTNAME = hostname_bob


# cube, tincan, placon
OBJ = "cube"
M_GT = 0.387
# M_GT = 0.0
# rubber, woodsmooth, woodrough
SURFACE = "woodsmooth"

USE_MANUAL_ACTIONS = True
CLOSE_GRIPPER_EVAL = True

if OBJ == "cube":
    FIXED_Z = 0.09
    OBJ_SIZE = 0.15 # cube:15cm^3, tincan: 10cm^3, placon: 12cm^3

    if SURFACE == "rubber":
        MU_GT = 0.4334
    elif SURFACE == "woodsmooth":
        MU_GT = 0.3421
    elif SURFACE == "woodrough":
        MU_GT = 0.2550
elif OBJ == "tincan":
    FIXED_Z = 0.07
    OBJ_SIZE = 0.10

    if SURFACE == "rubber":
        MU_GT = 0.3654
    elif SURFACE == "woodsmooth":
        MU_GT = 0.2724
    elif SURFACE == "woodrough":
        MU_GT = 0.3747
elif OBJ == "placon":
    FIXED_Z = 0.07
    OBJ_SIZE = 0.12

    if SURFACE == "rubber":
        MU_GT = 0.2987
    elif SURFACE == "woodsmooth":
        MU_GT = 0.1580
    elif SURFACE == "woodrough":
        MU_GT = 0.1799


OBJ_SURFACE_PAIR = f"{OBJ}{M_GT}-{SURFACE}_{MU_GT}"


G = 9.81

# Real-World Ranges
REAL_M_MAX = 1.980
REAL_M_MIN = 0.211
REAL_MU_MAX = 0.4334
REAL_MU_MIN = 0.1580
REAL_M_RANGE = REAL_M_MAX - REAL_M_MIN
REAL_MU_RANGE = REAL_MU_MAX - REAL_MU_MIN
REAL_FRIC_RANGE = (REAL_M_MAX * REAL_MU_MAX * G) - (REAL_M_MIN * REAL_MU_MIN * G)


OBJ_POS = np.array([0.3, 0.0, FIXED_Z])

# =============================================================================
# ONLINE ESTIMATION  (estimators.py, collect_estimate.py, plot_estimate_polar.py)
# =============================================================================
# Variants to load (each as PhyPush and / or ProPPush, ESTIMATOR_BACKENDS below). Any subset of:
#   vel_only, vel_manip_cond, vel_dirmanip_cond, vel_manip_seq,
#   vel_dirmanip_seq, vel_osim_seq, vel_eff_seq
# (The ESTIMATOR_VARIANTS environment variable, if set, overrides this list.)
ESTIMATOR_VARIANTS = [
    "vel_only",
    # "vel_manip_cond",
    # "vel_dirmanip_cond",
    # "vel_manip_seq",
    # "vel_dirmanip_seq",
    # "vel_osim_seq",
    # "vel_eff_seq",
]

# =============================================================================
# START MODE  (collect_multi_angle_data.py, collect_estimate.py, estimators.py)
# =============================================================================
#   "approach"  the hand starts 12 cm off the object and hits it (the original
#               pushes; window = 3 steps before the impact peak + 57 after)
#   "contact"   the closed gripper starts touching the object at rest: after the set
#               phase the robot stays where it is and waits while you place the object
#               against the gripper by hand (press Enter, or CONTACT_WAIT seconds), then
#               pushes from rest; window = the first 60 steps of the push
#               (+ CONTACT_WINDOW_OFFSET). Matches the simulated contact-start data
#               (collect.py --start-mode contact).
# The data, the online estimates and the model checkpoints are kept apart per mode.
START_MODE = "contact"

CONTACT_WAIT = 2.0           # "enter": wait for Enter; a number: wait that many seconds
CONTACT_SETTLE = 1.0             # s, still time after Enter (hand away from the object)
CONTACT_PUSH_DURATION = 1.0      # s, push length (100-step context + margin; sim: 1.0 s)
# The real logger stores the state read BEFORE each 10 ms command, the simulator the
# state AFTER it, so real step k+1 is sim step k. Offset 1 makes the real window start
# at the same moment as the simulated one (sim window_offset 0).
CONTACT_WINDOW_OFFSET = 1
# After the push the hand backs off along the push line, away from the object, so it
# does not stay pressed on it. CONTACT_RETREAT = 0 switches this off.
CONTACT_RETREAT = 0.05           # m, back-off distance
CONTACT_RETREAT_SPEED = 0.05     # m/s
CONTACT_RETREAT_DELAY = 0.0      # s, wait after the push before backing off

# =============================================================================
# TRAINED MODELS  (estimators.py)
# =============================================================================
# The training repo on this computer, and the checkpoint set of each start mode
# (results/checkpoints/<tag>/ for PhyPush, results/diffusion/<tag>/ for ProPPush).
PHYPUSH_REPO = os.path.expanduser(os.environ.get("PHYPUSH_REPO", "~/phypush_mujoco"))
MODEL_TAG = {
    "approach": "data_cube_closed_gripper_multi_angle_mjx__noisy",
    "contact": "data_cube_closed_gripper_multi_angle_mjx_imp10_pads_contact__noisy",
}
# Which estimators run for the variants in ESTIMATOR_VARIANTS:
#   "both"      PhyPush '<variant>' AND ProPPush '<variant>_diffusion', as pairs (default)
#   "phypush"   PhyPush Transformer only
#   "proppush"  ProPPush Diffusion only (its frozen Transformer still runs inside it)
# The ESTIMATOR_BACKENDS environment variable, if set, overrides this.
ESTIMATOR_BACKENDS = "both"
PROPPUSH_CKPT = "last"           # last | best  (evaluate_diffusion.py uses last)
PROPPUSH_N_Z = 100               # samples per push

# Gripper state(s) pushed at every angle: "closed", "opened" or "both".
# Read by collect_multi_angle_data.py and collect_estimate.py (which pushes),
# and by plot_estimate_polar.py (which images to draw).
# "both" pushes closed first, then opened, as before.
GRIPPER_MODE = "closed"

# =============================================================================
# SIM-vs-REAL PUSH GEOMETRY CHECK  (plot_push_geometry.py)
# =============================================================================
# A small extract of the MJX training CSV: push_angle_deg, push_dir_b_*,
# arm_q0..6 and arm_ee_pos_* for 5 rows near each real angle. Made on the
# simulation computer (command in README.md, "Sim-vs-real push geometry") and
# copied here; any collect.py CSV with those columns works too.
SIM_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_geom_check.csv")
# Which sim angle a real push angle corresponds to:
#     sim_angle = SIM_ANGLE_SIGN * real_angle + SIM_ANGLE_OFFSET_DEG
# +1 / 0 for the MJX collector: phypush_mjx.MjxPush._start_pose places the push
# start at CUBE_XY + r (cos theta, sin theta) with the hand yawed theta + pi,
# exactly what get_pose_from_actions does with theta = a0 * 180, and collect.py
# simulates real trial1 (a0 = -0.3) at -54 deg. (compare_sim_real_channels.py
# uses -1 for its sim_channels.csv; plot_push_geometry.py shows which is right
# for a given sim CSV: the arms overlap only with the right sign.)
SIM_ANGLE_SIGN = 1.0
SIM_ANGLE_OFFSET_DEG = 0.0