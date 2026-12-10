"""
Real-Franka push collection WITH online PhyPush estimation.

Collects exactly as collect_multi_angle_data.py does. It calls that script's own
run_random_poses(), so the motions, the recorded channels, the impact detection,
the windows, the CSVs, the metadata and the verification plots are the same
code, not a copy. The difference is a callback after every saved push, which:

  1. feeds the push's 60-step inference window to every loaded PhyPush
     Transformer variant (estimators.py),
  2. prints the estimates against the ground truth from consts.py,
  3. appends them to  data_estimate/estimates/gripper_<mode>/<pair>/estimates_<session>.csv,
  4. redraws  data_estimate/estimates/gripper_<mode>/<pair>/estimates_<session>.png  (and a live
     window when a display is available) with the estimates push by push,
  5. at the end of the session (POLAR=end) or after every push (POLAR=push),
     draws polar charts of the session in plot_estimator_polar.py's design into
     data_estimate/estimates/gripper_<mode>/<pair>/polar_<session>/ (plot_estimate_polar.py),
  6. for every ProPPush variant: saves the diffusion samples of every push to
     estimates_<session>_samples.npz (multipush_gain.py's format, so that script
     runs on it too) and, after every push (INTERSECTION=push, default) or at the
     end (INTERSECTION=end), draws the joint (mass, mu) 90 % region of each push
     angle, their intersection and the ground truth into
     data_estimate/estimates/gripper_<mode>/<pair>/intersection_<session>/<variant>_gripper_<state>_{log,linear}.png
     (estimate_intersection.py, multipush_gain.py's figure).

All of steps 1-6 live in online_estimation.py (OnlineEstimator), which the simulation
driver collect_estimate_sim.py uses too, so real and simulated sessions write the same
files. By default (ESTIMATE_PROCESS=worker) all of it runs in a separate, lower-priority
process: the robot process only hands each saved push over and moves on, so the
estimation can never hold up the robot connection. ESTIMATE_PROCESS=inline runs it in
the robot process after the push, as before. If it fails, the error is printed and the
collection carries on; the push data is already on disk by then.

Run from ~/panda-py:
    python -m active_proppush.collect_estimate
    ESTIMATOR_VARIANTS="vel_only vel_eff_seq" python -m active_proppush.collect_estimate
    LIVE_PLOT=off python -m active_proppush.collect_estimate      # file only

Data goes to active_proppush/data_estimate/ by default (data_estimate_contact/ when
consts.START_MODE = "contact"), so these runs do not mix with the dataset that
collect_multi_angle_data.py writes to data/, nor approach with contact sessions.
Set ESTIMATE_DATA_DIR to change it (e.g. to the data/ folder, to pool them).

START MODE AND MODELS: consts.START_MODE picks how the robot pushes (approach /
contact start) AND which trained models are loaded (consts.MODEL_TAG); a model
trained on the other mode is refused. Each variant in consts.ESTIMATOR_VARIANTS is
run as PhyPush ('<variant>') and / or ProPPush Diffusion ('<variant>_diffusion', with
its 95 % interval) on the same variant: consts.ESTIMATOR_BACKENDS = both (default,
pairs) | phypush | proppush, or ESTIMATOR_BACKENDS=... for one run. In the figure a
pair shares its colour: PhyPush circles, ProPPush squares with the interval bar.
"""

import os
import time

from .collect_multi_angle_data import run_random_poses
from .consts import OBJ_SURFACE_PAIR, M_GT, MU_GT, START_MODE, GRIPPER_MODE
from .estimators import load_estimators, DEFAULT_WEIGHTS
from .online_estimation import OnlineEstimator

HERE = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# CONFIGURATION
# =============================================================================
ESTIMATE_DATA_DIR = os.path.expanduser(os.environ.get(
    "ESTIMATE_DATA_DIR",
    os.path.join(HERE, "data_estimate" + ("" if START_MODE == "approach" else "_" + START_MODE))))
# Estimates are kept apart per consts.GRIPPER_MODE, like the push data:
#   <ESTIMATE_DATA_DIR>/estimates/gripper_<closed|opened|both>/<pair>/...
# ("both" = sessions that push with the gripper closed AND opened; their CSV and
# figure hold both states, so they get a folder of their own.)
GRIPPER_DIR = "gripper_" + GRIPPER_MODE
ESTIMATES_DIR = os.path.join(ESTIMATE_DATA_DIR, "estimates", GRIPPER_DIR)

# Live figure window: "auto" = only when a display is available, "on", "off".
# The PNG is written after every push in every mode.
LIVE_PLOT = os.environ.get("LIVE_PLOT", "auto").lower()
# Keep the live window open at the end until it is closed by hand.
LIVE_PLOT_HOLD = os.environ.get("LIVE_PLOT_HOLD", "on").lower() != "off"

# Polar charts (plot_estimate_polar.py, the plot_estimator_polar.py design) of
# this session, written to data_estimate/estimates/gripper_<mode>/<pair>/polar_<session>/.
#   "end"   once, when the session finishes (default)
#   "push"  after every push as well -- about a dozen images per push, so it
#           adds a few seconds between pushes
#   "off"   never; run plot_estimate_polar.py by hand instead
POLAR = os.environ.get("POLAR", "end").lower()

# ProPPush joint-distribution intersection figures (estimate_intersection.py):
#   "push" after every push (default)   "end" once at the end   "off" never
INTERSECTION = os.environ.get("INTERSECTION", "push").lower()
INTERSECTION_HDR = float(os.environ.get("INTERSECTION_HDR", 0.90))     # region mass
INTERSECTION_ALPHA = float(os.environ.get("INTERSECTION_ALPHA", 1.0))  # product tempering

# One figure per variant as well (consts.SAVE_EACH_LINE; env SAVE_EACH_LINE=1/0 overrides):
# .../estimates_<session>_lines/<variant>.png with that variant's PhyPush and ProPPush
# lines, next to the estimates_<session>.png that holds all lines.
try:
    from .consts import SAVE_EACH_LINE as _SAVE_EACH_LINE
except ImportError:
    _SAVE_EACH_LINE = False
SAVE_EACH_LINE = (os.environ.get("SAVE_EACH_LINE", str(_SAVE_EACH_LINE)).strip().lower()
                  in ("1", "true", "on", "yes"))

# Where the estimation runs:
#   "worker" (default)  a separate process at lower CPU priority; the robot process only
#                       hands each saved push over, so torch, matplotlib and the figures
#                       never compete with the robot connection (libfranka UDP timeouts)
#   "inline"            in the robot process after each push (the old way)
ESTIMATE_PROCESS = os.environ.get("ESTIMATE_PROCESS", "worker").strip().lower()
ESTIMATE_NICE = int(os.environ.get("ESTIMATE_NICE", 10))

SESSION = time.strftime("%Y%m%d-%H%M%S")


# =============================================================================
# MAIN
# =============================================================================
def load_banks():
    """The models of the gripper state(s) pushed (consts.model_tag): "closed" / "opened"
    load that set; "both" loads both, and every push uses its own state's models."""
    states = ("closed", "opened") if GRIPPER_MODE == "both" else (GRIPPER_MODE,)
    banks = {}
    for g in states:
        banks[g] = load_estimators(weights=DEFAULT_WEIGHTS, gripper=g)
        if not banks[g]:
            raise SystemExit(f"No {g}-gripper estimator could be loaded; check consts.MODEL_TAG"
                             f"{'' if g == 'closed' else '_OPENED'} and the checkpoints.")
    return {g: banks.get(g) for g in ("closed", "opened")}


def make_online(banks):
    online = _make_online(banks)
    # the loaded model folders, next to the session's estimates
    try:
        from .estimators import loaded_folders
        os.makedirs(online.out_dir, exist_ok=True)
        path = os.path.join(online.out_dir, f"models_{SESSION}.txt")
        with open(path, "w") as f:
            for g, b in banks.items():
                if b:
                    f.write(loaded_folders(b, g) + "\n")
        print(f"[estimators] model folders written to {path}")
    except Exception as exc:                                # noqa: BLE001
        print(f"[estimators] model list not written: {type(exc).__name__}: {exc}")
    return online


def _make_online(banks):
    return OnlineEstimator(None, ESTIMATE_DATA_DIR, OBJ_SURFACE_PAIR, M_GT, MU_GT,
                           start_mode=START_MODE, gripper_dir=GRIPPER_DIR,
                           session=SESSION, source="real", live=LIVE_PLOT, polar=POLAR,
                           intersection=INTERSECTION, hdr=INTERSECTION_HDR,
                           alpha=INTERSECTION_ALPHA, vel_note="raw: no noise added",
                           banks=banks, save_each_line=SAVE_EACH_LINE)


def _worker(q_in, q_ready, session):
    """The estimation process (ESTIMATE_PROCESS=worker): loads the models, then
    estimates / logs / plots every push it receives, at low CPU priority, while the
    main process only drives the robot. Ctrl-C is left to the main process: after
    it stops the robot, the worker still finishes the pushes already sent."""
    import signal
    global SESSION
    SESSION = session                     # the same session name as the main process
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        os.nice(ESTIMATE_NICE)
    except (AttributeError, OSError):
        pass
    try:
        online = make_online(load_banks())
    except BaseException as exc:          # noqa: BLE001  (SystemExit included)
        q_ready.put(f"{type(exc).__name__}: {exc}")
        return
    q_ready.put(("ready", online.out_dir))
    while True:
        result = q_in.get()
        if result is None:
            break
        try:
            online(result)
        except Exception as exc:          # noqa: BLE001
            print(f"[estimation] push {result.get('run_id')} failed: {type(exc).__name__}: {exc}")
    online.finish(hold=LIVE_PLOT_HOLD)


def main_inline():
    """Estimation in the robot process, after each push (the old way)."""
    online = make_online(load_banks())
    print(f"\nData root for this session: {ESTIMATE_DATA_DIR}")
    print(f"Estimates for this session: {online.out_dir}")
    try:
        run_random_poses(save_dir=ESTIMATE_DATA_DIR, on_saved=online)
    finally:
        online.finish(hold=LIVE_PLOT_HOLD)


def main_worker():
    """Estimation in a separate process: the robot process hands each saved push over
    (a few kB) and goes straight on; the robot connection never waits for torch,
    matplotlib or the polar / intersection figures."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")         # a fresh interpreter: no forked torch / CUDA state
    q_in, q_ready = ctx.Queue(), ctx.Queue()
    proc = ctx.Process(target=_worker, args=(q_in, q_ready, SESSION), name="estimation")
    proc.start()
    # Models load BEFORE the robot connects; a load error stops here.
    msg = q_ready.get()
    if not (isinstance(msg, tuple) and msg[0] == "ready"):
        proc.join()
        raise SystemExit(f"[estimation] the estimation process could not start: {msg}")
    print(f"\n[estimation] running in a separate process (pid {proc.pid}, nice +{ESTIMATE_NICE})")
    print(f"Data root for this session: {ESTIMATE_DATA_DIR}")
    print(f"Estimates for this session: {msg[1]}")

    def hand_over(result):
        q_in.put(result)

    try:
        run_random_poses(save_dir=ESTIMATE_DATA_DIR, on_saved=hand_over)
    finally:
        q_in.put(None)
        print("\n[estimation] robot done; waiting for the estimation process to finish "
              "the remaining pushes and the end-of-session figures ...")
        proc.join()


def main():
    if ESTIMATE_PROCESS == "worker":
        main_worker()
    else:
        main_inline()


if __name__ == "__main__":
    main()
