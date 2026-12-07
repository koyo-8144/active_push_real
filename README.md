# README — active_proppush (real Franka scripts)

## Folder: ~/panda-py/active_proppush
| File | Purpose |
|---|---|
| consts.py | Robot hostname/credentials, object & surface config (OBJ, SURFACE, M_GT, MU_GT, FIXED_Z, OBJ_SIZE), action settings |
| collect_multi_angle_data.py | Multi-angle push data collection; each angle pushed with gripper closed then opened; saves CSV/metadata/plots under data/<rand|manual>_multi_angle/... |
| move_to_home.py | Moves the arm to the neutral start pose and closes the gripper |
| get_pose.py | Prints the current end-effector pose and joint configuration q |
| utils.py | Entirely commented out (old move-to-XYZ helpers) |
| estimators.py | PhyPush Transformer for deployment. Holds `PhysicsTransformerEstimator` (copied unchanged from ~/phypush_mujoco/phypush/models.py) and `PhyPushEstimator`, which loads one training run (config.json + stats.npz + best_model.pth) and builds the input exactly as phypush's evaluate_real.py does: v_local_z raw, and the arm channels (manipulability, dir_manipulability, osim_lam, eff_mass) log-transformed if the run says so, then standardized with the run's stats.npz. `*_cond` variants use the window minimum. Default runs: the noise-trained set `checkpoints/data_cube_closed_gripper_multi_angle_mjx__noisy/<variant>/LATEST`. No noise is injected at deployment, because the real velocity already has it. `load_estimators()` loads the 7 velocity variants and skips any that fail; `estimate_all(bank, window)` runs them on one push. |
| collect_estimate.py | Same collection as collect_multi_angle_data.py (it calls that file's `run_random_poses`), plus a callback after each saved push. The callback runs every estimator on the push's 60-step inference window, prints the estimates vs ground truth, appends them to a CSV and redraws a figure push by push. Data goes to `data_estimate/` (not `data/`); the estimates go to `data_estimate/estimates/<pair>/estimates_<session>.{csv,png}`. At the end of each session it also draws polar charts of that session into `data_estimate/estimates/<pair>/polar_<session>/`. |
| plot_push_geometry.py | Checks that each real push angle matches the simulated push it is compared with. It draws one top-down panel per angle in the Franka base frame, showing the real commanded push start and travel (from `get_pose_from_actions`), the real recorded arm (FK of `q*_at_inf_start` from the saved metadata) and the sim arms (FK of `arm_q0..6` from the MJX CSV, at `sim angle = SIM_ANGLE_SIGN × real + SIM_ANGLE_OFFSET_DEG`). Both sides use the same FK, so if the angles match, the arms overlap. Each panel prints Δ push direction and Δ end-effector position. No robot needed. Output: `push_geometry/push_geometry_<pair>.{png,csv}`. |
| plot_estimate_polar.py | Polar charts of the online estimates in the design of panda_phypush2/plot_estimator_polar.py, whose drawing code is copied unchanged. One image per estimator (variant × gripper state); one panel per object-surface configuration; angle = push direction; radius = NRMSE % of the real range (REAL_M_RANGE / REAL_MU_RANGE from consts.py), mass and μ. It reads every `estimates_*.csv` under `data_estimate/estimates/`. Run by hand, it pools all sessions into `data_estimate/estimates/polar_<sessions>/`, with singles per configuration plus per-angle / top-N CSVs and a report. `collect_estimate.py` calls `make_polar()` for the current session. |

## How to run
The scripts use relative imports (`from .consts import ...`), so run them **as modules from the parent folder**:

```bash
cd ~/panda-py
python -m active_proppush.move_to_home
python -m active_proppush.get_pose
python -m active_proppush.collect_multi_angle_data
```

Output: `collect_multi_angle_data.py` saves to `DATA_DIR` = `~/panda-py/active_proppush/data/`
(anchored to the script's own folder via `__file__`), whichever folder you launch it from.

`python move_to_home.py` from inside the folder fails with
`ImportError: attempted relative import with no known parent package`.

Fallback (not used): change `from .consts import` to `from consts import` in every script,
then `cd ~/panda-py/active_proppush && python move_to_home.py` works.

## Related: previous real-robot folder ~/panda-py/panda_phypush2
Older PhyPush real-robot workspace: collection, sim-vs-real channel comparison
(compare_sim_real_channels.py, compare_noise_injected_channels.py, fit_vel_noise_model.py,
fit_inertia_scale.py), real-world evaluation (eval_random_multi_angle.py) and table/report
scripts. Those scripts are run directly from inside that folder and use absolute imports
(e.g. `from utils.move_to_xyz import ...`), unlike active_proppush.
If any are copied here, change those imports to `from .consts import ...` (constants now
live in consts.py) and run them with `python -m active_proppush.<script>`.

### Online estimation
```bash
cd ~/panda-py
# 1. Offline check first (no robot): loads every variant, then estimates saved pushes
python -m active_proppush.estimators
python -m active_proppush.estimators active_proppush/data/manual_multi_angle/gripper_closed/<pair>/csv/trial1_<stamp>_100steps.csv

# 2. Collect + estimate
python -m active_proppush.collect_estimate
PHYPUSH_VARIANTS="vel_only vel_eff_seq" python -m active_proppush.collect_estimate   # chosen variants
LIVE_PLOT=off python -m active_proppush.collect_estimate                             # PNG only, no window
POLAR=push python -m active_proppush.collect_estimate      # polar charts after every push too (a few s each)

# 3. Sim-vs-real push geometry per angle (no robot; reads consts.SIM_CSV)
python -m active_proppush.plot_push_geometry

# 4. Polar charts over saved sessions (no robot)
python -m active_proppush.plot_estimate_polar                          # all sessions pooled -> estimates/polar_all/
SESSIONS=latest python -m active_proppush.plot_estimate_polar          # newest session per configuration
SESSIONS="20261207-151059" GRIPPER=closed VARIANTS="vel_only vel_manip_seq" python -m active_proppush.plot_estimate_polar
```
Settings in consts.py:
| Setting | Meaning |
|---|---|
| PHYPUSH_VARIANTS | variants loaded by estimators.py / collect_estimate.py (the env var of the same name overrides it) |
| GRIPPER_MODE | "closed" / "opened" / "both": gripper states pushed per angle by collect_multi_angle_data.py and collect_estimate.py, and drawn by plot_estimate_polar.py |
| SIM_CSV | MJX training CSV used by plot_push_geometry.py |
| SIM_ANGLE_SIGN, SIM_ANGLE_OFFSET_DEG | sim angle = sign × real angle + offset (default −1, 0, as in compare_sim_real_channels.py) |

Environment variables:
| Variable | Default | Meaning |
|---|---|---|
| PHYPUSH_CKPT_ROOT | ~/phypush_mujoco/phypush/results/checkpoints/data_cube_closed_gripper_multi_angle_mjx__noisy | folder with one subfolder per variant |
| PHYPUSH_VARIANTS | consts.PHYPUSH_VARIANTS | space-separated list, overrides consts for one run |
| PHYPUSH_WEIGHTS | best | best / last / epoch1000 / a path |
| ESTIMATE_DATA_DIR | active_proppush/data_estimate | where collect_estimate.py saves pushes and estimates |
| LIVE_PLOT | auto | live figure window: auto (if a display exists) / on / off |
| LIVE_PLOT_HOLD | on | keep the window open at the end until it is closed |
| POLAR | end | collect_estimate.py polar charts: end (once per session) / push (after every push) / off |
| SESSIONS | all | plot_estimate_polar.py: all / latest / space-separated session ids |
| GRIPPER, VARIANTS, DOMAINS | consts.GRIPPER_MODE / all / all | plot_estimate_polar.py filters |
| SINGLES, LABELS, RSCALE, RMAX_CLIP, NCOLS, TOP_N, STYLE, DPI, REPORT | as in plot_estimator_polar.py | drawing options |

Requirements in panda_env: torch (the scripts import it) and pandas (for the offline check).

Changes to collect_multi_angle_data.py for this (it behaves as before when run on its own):
- `process_and_save_data` returns a dict, including the 60-step window, instead of `True`.
- `run_push_trial` and `run_random_poses` take optional `save_dir` and `on_saved`.

## Session log
- 2026-12-07: diagnosed relative-import error; chose to run scripts as modules from ~/panda-py (python -m active_proppush.<script>). Renamed MY_README.md -> README.md. Collector output anchored to active_proppush/data via DATA_DIR.
- 2026-12-07: added estimators.py and collect_estimate.py (online PhyPush estimation); collector gained save_dir / on_saved hooks and returns the push window.
- 2026-12-07: added plot_estimate_polar.py (polar charts of online estimates); collect_estimate.py draws them per session (POLAR=end|push|off).
- 2026-12-07: consts.py gained PHYPUSH_VARIANTS, GRIPPER_MODE, SIM_CSV, SIM_ANGLE_SIGN/OFFSET; added plot_push_geometry.py (sim vs real arm pose per angle).# active_push_real
