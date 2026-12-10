# active_pushing/ — when to stop pushing, and does choosing the angle help? (real data only)

Task spec: `claude/SESSION_HANDOFF_active_pushing.md` (project docs).
Inputs: the per-push estimate files `real_detailed_<variant>_from_data_cube_closed_gripper_multi_angle_mjx__noisy_<backend>.csv`
in `phypush/results/real_eval/manual_multi_angle/gripper_closed/`, for
`vel_only`, `vel_manip_cond`, `vel_dirmanip_cond` × `transformer` (PhyPush) / `diffusion` (ProPPush).
No simulation and no model inference: everything here works on the saved estimates.

## Run commands

```bash
cd ~/mujoco_playground_ap/active_pushing
source ../.venv/bin/activate          # torch is not needed; numpy/pandas/scipy/matplotlib are

python decompose_error.py             # step 1: bias vs scatter            -> results/decompose/
python replay_sessions.py             # step 2: replayed push sessions     -> results/replay/
python proppush_fusion.py             # step 3: ProPPush interval fusion   -> results/fusion/
python summary.py                     # step 4: one table + figure         -> results/summary/
python bias_band.py                   # step 6: is the bias-aware band honest? -> results/bias_band/ (~20 s)
python bias_band.py --split 5/4       # same, other calibration/test split sizes; --split none skips the splits
python stopping_sequences.py          # step 5: push-by-push stopping demo -> results/sequences/  (about 4 min per model)
#   python stopping_sequences.py --variant vel_manip_cond --backend transformer      # one model only
#   python stopping_sequences.py --config cube0.922-rubber_0.4334 --nseq 10          # chosen configurations
#   python stopping_sequences.py --tau-m 0.1 --tau-mu 0.15 --n0 3                     # own tau per quantity
#   python stopping_sequences.py --no-figures                                         # csv + report only (seconds)

# options shared by all scripts
#   --detail-dir DIR   folder with the real_detailed_*.csv files (default: ../phypush/results/real_eval/...)
#   --out DIR          results root (default: ./results)
# replay_sessions.py:  --R 200 (random orders per config)  --nboot 1000  --taus 0.05 0.1 0.15 0.2  --n0 3
# proppush_fusion.py:  --npz PATH  use the cached ProPPush samples (posterior_samples_n100.npz) instead of
#                      the CSV interval columns; the script prints the npz keys and stops if it cannot
#                      find a (push, sample, 2) array plus push identifiers.
```

## Files

| file | purpose |
|---|---|
| `ap_common.py` | Shared code. Paths; the input folder is found relative to this file (`../phypush/results/real_eval/manual_multi_angle/gripper_closed/`), so the repo root name (`mujoco_playground_ap`) does not matter; `load_detail(variant, backend)` → tidy frame with log estimates and log errors for mass `m`, friction `mu` and friction force `F = m·μ`; bad-push exclusion (`cube0.599-rubber_0.4334` at −126°); object/config parsing from the config name; bootstrap over whole objects; Spearman with object-bootstrap CI; text box for figures. Imports `../phypush/configs.py` only for `G` and the real-object ranges (`REAL_M_RANGE` 1.769 kg, `REAL_MU_RANGE` 0.2754, `REAL_FRIC_RANGE` 8.09 N); `nrmse_pct(q, log_est, log_true)` = 100·\|est − true\| / range, the same per-push "NRMSE" as `phypush/make_real_tables.py` (NRMSE_MODE=range). Does not import `latent_analysis/la_common.py`. |
| `decompose_error.py` | Handoff §3.1. For every variant × backend × quantity: √MSE, bias RMS `B`, scatter RMS `S`, share `B²/MSE`, plus a small-sample–corrected bias `B_adj² = B² − mean(σ_o²)/K` (the per-config mean still carries σ²/K of scatter). Per-config `b_o`, `σ_o`; per-angle `σ_a`, `β_a` with object-bootstrap CIs, and per-angle mean \|% error\| vs the true value (`mape`, `mpe` in `per_angle.csv`); `nrmse` column = make_real_tables NRMSE per angle; `angle_offsets.png` circles the best (green) and worst (red) angle by NRMSE and prints it; `report.txt` lists best/worst by NRMSE and by relative %. Writes `decompose_summary.csv`, `per_config.csv`, `per_angle.csv`, `report.txt`, `decompose.png`, `angle_offsets.png`. **Per configuration:** `per_config.csv` also has `nrmse_push_mean` (make_real_tables NRMSE over all pushes = `NRMSE_TOP_ONLY=0`), `nrmse_push_best` (= its Top-1 cell; needs the truth), `nrmse_avg_all` (estimate averaged over all pushes = bias floor), `bias_pct`; `per_config/<variant>_<backend>.png` = every push's signed % error per configuration with the all-push average. |
| `replay_sessions.py` | Handoff §3.2–3.5. Replays R random push orders per config (same orders for every policy). Policies: `random`; `lowscatter` (angles in order of training-object scatter σ_a, weighted mean w=1/σ_a²); `anglebias` (subtract training-object angle offset β_a); `masscorr` (mass only: log-space correction ln m = a + b ln m̂ + c ln μ̂ fitted on the other 8 objects, then averaged); `accfirst` (handoff 3.4 policy 4: angles in order of accuracy against the truth on the other 8 objects, r_a² = mean e², plain mean) and `accfirst_x` (r_a from other objects AND other surfaces). Policy 5 `topk`/`topk_x`: only the k most accurate angles, k chosen on the training objects; compared with all pushes and with random order at the same k → `topk.csv`, `topk_summary.csv`, a section in each `report.txt` and in `summary_report.txt`. All fits are leave-one-object-out. Takes about 3.5 min. Stopping: SE rule with finite-population factor (as in the handoff), the same rule without it (what a robot would use for new pushes), and joint (m, μ) rules "both precise" and "ellipse". Metrics: error curve E(n) vs floor B (each random-order point labelled with the make_real_tables NRMSE of the averaged estimate, column `nrmse_pct` in curves.csv; relative error 100·\|est/true − 1\| in `pct_abs`), E[n*], E*, coverage of ±2·SE, ρ(SE*, \|ē*\|), variant disagreement ρ(D_o, \|b_o\|). Writes `results/replay/<variant>_<backend>/` (curves.csv, stopping.csv, report.txt, figures) and `results/replay/disagreement.csv`. **Per configuration:** `per_config_curves.csv` (E, NRMSE, rel% after n pushes, 10–90 % over orders, every policy), `per_config_stopping.csv` (n*, error and coverage at the stop, every tau/rule), `per_config_report.txt`, `per_config_{m,mu,F}.png` (9 objects × 3 surfaces grid); all runs together in `results/replay/per_config_*_all.csv`.  |
| `proppush_fusion.py` | Handoff §3.3 ProPPush version and metric 4. Combines per-push ProPPush spreads as independent Gaussians in log space (precision-weighted). CSV mode: diagonal only (no m–μ covariance in the CSV), per-push log-sd from the delta method `sd/est`. Reports coverage of the fused 95 % interval vs n, the ratio S²/mean(per-push variance), and coverage when the fused variance is inflated by the bias floor B² measured on the other 8 objects. |
| `stopping_sequences.py` | Offline stopping-rule demo. For every configuration, N (default 10) random orders of its real pushes (each angle once; the same seeded orders as `replay_sessions.py`). After each push: NRMSE of the running estimate and of the single push, the single-push estimates with the truth, the running mean (log-space average) with ±2·SE and ±2·√(SE² + B_other²) bands (B_other = bias floor on the other 8 objects), the scatter s_n and the plain SE_n = s_n/√n with the τ line. Mass and μ stop separately (first n ≥ n0 with SE ≤ τ, else all pushes); the session ends when both have stopped and both keep updating until then. Writes `results/sequences/<variant>_<backend>/<config>/seq01..seqNN.png` (5 rows × mass/μ), `<config>/overview.png` (all sequences overlaid), `sequences.csv` (every push), `stops.csv` (one row per sequence: stop push, value and NRMSE at the session end, whether each band contains the truth), `report.txt`. |
| `bias_band.py` | Analysis of the bias-aware band estimate ± 2·√(SE² + B²) at the session end (same 200 orders, plain SE, both quantities stop; m, μ, m·μ). B_obj = bias floor on the other 8 objects; B_new = other objects AND other surfaces (a new material). Per run (`results/bias_band/<variant>_<backend>/`): `1_allowance_vs_bias.png` (each configuration's all-push bias against its ±2·B_obj), `2_coverage_per_config.png` (truth inside ±2·SE / bias-aware / new-surface band, per configuration), `3_coverage_vs_pushes.png` (coverage after n pushes, CI over objects), `4_coverage_vs_width.png` (coverage as the multiplier z grows, against band width), `per_config.csv`, `5_calibration_splits.png` + `calibration_splits.csv` (every split of the 9 objects into calibration and test objects, default 6/3 = 84 splits: B is learnt on the calibration objects only and coverage is scored on the test objects only; all surfaces of an object stay on one side). Across runs: `summary.png` (coverage bars plus the equations (1)–(7) behind them: error, session, stop rule, bands, measured coverage, the normal-model 95.4 % claim, width), `summary.csv`, `report.txt`, `per_config_all.csv`, `splits_summary.png` (box per run and band over the splits), `splits_report.txt`, `splits_all.csv`. |
| `summary.py` | Collects decompose + replay + fusion into `results/summary/summary.csv`, `summary.png`, `summary_report.txt`. **Per configuration:** `per_config_summary.csv`, `per_config_report.txt` (NRMSE after 1 push / 3 / all, Top-1, bias, n*, coverage; mean of the 6 runs) and `per_config_floor.png` (heatmap configuration × run of the all-push NRMSE). |

## Notes / caveats

- 9 independent objects only; every CI is a bootstrap over whole objects. Per-configuration results have no CI (one object-surface pair each); their spread is over push orders only, and anything fitted is still fitted on the other 8 objects.
- Each angle is pushed once per config, so n ≤ 10 and orders are without replacement.
- ProPPush CSV columns (confirmed in `proppush/evaluate_real_diffusion.py`): `m_est`/`mu_est` = trimmed mean of the middle 95 % of 100 samples; `m_lo/m_hi` = 2.5th/97.5th percentiles (95 % interval); `m_std` = sample sd. The samples live in linear (kg, μ) space, so `s_m = m_std/m_est` in `ap_common.py` is a first-order log-space sd.
- In the ProPPush CSV, `m_tf`/`mu_tf` equal the PhyPush (`transformer`) estimates exactly.

## Simulation counterpart of the robot's online estimation (`collect_estimate_sim.py`)

Pushes the cube at the robot's 10 angles in MJX, cuts the same 60-step window, runs the same PhyPush estimators
and writes the same CSV / push-by-push PNG / polar charts as the robot's `collect_estimate.py` (`source = sim`).

Layout (no package folder, no `__init__.py`):

```
~/mujoco_playground_ap/active_pushing/
    collect_estimate_sim.py
    consts.py  estimators.py  online_estimation.py  plot_estimate_polar.py   (copied from the robot, UNCHANGED;
                                                                             or keep them elsewhere: --shared-dir)
~/mujoco_playground_ap/data_collection/phypush_mjx.py, phypush_mujoco.py      (simulator, --sim-dir)
~/mujoco_playground_ap/phypush/vel_noise_model.json                           (sigma_inject, --noise-model)
```

The shared files import each other with relative imports (`from .consts import ...`). The script registers a
package named `active_proppush` (the robot's folder name) pointing at `--shared-dir` before importing them, so
those imports work without a package folder and without editing the files.

Commands (from `~/mujoco_playground_ap/active_pushing`):

```bash
# needs jax + mujoco (uv project env) plus torch and pandas:
uv run --with torch --with pandas python collect_estimate_sim.py --api-check   # simulator API; stops
export PHYPUSH_CKPT_ROOT=~/mujoco_playground_ap/phypush/results/checkpoints/data_cube_closed_gripper_multi_angle_mjx__noisy
python collect_estimate_sim.py                    # consts.py's configuration (OBJ must be "cube")
python collect_estimate_sim.py --configs cube0.922-woodsmooth_0.3421 cube1.98-rubber_0.4334 --repeats 5
python collect_estimate_sim.py --vel-noise off    # clean sim velocity
python collect_estimate_sim.py --polar-only       # polar charts over all saved sim sessions (--sessions latest | ids)

# the real online sessions' cube configurations (placon cannot be simulated)
export PHYPUSH_CKPT_ROOT=$HOME/mujoco_playground_ap/phypush/results/checkpoints/data_cube_closed_gripper_multi_angle_mjx__noisy
SIM="uv run --with torch --with pandas python collect_estimate_sim.py"
for c in cube0.387-woodrough_0.255 cube0.387-woodsmooth_0.3421; do
  LIVE_PLOT=off $SIM --configs $c --angles all     --repeats 2 --tag allangles
  LIVE_PLOT=off $SIM --configs $c --angles only108 --tag only108
  LIVE_PLOT=off $SIM --configs $c --angles only54  --tag only54
done
LIVE_PLOT=off $SIM --configs cube0.387-woodrough_0.255 --obj-x 0.4 --repeats 2 --tag allangles_objposx04

# with videos (one mp4 per push)
SIMV="uv run --with torch --with pandas --with imageio --with imageio-ffmpeg python collect_estimate_sim.py"
LIVE_PLOT=off $SIMV --configs cube0.387-woodrough_0.255 --video push
```

| Option | Meaning |
|---|---|
| `--configs` | cube configurations, e.g. `cube0.922-rubber_0.4334` (default: `consts.py`); non-cube refused |
| `--angles` | `all` (default), `only54`, `only108` (the robot's `_MAG` sets: 5 pushes at -angle, then 5 at +angle), or a0 magnitudes `0.3,0.6` |
| `--tag` | output-folder suffix like the real sessions: `--tag only108` -> `estimates/cube0.387-woodrough_0.255_only108/` (also written as the pair name in the CSV) |
| `--obj-x X` | cube centre x in m (default 0.30, the robot's OBJ_POS); the real `*_objposx04` sessions used 0.4. Sets `phypush_mujoco.CUBE_XY` in memory before the simulator is built (file not edited) |
| `--video off/push/session` | replay the pushes in MuJoCo (scene camera `overview`) and save `videos_<session>/trialNN_<angle>.mp4` or `session.mp4`; green bar = the 60 steps the estimators see; only the 3 s push phase is logged by MJX. Needs `--with imageio --with imageio-ffmpeg` |
| `--video-every N`, `--video-size WxH` | render every Nth 10 ms step (default 2 = 50 fps, real time); frame size (default 640x480) |
| `--repeats N`, `--noise-seed S` | N sessions per configuration with noise seeds S..S+N-1 |
| `--vel-noise on/off` | inject `sigma_inject` into the sim velocity (default on, matches the noisy real input) |
| `--sim-dir` | folder with `phypush_mjx.py` (default `~/mujoco_playground_ap/data_collection`) |
| `--shared-dir` | folder with the 4 shared files (default: the script's folder, `active_pushing/`) |
| `--menagerie` | mujoco_menagerie folder (default: the training settings' path if it still exists, else the same path under `mujoco_playground_ap`, else PushConfig's default) |
| `--settings '<glob>'` | training collection's `*.settings_*.json` (default: `<sim-dir>/collected_data/...` or `~/mujoco_playground_ap/collected_data/...`); stops if they disagree |
| `--torch-device` | PhyPush models' device (default `cpu`, leaves the GPU to JAX) |
| `--api-check` / `--polar-only` | see above |

Environment as on the robot: `LIVE_PLOT`, `LIVE_PLOT_HOLD`, `POLAR`, `PHYPUSH_CKPT_ROOT`, `ESTIMATOR_VARIANTS`,
`ESTIMATE_DATA_DIR` (default `active_pushing/data_estimate_sim`).

Outputs in `data_estimate_sim/estimates/<pair>/`: `estimates_<session>.csv`, `estimates_<session>.png`,
`polar_<session>/` (shared code) and `postures_<session>.csv` (IK joint angles per angle, if the sim reports `q_ik`).
Sessions are named `<time>-sim-s<seed>`. Per session the console prints the checks: window = 60 values and starts where
the real collector's rule puts it, and the largest |z| of the arm inputs per variant (should be <= 3 in simulation).

Assumptions to confirm with `--api-check` (written without the simulator files): `MjxPush.run(masses, mus, thetas)`
takes degrees; `to_results` returns one dict per push in input order with full-push arrays of the six window columns;
`noise_source` is given the noise-model path; `summarize_window(res)["inf_sl"]` is the window. Not done yet: `--real-layout` (`P.write_push`) and the written-CSV window-equality check. Tested only with stand-in simulator and
estimator modules.

## Contact-start pushing and the contact-mode models (2026-12-09)

`consts.START_MODE` switches the robot between the two kinds of push and, with it, the
models that are loaded. Everything else (angles, gripper, metadata, plots) is unchanged.

| | `"approach"` (as before) | `"contact"` |
|---|---|---|
| push | from the pushset, 12 cm off the object, 3 s, through the impact | after the set phase the robot stays where it is; you place the object against the closed gripper by hand (Enter, or `CONTACT_WAIT` s); `CONTACT_SETTLE` later it pushes from rest for `CONTACT_PUSH_DURATION`, then backs off `CONTACT_RETREAT` |
| 60-step window | 3 steps before the impact peak + 57 | push steps 1..60 (`CONTACT_WINDOW_OFFSET = 1`, see below) |
| data folder | `data/<manual\|rand>_multi_angle/...` | `data/<manual\|rand>_multi_angle_contact/...`, metadata `START_MODE=contact`, `CONTACT_SETUP=manual` |
| online estimates | `data_estimate/estimates/gripper_<GRIPPER_MODE>/<pair>/` | `data_estimate_contact/estimates/gripper_<GRIPPER_MODE>/<pair>/` |
| models | `MODEL_TAG["approach"]` | `MODEL_TAG["contact"]` = `..._imp10_pads_contact__noisy` |

The estimates folder follows `consts.GRIPPER_MODE`: `gripper_closed/`, `gripper_opened/`, or
`gripper_both/` for sessions that push with both states (their CSV and figure hold both).
`plot_estimate_polar.py` reads `estimates/gripper_<GRIPPER>/` (`GRIPPER` env, default
`GRIPPER_MODE`; `ESTIMATE_ROOT=...` for any other folder).

Settings in `consts.py`: `START_MODE`, `CONTACT_WAIT` (`"enter"`, or seconds),
`CONTACT_SETTLE` (1 s after Enter), `CONTACT_PUSH_DURATION` (1.2 s),
`CONTACT_WINDOW_OFFSET` (1), `PHYPUSH_REPO` (default `~/phypush_mujoco`), `MODEL_TAG`,
`CONTACT_RETREAT` / `_SPEED` / `_DELAY` (back-off after the push; 0 = off),
`ESTIMATOR_VARIANTS`, `ESTIMATOR_BACKENDS` (`both` | `phypush` | `proppush`),
`PROPPUSH_CKPT` (`last`), `PROPPUSH_N_Z` (100).

- **Window offset 1.** The real logger stores the state read *before* each 10 ms command;
  the simulator logs the state *after* the step. Real push step k+1 is therefore simulated
  step k, and the real window starts at push step 1 to match the simulated window
  (offset 0). Check it on the first real contact pushes.
- **Models.** `consts.ESTIMATOR_VARIANTS` (or the `ESTIMATOR_VARIANTS` env var) chooses
  the variants; each is loaded as PhyPush (`<variant>`) and / or ProPPush Diffusion on the
  same variant: `ESTIMATOR_BACKENDS = "both"` (default, pairs), `"phypush"` or `"proppush"`
  (env `ESTIMATOR_BACKENDS=...` for one run); ProPPush keys are `<variant>_diffusion`.
  `estimators.py` refuses any run whose `config.json` says another
  start mode. ProPPush (`diffusion_estimators.py`, self-contained like `estimators.py`): the
  frozen PhyPush Transformer of that run (found by name under the PhyPush root when its
  training-computer path does not exist here), EMA weights of `ckpt.pth`, 100 samples × 1000
  reverse steps, point estimate = trimmed mean, plus the 95 % interval
  (`m_lo/m_hi/mu_lo/mu_hi`) and the Transformer's own estimate (`m_tf/mu_tf`).
- **No noise at deployment.** Both feed the measured `v_local_z` as it is; the velocity
  noise was only part of training.
- `collect_estimate.py` prints and saves both halves of each pair; in the figure a pair
  shares its colour (PhyPush circles, ProPPush squares with the interval bar).
  `plot_estimate_polar.py` labels the ProPPush ones "ProPPush (...)".

- **ProPPush joint distributions and their intersection** (`estimate_intersection.py`, new).
  `collect_estimate.py` keeps the 100 diffusion samples of every ProPPush push and, after
  every push, writes per variant and gripper state
  `estimates/gripper_<mode>/<pair>/intersection_<session>/<variant>_diffusion_gripper_<state>_{log,linear}.png`:
  each push angle's 90 % (mass, μ) region (coloured, the legend says per angle whether it
  holds the truth), the intersection of all of them (red, hatched), the product of the
  densities and its 90 % region (grey / blue dashed), the ground truth (star) and the mass
  and μ range over the intersection (green box, also printed). The density and drawing
  code is `panda_phypush2/multipush_gain.py`'s, copied unchanged. The samples are also saved
  as `estimates_<session>_samples.npz` in multipush_gain.py's layout, so
  `python ../panda_phypush2/multipush_gain.py <that npz>` runs on a session too.
  Env: `INTERSECTION=push|end|off` (default push), `INTERSECTION_HDR` (0.90),
  `INTERSECTION_ALPHA` (1.0, tempering of the product), `GRID_PCT`, `GRID_CAP` (as in
  multipush_gain.py).

```bash
cd ~/panda-py
# 0. models load and read the right columns (no robot)
python -m active_proppush.estimators
# 1. contact pushes with online PhyPush + ProPPush estimates
#    (consts.py: START_MODE = "contact", OBJ / M_GT / SURFACE of the object)
python -m active_proppush.collect_estimate
ESTIMATOR_BACKENDS=phypush python -m active_proppush.collect_estimate    # PhyPush only
ESTIMATOR_BACKENDS=proppush python -m active_proppush.collect_estimate   # ProPPush only
#    plain collection, no estimates
python -m active_proppush.collect_multi_angle_data
# 2. estimates from saved contact pushes (no robot)
python -m active_proppush.estimators active_proppush/data/manual_multi_angle_contact/gripper_closed/<pair>/csv/trial1_*_100steps.csv
```

Not run on the robot or with torch yet (tested here with stand-in robot modules).

### Lost robot connection (`libfranka: UDP receive: Timeout`)

The PC stopped receiving the robot's state packets. It is a communication failure, not
an estimation error. Most often seen at the first motion after the estimation work
between pushes, which grows during a session (ProPPush sampling + figures over all
pushes so far). What the code now does:
- `estimators.py` caps PyTorch at `TORCH_THREADS` (default 2) CPU threads, so it does not
  take every core from libfranka's communication;
- `collect_estimate.py` prints `[time] estimation X s, everything after the push Y s`;
- `collect_multi_angle_data.py` reconnects and repeats the trial once
  (`CONNECTION_RETRIES`, `CONNECTION_WAIT`) instead of ending the session.
If it keeps happening: `INTERSECTION=end` (figures once at the end), `POLAR=end`, a
dedicated network link to the robot, and a real-time kernel.