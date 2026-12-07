"""
Real-Franka push collection WITH online PhyPush estimation.

Collects exactly as collect_multi_angle_data.py does. It calls that script's own
run_random_poses(), so the motions, the recorded channels, the impact detection,
the windows, the CSVs, the metadata and the verification plots are the same
code, not a copy. The difference is a callback after every saved push, which:

  1. feeds the push's 60-step inference window to every loaded PhyPush
     Transformer variant (estimators.py),
  2. prints the estimates against the ground truth from consts.py,
  3. appends them to  data_estimate/estimates/<pair>/estimates_<session>.csv,
  4. redraws  data_estimate/estimates/<pair>/estimates_<session>.png  (and a live
     window when a display is available) with the estimates push by push,
  5. at the end of the session (POLAR=end) or after every push (POLAR=push),
     draws polar charts of the session in plot_estimator_polar.py's design into
     data_estimate/estimates/<pair>/polar_<session>/ (plot_estimate_polar.py).

The callback runs after the push, while the robot is stationary, so it never
delays the 100 Hz control loop. If it fails, the error is printed and the
collection carries on; the push data is already on disk by then.

Run from ~/panda-py:
    python -m active_proppush.collect_estimate
    PHYPUSH_VARIANTS="vel_only vel_eff_seq" python -m active_proppush.collect_estimate
    LIVE_PLOT=off python -m active_proppush.collect_estimate      # file only

Data goes to active_proppush/data_estimate/ by default, so these runs do not mix
with the dataset that collect_multi_angle_data.py writes to data/. Set
ESTIMATE_DATA_DIR to change it (e.g. to the data/ folder, to pool them).
"""

import csv
import os
import time

import numpy as np
import matplotlib.pyplot as plt

from .collect_multi_angle_data import run_random_poses
from .consts import OBJ_SURFACE_PAIR, M_GT, MU_GT
from .estimators import load_estimators, estimate_all, DEFAULT_CKPT_ROOT, DEFAULT_WEIGHTS
from .plot_estimate_polar import make_polar

HERE = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# CONFIGURATION
# =============================================================================
ESTIMATE_DATA_DIR = os.path.expanduser(
    os.environ.get("ESTIMATE_DATA_DIR", os.path.join(HERE, "data_estimate")))

# Live figure window: "auto" = only when a display is available, "on", "off".
# The PNG is written after every push in every mode.
LIVE_PLOT = os.environ.get("LIVE_PLOT", "auto").lower()
# Keep the live window open at the end until it is closed by hand.
LIVE_PLOT_HOLD = os.environ.get("LIVE_PLOT_HOLD", "on").lower() != "off"

# Polar charts (plot_estimate_polar.py, the plot_estimator_polar.py design) of
# this session, written to data_estimate/estimates/<pair>/polar_<session>/.
#   "end"   once, when the session finishes (default)
#   "push"  after every push as well -- about a dozen images per push, so it
#           adds a few seconds between pushes
#   "off"   never; run plot_estimate_polar.py by hand instead
POLAR = os.environ.get("POLAR", "end").lower()

SESSION = time.strftime("%Y%m%d-%H%M%S")


def session_polar(verbose):
    """This session's polar charts. Never raises: a plotting failure must not
    take the collection down."""
    out = os.path.join(ESTIMATE_DATA_DIR, "estimates", OBJ_SURFACE_PAIR,
                       f"polar_{SESSION}")
    try:
        paths = make_polar(root=os.path.join(ESTIMATE_DATA_DIR, "estimates"),
                           out_dir=out, sessions=[SESSION], verbose=verbose)
        if not verbose:
            print(f"  -> {out}{os.sep}  ({len(paths)} polar image(s))")
    except (Exception, SystemExit) as exc:                  # noqa: BLE001
        print(f"  [polar] skipped: {type(exc).__name__}: {exc}")


def _live_enabled():
    if LIVE_PLOT == "off":
        return False
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    interactive = plt.get_backend().lower() not in ("agg", "pdf", "svg", "ps",
                                                    "cairo", "template")
    if LIVE_PLOT == "on" and not (has_display and interactive):
        print(f"[live plot] LIVE_PLOT=on but no display / interactive backend "
              f"({plt.get_backend()}); writing the PNG only.")
    return has_display and interactive


# =============================================================================
# SEQUENTIAL FIGURE
# =============================================================================
class EstimatePlot:
    """Estimates push by push, one line per variant, ground truth dashed.

    (a) mass estimate per push      (b) mu estimate per push
    (c) the velocity window each estimate was made from; the latest is bold.
    Filled markers: gripper closed. Hollow: gripper opened (the noisy runs were
    trained on closed-gripper simulation, so opened pushes are off-distribution).
    """

    def __init__(self, variants, live):
        self.variants = list(variants)
        self.live = live
        self.pushes = []            # dicts: idx, label, closed, vel, est{variant: (m, mu)}
        cmap = plt.get_cmap("tab10")
        self.color = {v: cmap(k % 10) for k, v in enumerate(self.variants)}
        self.fig = plt.figure(figsize=(13, 11))
        gs = self.fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 0.85], hspace=0.42)
        self.ax_m = self.fig.add_subplot(gs[0])
        self.ax_mu = self.fig.add_subplot(gs[1], sharex=self.ax_m)
        self.ax_v = self.fig.add_subplot(gs[2])
        if self.live:
            plt.show(block=False)

    def add(self, result, estimates):
        est = {v: (r["m_est"], r["mu_est"]) for v, r in estimates.items()
               if "error" not in r}
        k = len(self.pushes) + 1
        self.pushes.append(dict(
            idx=k, closed=result["gripper_closed"],
            label=f"{k}\nT{result['run_id']}{'C' if result['gripper_closed'] else 'O'}\n"
                  f"{result['push_angle_deg']:+.0f}°",
            vel=np.asarray(result["window"]["v_local_z"], float), est=est))

    def draw(self, path):
        P = self.pushes
        x = np.array([p["idx"] for p in P])
        for ax, j, name, gt, unit in ((self.ax_m, 0, "mass", M_GT, " [kg]"),
                                      (self.ax_mu, 1, r"$\mu$", MU_GT, "")):
            ax.clear()
            ax.axhline(gt, color="k", ls="--", lw=1.6, label=f"ground truth {gt:g}")
            for v in self.variants:
                y = np.array([p["est"][v][j] if v in p["est"] else np.nan for p in P])
                if not np.isfinite(y).any():
                    continue
                ax.plot(x, y, "-", color=self.color[v], lw=1.2, alpha=0.6)
                closed = np.array([p["closed"] for p in P])
                ax.plot(x[closed], y[closed], "o", color=self.color[v], ms=7,
                        label=f"{v}  latest {y[-1]:.3f}" if np.isfinite(y[-1]) else v)
                ax.plot(x[~closed], y[~closed], "o", mfc="none", mec=self.color[v],
                        mew=1.6, ms=7)
            ax.set_ylabel(f"estimated {name}{unit}")
            ax.grid(alpha=0.3)
            ax.set_xticks(x)
            ax.set_xticklabels([p["label"] for p in P], fontsize=7)
            ax.set_xlim(0.5, max(len(P), 1) + 0.5)
        self.ax_m.set_title("(a) mass estimate per push   "
                            "(filled = gripper closed, hollow = gripper opened)",
                            loc="left")
        self.ax_mu.set_title(r"(b) $\mu$ estimate per push", loc="left")
        self.ax_m.legend(fontsize=7, ncol=1, loc="upper left",
                         bbox_to_anchor=(1.005, 1.0), borderaxespad=0)

        ax = self.ax_v
        ax.clear()
        for p in P[:-1]:
            ax.plot(p["vel"], color="0.6", lw=0.8, alpha=0.5)
        if P:
            ax.plot(P[-1]["vel"], color="tab:red", lw=2.0,
                    label=f"latest push ({P[-1]['label'].replace(chr(10), ' ')})")
            ax.plot([], [], color="0.6", label="earlier pushes")
            ax.legend(fontsize=8, loc="best")
        ax.set_xlabel("timestep in the 60-step inference window (10 ms)")
        ax.set_ylabel("v_local_z [m/s]")
        ax.set_title("(c) the velocity window each estimate was made from "
                     "(raw: no noise added)", loc="left")
        ax.grid(alpha=0.3)

        self.fig.suptitle(f"PhyPush online estimates  --  {OBJ_SURFACE_PAIR}   "
                          f"(m {M_GT:g} kg, $\\mu$ {MU_GT:g})   --   "
                          f"{len(P)} push(es), session {SESSION}",
                          fontsize=12, fontweight="bold")
        self.fig.subplots_adjust(left=0.07, right=0.78, top=0.93, bottom=0.06)
        self.fig.savefig(path, dpi=110)
        if self.live:
            plt.figure(self.fig.number)       # pause() redraws the CURRENT figure
            self.fig.canvas.draw_idle()
            plt.pause(0.05)


# =============================================================================
# THE CALLBACK
# =============================================================================
class OnlineEstimator:
    """on_saved callback for run_random_poses: estimate, log, plot."""

    CSV_FIELDS = ["session", "push_index", "trial", "timestamp", "gripper_closed",
                  "action_0", "push_angle_deg", "obj_surface_pair", "m_gt", "mu_gt",
                  "variant", "m_est", "mu_est", "abs_mass_err", "abs_mu_err",
                  "z_arm", "z_warn", "error", "checkpoint", "data_csv"]

    def __init__(self, bank):
        self.bank = bank
        self.plot = EstimatePlot(bank.keys(), live=_live_enabled())
        self.rows = []
        self.n = 0

    def __call__(self, result):
        self.n += 1
        ests = estimate_all(self.bank, result["window"])
        # One place per session for BOTH gripper states: the push data itself goes
        # to .../gripper_closed/ and .../gripper_opened/, but a session's estimates
        # are one sequence and belong in one CSV and one figure.
        out_dir = os.path.join(ESTIMATE_DATA_DIR, "estimates", OBJ_SURFACE_PAIR)
        os.makedirs(out_dir, exist_ok=True)

        print(f"\n--- PhyPush estimates, push {self.n} (trial {result['run_id']}, "
              f"{'closed' if result['gripper_closed'] else 'opened'}, "
              f"{result['push_angle_deg']:+.1f} deg) ---")
        print(f"  {'variant':<20}{'m_est':>9}{'|err|':>8}{'mu_est':>9}{'|err|':>8}"
              f"   arm input z")
        print(f"  {'ground truth':<20}{M_GT:>9.3f}{'':>8}{MU_GT:>9.4f}")
        new_rows = []
        for v, r in ests.items():
            row = dict(session=SESSION, push_index=self.n, trial=result["run_id"],
                       timestamp=result["timestamp"],
                       gripper_closed=int(result["gripper_closed"]),
                       action_0=result["action_0"],
                       push_angle_deg=round(result["push_angle_deg"], 4),
                       obj_surface_pair=OBJ_SURFACE_PAIR, m_gt=M_GT, mu_gt=MU_GT,
                       variant=v, checkpoint=self.bank[v].weights,
                       data_csv=os.path.join(result["csv_dir"],
                                             f"{result['base']}_100steps.csv"))
            if "error" in r:
                row["error"] = r["error"]
                print(f"  {v:<20}  [error] {r['error']}")
            else:
                z = "; ".join(f"{c}={val:+.2f}" for c, val in r["z"].items())
                row.update(m_est=r["m_est"], mu_est=r["mu_est"],
                           abs_mass_err=abs(r["m_est"] - M_GT),
                           abs_mu_err=abs(r["mu_est"] - MU_GT),
                           z_arm=z, z_warn=int(r["z_warn"]), error="")
                flag = "  <-- outside training range" if r["z_warn"] else ""
                print(f"  {v:<20}{r['m_est']:>9.3f}{abs(r['m_est'] - M_GT):>8.3f}"
                      f"{r['mu_est']:>9.4f}{abs(r['mu_est'] - MU_GT):>8.4f}"
                      f"   {z or '-'}{flag}")
            new_rows.append(row)
        self.rows += new_rows

        csv_path = os.path.join(out_dir, f"estimates_{SESSION}.csv")
        new_file = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.CSV_FIELDS)
            if new_file:
                w.writeheader()
            w.writerows(new_rows)

        self.plot.add(result, ests)
        png = os.path.join(out_dir, f"estimates_{SESSION}.png")
        self.plot.draw(png)
        print(f"  -> {csv_path}\n  -> {png}")
        if POLAR == "push":
            session_polar(verbose=False)

    def summary(self):
        ok = [r for r in self.rows if not r.get("error")]
        if not ok:
            print("\nNo estimates were made.")
            return
        print(f"\n{'=' * 78}\n PhyPush estimates over the session  "
              f"({OBJ_SURFACE_PAIR}, m {M_GT:g}, mu {MU_GT:g})\n{'=' * 78}")
        print(f"  {'variant':<20}{'grip':>7}{'n':>4}{'mean m':>9}{'MAE m':>8}"
              f"{'mean mu':>9}{'MAE mu':>8}")
        for v in self.bank:
            for closed, name in ((1, "closed"), (0, "opened")):
                sel = [r for r in ok if r["variant"] == v and r["gripper_closed"] == closed]
                if not sel:
                    continue
                m = np.array([r["m_est"] for r in sel])
                mu = np.array([r["mu_est"] for r in sel])
                print(f"  {v:<20}{name:>7}{len(sel):>4}{m.mean():>9.3f}"
                      f"{np.abs(m - M_GT).mean():>8.3f}{mu.mean():>9.4f}"
                      f"{np.abs(mu - MU_GT).mean():>8.4f}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    # Models load BEFORE the robot connects: torch import, CUDA start-up and the
    # weight files take seconds, which must not happen between two pushes.
    bank = load_estimators(root=DEFAULT_CKPT_ROOT, weights=DEFAULT_WEIGHTS)
    if not bank:
        raise SystemExit("No estimator could be loaded; check PHYPUSH_CKPT_ROOT.")
    online = OnlineEstimator(bank)
    print(f"\nData root for this session: {ESTIMATE_DATA_DIR}")
    try:
        run_random_poses(save_dir=ESTIMATE_DATA_DIR, on_saved=online)
    finally:
        online.summary()
        if POLAR in ("end", "push") and online.rows:
            session_polar(verbose=True)
    if online.plot.live and LIVE_PLOT_HOLD and online.rows:
        print("\nClose the estimate window to exit.")
        plt.show()


if __name__ == "__main__":
    main()