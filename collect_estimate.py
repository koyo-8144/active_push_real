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

The callback runs after the push, while the robot is stationary, so it never
delays the 100 Hz control loop. If it fails, the error is printed and the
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

import csv
import os
import time

import numpy as np
import matplotlib.pyplot as plt

from .collect_multi_angle_data import run_random_poses
from .consts import OBJ_SURFACE_PAIR, M_GT, MU_GT, START_MODE, GRIPPER_MODE
from .estimators import load_estimators, estimate_all, DEFAULT_CKPT_ROOT, DEFAULT_WEIGHTS
from .plot_estimate_polar import make_polar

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

SESSION = time.strftime("%Y%m%d-%H%M%S")


def session_polar(verbose):
    """This session's polar charts. Never raises: a plotting failure must not
    take the collection down."""
    out = os.path.join(ESTIMATES_DIR, OBJ_SURFACE_PAIR,
                       f"polar_{SESSION}")
    try:
        paths = make_polar(root=ESTIMATES_DIR,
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
        # a PhyPush / ProPPush pair shares its colour; ProPPush is drawn with squares
        cmap = plt.get_cmap("tab10")
        base = list(dict.fromkeys(v[:-len("_diffusion")] if v.endswith("_diffusion") else v
                                  for v in self.variants))
        self.color = {v: cmap(base.index(v[:-len("_diffusion")] if v.endswith("_diffusion")
                                          else v) % 10) for v in self.variants}
        self.marker = {v: "s" if v.endswith("_diffusion") else "o" for v in self.variants}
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
        band = {v: ((r["m_lo"], r["m_hi"]), (r["mu_lo"], r["mu_hi"]))
                for v, r in estimates.items() if "error" not in r and "m_lo" in r}
        k = len(self.pushes) + 1
        self.pushes.append(dict(
            idx=k, closed=result["gripper_closed"],
            label=f"{k}\nT{result['run_id']}{'C' if result['gripper_closed'] else 'O'}\n"
                  f"{result['push_angle_deg']:+.0f}°",
            vel=np.asarray(result["window"]["v_local_z"], float), est=est, band=band))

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
                ls = "--" if v.endswith("_diffusion") else "-"
                ax.plot(x, y, ls, color=self.color[v], lw=1.2, alpha=0.6)
                closed = np.array([p["closed"] for p in P])
                ax.plot(x[closed], y[closed], self.marker[v], color=self.color[v], ms=7,
                        label=f"{v}  latest {y[-1]:.3f}" if np.isfinite(y[-1]) else v)
                ax.plot(x[~closed], y[~closed], self.marker[v], mfc="none", mec=self.color[v],
                        mew=1.6, ms=7)
                # ProPPush: the 95 % interval of its samples, as a bar
                lo = np.array([p["band"][v][j][0] if v in p.get("band", {}) else np.nan
                               for p in P])
                hi = np.array([p["band"][v][j][1] if v in p.get("band", {}) else np.nan
                               for p in P])
                ok = np.isfinite(lo) & np.isfinite(y)
                if ok.any():
                    ax.errorbar(x[ok] + 0.08, y[ok], yerr=[y[ok] - lo[ok], hi[ok] - y[ok]],
                                fmt="none", ecolor=self.color[v], elinewidth=1.0,
                                capsize=2, alpha=0.7)
            ax.set_ylabel(f"estimated {name}{unit}")
            ax.grid(alpha=0.3)
            ax.set_xticks(x)
            ax.set_xticklabels([p["label"] for p in P], fontsize=7)
            ax.set_xlim(0.5, max(len(P), 1) + 0.5)
        self.ax_m.set_title("(a) mass estimate per push   "
                            "(filled = gripper closed, hollow = gripper opened; "
                            "pair = one colour: PhyPush o, ProPPush s + 95 % interval)",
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
        ax.set_xlabel("timestep in the 60-step inference window (10 ms)"
                      + ("" if START_MODE == "approach" else
                         "; step 0 = push start + window offset"))
        ax.set_ylabel("v_local_z [m/s]")
        ax.set_title("(c) the velocity window each estimate was made from "
                     "(raw: no noise added)", loc="left")
        ax.grid(alpha=0.3)

        self.fig.suptitle(f"PhyPush / ProPPush online estimates ({START_MODE} start)  --  "
                          f"{OBJ_SURFACE_PAIR}   "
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

    CSV_FIELDS = ["session", "push_index", "trial", "timestamp", "start_mode",
                  "gripper_closed", "action_0", "push_angle_deg", "obj_surface_pair",
                  "m_gt", "mu_gt", "variant", "backend", "m_est", "mu_est",
                  "abs_mass_err", "abs_mu_err", "m_lo", "m_hi", "mu_lo", "mu_hi",
                  "m_std", "mu_std", "m_tf", "mu_tf",
                  "z_arm", "z_warn", "error", "checkpoint", "data_csv"]

    def __init__(self, bank):
        self.bank = bank
        self.plot = EstimatePlot(bank.keys(), live=_live_enabled())
        self.rows = []
        self.n = 0
        self.prop = []          # ProPPush pushes: trial, angle, closed, {variant: samples}

    def _out_dir(self):
        return os.path.join(ESTIMATES_DIR, OBJ_SURFACE_PAIR)

    def save_samples(self):
        """Every ProPPush push's draws, in multipush_gain.py's npz layout."""
        if not self.prop:
            return None
        vs = sorted({v for p in self.prop for v in p["samples"]})
        nz = max(len(s) for p in self.prop for s in p["samples"].values())
        arr = {}
        for v in vs:
            a = np.full((len(self.prop), nz, 2), np.nan, np.float32)
            for k, p in enumerate(self.prop):
                if v in p["samples"]:
                    s = p["samples"][v]
                    a[k, :len(s)] = s
            arr[f"samples__{v}"] = a
        dom = [OBJ_SURFACE_PAIR + ("" if p["closed"] else "_gripper_opened") for p in self.prop]
        path = os.path.join(self._out_dir(), f"estimates_{SESSION}_samples.npz")
        np.savez_compressed(
            path, domain=np.array(dom), push_angle_deg=np.array([p["angle"] for p in self.prop]),
            run=np.array([f"trial{p['trial']}" for p in self.prop]),
            gripper_closed=np.array([int(p["closed"]) for p in self.prop]),
            m_gt=np.full(len(self.prop), M_GT), mu_gt=np.full(len(self.prop), MU_GT),
            start_mode=START_MODE, session=SESSION, **arr)
        return path

    def draw_intersections(self, verbose=True):
        """One figure pair per ProPPush variant and gripper state. Never raises."""
        if not self.prop:
            return
        try:
            from .estimate_intersection import session_figure
        except Exception as exc:                            # noqa: BLE001
            print(f"  [intersection] skipped: {type(exc).__name__}: {exc}")
            return
        out = os.path.join(self._out_dir(), f"intersection_{SESSION}")
        vs = [v for v in self.bank if any(v in p["samples"] for p in self.prop)]
        for closed in (True, False):
            ps = [p for p in self.prop if p["closed"] == closed]
            if not ps:
                continue
            g = "closed" if closed else "opened"
            for v in vs:
                items = [p for p in ps if v in p["samples"]]
                if not items:
                    continue
                try:
                    res = session_figure(
                        [p["samples"][v] for p in items], [p["angle"] for p in items],
                        M_GT, MU_GT, out, f"{v}_gripper_{g}",
                        f"{OBJ_SURFACE_PAIR}   {v[:-len('_diffusion')]} (ProPPush), "
                        f"gripper {g}, {START_MODE} start, session {SESSION}",
                        q=INTERSECTION_HDR, alpha=INTERSECTION_ALPHA,
                        trials=[p["trial"] for p in items])
                except Exception as exc:                    # noqa: BLE001
                    print(f"  [intersection] {v} ({g}) failed: {type(exc).__name__}: {exc}")
                    continue
                if verbose:
                    b = res["bounds"]
                    state = ("EMPTY" if res["inter_empty"] else
                             "holds truth" if res["inter_has_truth"] else "misses truth")
                    rng_txt = (f"  m {b['m'][0]:.3f}-{b['m'][1]:.3f} kg, mu "
                               f"{b['mu'][0]:.3f}-{b['mu'][1]:.3f}" if b else "")
                    print(f"  [intersection] {v:<28} {g:<6} {len(items):>2} angle(s): "
                          f"{state}; {res['n_hit']}/{res['n_angles']} regions hold the truth"
                          f"{rng_txt}")
        if verbose:
            print(f"  -> {out}{os.sep}")

    def __call__(self, result):
        self.n += 1
        t0 = time.monotonic()
        ests = estimate_all(self.bank, result["window"])
        t_est = time.monotonic() - t0
        # One CSV and one figure per session, under estimates/gripper_<GRIPPER_MODE>/.
        out_dir = os.path.join(ESTIMATES_DIR, OBJ_SURFACE_PAIR)
        os.makedirs(out_dir, exist_ok=True)

        print(f"\n--- PhyPush / ProPPush estimates ({START_MODE}), push {self.n} "
              f"(trial {result['run_id']}, "
              f"{'closed' if result['gripper_closed'] else 'opened'}, "
              f"{result['push_angle_deg']:+.1f} deg) ---")
        print(f"  {'estimator':<28}{'m_est':>9}{'|err|':>8}{'mu_est':>9}{'|err|':>8}"
              f"   {'95% interval (ProPPush)':<37}arm input z")
        print(f"  {'ground truth':<28}{M_GT:>9.3f}{'':>8}{MU_GT:>9.4f}")
        new_rows = []
        for v, r in ests.items():
            row = dict(session=SESSION, push_index=self.n, trial=result["run_id"],
                       timestamp=result["timestamp"], start_mode=START_MODE,
                       backend=getattr(self.bank[v], "backend", "transformer"),
                       gripper_closed=int(result["gripper_closed"]),
                       action_0=result["action_0"],
                       push_angle_deg=round(result["push_angle_deg"], 4),
                       obj_surface_pair=OBJ_SURFACE_PAIR, m_gt=M_GT, mu_gt=MU_GT,
                       variant=v, checkpoint=self.bank[v].weights,
                       data_csv=os.path.join(result["csv_dir"],
                                             f"{result['base']}_100steps.csv"))
            if "error" in r:
                row["error"] = r["error"]
                print(f"  {v:<28}  [error] {r['error']}")
            else:
                z = "; ".join(f"{c}={val:+.2f}" for c, val in r["z"].items())
                for k in ("m_lo", "m_hi", "mu_lo", "mu_hi", "m_std", "mu_std",
                          "m_tf", "mu_tf"):
                    if k in r:
                        row[k] = r[k]
                row.update(m_est=r["m_est"], mu_est=r["mu_est"],
                           abs_mass_err=abs(r["m_est"] - M_GT),
                           abs_mu_err=abs(r["mu_est"] - MU_GT),
                           z_arm=z, z_warn=int(r["z_warn"]), error="")
                flag = "  <-- outside training range" if r["z_warn"] else ""
                band = (f"m [{r['m_lo']:.3f}, {r['m_hi']:.3f}] mu [{r['mu_lo']:.3f}, "
                        f"{r['mu_hi']:.3f}]" if "m_lo" in r else "")
                print(f"  {v:<28}{r['m_est']:>9.3f}{abs(r['m_est'] - M_GT):>8.3f}"
                      f"{r['mu_est']:>9.4f}{abs(r['mu_est'] - MU_GT):>8.4f}"
                      f"   {band:<37}{z or '-'}{flag}")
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

        smp = {v: r["samples"] for v, r in ests.items()
               if "error" not in r and r.get("samples") is not None}
        if smp:
            self.prop.append(dict(trial=result["run_id"], angle=float(result["push_angle_deg"]),
                                  closed=bool(result["gripper_closed"]), samples=smp))
            try:
                print(f"  -> {self.save_samples()}")
            except Exception as exc:                        # noqa: BLE001
                print(f"  [samples] not saved: {type(exc).__name__}: {exc}")
            if INTERSECTION == "push":
                self.draw_intersections()
        print(f"  [time] estimation {t_est:.1f} s, everything after the push "
              f"{time.monotonic() - t0:.1f} s")
        if POLAR == "push":
            session_polar(verbose=False)

    def summary(self):
        ok = [r for r in self.rows if not r.get("error")]
        if not ok:
            print("\nNo estimates were made.")
            return
        print(f"\n{'=' * 78}\n PhyPush estimates over the session  "
              f"({OBJ_SURFACE_PAIR}, m {M_GT:g}, mu {MU_GT:g})\n{'=' * 78}")
        print(f"  {'estimator':<28}{'grip':>7}{'n':>4}{'mean m':>9}{'MAE m':>8}"
              f"{'mean mu':>9}{'MAE mu':>8}")
        for v in self.bank:
            for closed, name in ((1, "closed"), (0, "opened")):
                sel = [r for r in ok if r["variant"] == v and r["gripper_closed"] == closed]
                if not sel:
                    continue
                m = np.array([r["m_est"] for r in sel])
                mu = np.array([r["mu_est"] for r in sel])
                print(f"  {v:<28}{name:>7}{len(sel):>4}{m.mean():>9.3f}"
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
    print(f"Estimates for this session: {os.path.join(ESTIMATES_DIR, OBJ_SURFACE_PAIR)}")
    try:
        run_random_poses(save_dir=ESTIMATE_DATA_DIR, on_saved=online)
    finally:
        online.summary()
        if POLAR in ("end", "push") and online.rows:
            session_polar(verbose=True)
        if INTERSECTION == "end" and online.prop:
            online.draw_intersections()
    if online.plot.live and LIVE_PLOT_HOLD and online.rows:
        print("\nClose the estimate window to exit.")
        plt.show()


if __name__ == "__main__":
    main()