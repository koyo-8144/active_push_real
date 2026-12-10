"""
online_estimation.py  --  the robot-free half of collect_estimate.py.

Everything that happens AFTER a push has been recorded, shared by the real robot
(collect_estimate.py) and the simulation driver (collect_estimate_sim.py on the
simulation computer), so the two write the same files in the same layout:

  1. every loaded estimator (PhyPush '<variant>' and / or ProPPush
     '<variant>_diffusion', estimators.load_estimators) on the push's 60-step window;
  2. the estimates against the ground truth, printed;
  3. appended to   <data_dir>/estimates/<gripper_dir>/<pair>/estimates_<session>.csv;
  4. the push-by-push figure  .../estimates_<session>.png  (+ a live window);
  5. ProPPush: every push's draws in .../estimates_<session>_samples.npz
     (multipush_gain.py's layout) and the joint (mass, mu) 90 % region of every push
     angle with their intersection in .../intersection_<session>/ (estimate_intersection.py);
  6. the session's polar charts in .../polar_<session>/ (plot_estimate_polar.py).

Nothing here imports panda_py, the robot collector or the simulator.

    from .online_estimation import OnlineEstimator
    online = OnlineEstimator(bank, data_dir, pair, m_gt, mu_gt, start_mode="contact",
                             gripper_dir="gripper_closed", source="sim")
    for each push:  online(result)
    online.finish()

result: run_id, timestamp, gripper_closed, action_0, push_angle_deg,
window {column: 60 values}, and data_csv (or csv_dir + base) naming the push's data file.
"""

import csv
import os
import time

import numpy as np
import matplotlib.pyplot as plt

from .estimators import estimate_all
from .plot_estimate_polar import make_polar


def live_enabled(mode="auto"):
    """mode: auto (a display and an interactive backend exist) | on | off."""
    mode = str(mode).lower()
    if mode == "off":
        return False
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    interactive = plt.get_backend().lower() not in ("agg", "pdf", "svg", "ps",
                                                    "cairo", "template")
    if mode == "on" and not (has_display and interactive):
        print(f"[live plot] live plot 'on' but no display / interactive backend "
              f"({plt.get_backend()}); writing the PNG only.")
    return has_display and interactive


def _base(v):
    return v[:-len("_diffusion")] if v.endswith("_diffusion") else v


# =============================================================================
# SEQUENTIAL FIGURE
# =============================================================================
class EstimatePlot:
    """Estimates push by push, one line per estimator, ground truth dashed.

    (a) mass estimate per push      (b) mu estimate per push
    (c) the velocity window each estimate was made from; the latest is bold.
    Filled markers: gripper closed. Hollow: gripper opened. A PhyPush / ProPPush
    pair shares its colour: PhyPush circles, ProPPush squares + its 95 % interval.
    """

    def __init__(self, variants, live, pair, m_gt, mu_gt, session, start_mode,
                 source="real", vel_note="raw: no noise added", label=None):
        self.variants = list(variants)
        self.live = live
        self.pair, self.m_gt, self.mu_gt = pair, m_gt, mu_gt
        self.session, self.start_mode = session, start_mode
        self.label = label          # one variant's figure: its name in the title
        self.source, self.vel_note = source, vel_note
        self.pushes = []
        cmap = plt.get_cmap("tab10")
        base = list(dict.fromkeys(_base(v) for v in self.variants))
        self.color = {v: cmap(base.index(_base(v)) % 10) for v in self.variants}
        self.marker = {v: "s" if v.endswith("_diffusion") else "o" for v in self.variants}
        if label:       # one variant's figure: PhyPush and ProPPush in their own colours
            self.color = {v: cmap(1 if v.endswith("_diffusion") else 0) for v in self.variants}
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
        for ax, j, name, gt, unit in ((self.ax_m, 0, "mass", self.m_gt, " [kg]"),
                                      (self.ax_mu, 1, r"$\mu$", self.mu_gt, "")):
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
                lo = np.array([p["band"][v][j][0] if v in p["band"] else np.nan for p in P])
                hi = np.array([p["band"][v][j][1] if v in p["band"] else np.nan for p in P])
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
                            + ("PhyPush o, ProPPush s + 95 % interval)" if self.label else
                               "pair = one colour: PhyPush o, ProPPush s + 95 % interval)"),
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
                      + ("" if self.start_mode == "approach" else
                         "; step 0 = push start + window offset"))
        ax.set_ylabel("v_local_z [m/s]")
        ax.set_title(f"(c) the velocity window each estimate was made from ({self.vel_note})",
                     loc="left")
        ax.grid(alpha=0.3)

        kinds = [k for k in ("PhyPush", "ProPPush")
                 if any((v.endswith("_diffusion")) == (k == "ProPPush") for v in self.variants)]
        who = (f"{self.label} ({' + '.join(kinds)})" if self.label else "PhyPush / ProPPush")
        self.fig.suptitle(f"{who} online estimates [{self.source}, "
                          f"{self.start_mode} start]  --  {self.pair}   "
                          f"(m {self.m_gt:g} kg, $\\mu$ {self.mu_gt:g})\n"
                          f"{len(P)} push(es), session {self.session}",
                          fontsize=12, fontweight="bold")
        self.fig.subplots_adjust(left=0.07, right=0.78, top=0.91, bottom=0.06)
        self.fig.savefig(path, dpi=110)
        if self.live:
            plt.figure(self.fig.number)       # pause() redraws the CURRENT figure
            self.fig.canvas.draw_idle()
            plt.pause(0.05)


# =============================================================================
# THE CALLBACK
# =============================================================================
class OnlineEstimator:
    """Called once per saved push with a result dict: estimate, log, plot."""

    CSV_FIELDS = ["session", "push_index", "trial", "timestamp", "start_mode",
                  "gripper_closed", "action_0", "push_angle_deg", "obj_surface_pair",
                  "m_gt", "mu_gt", "variant", "backend", "m_est", "mu_est",
                  "abs_mass_err", "abs_mu_err", "m_lo", "m_hi", "mu_lo", "mu_hi",
                  "m_std", "mu_std", "m_tf", "mu_tf",
                  "z_arm", "z_warn", "error", "checkpoint", "data_csv", "source"]

    def __init__(self, bank, data_dir, pair, m_gt, mu_gt, start_mode="approach",
                 gripper_dir="gripper_closed", session=None, source="real",
                 live="auto", polar="end", intersection="push", hdr=0.90, alpha=1.0,
                 vel_note="raw: no noise added", banks=None, save_each_line=False):
        """data_dir      root; everything goes to <data_dir>/estimates/<gripper_dir>/<pair>/
        pair, m_gt, mu_gt  the object being pushed (ground truth)
        start_mode    approach | contact (written to every row and the titles)
        source        "real" or "sim" (every row, the figure title)
        live          auto | on | off;   polar: end | push | off
        intersection  push | end | off;  hdr / alpha: region mass / product tempering
        vel_note      what panel (c) says about the velocity (e.g. noise added)
        save_each_line  also one figure per variant, holding its PhyPush '<v>' and ProPPush
                      '<v>_diffusion' lines: .../estimates_<session>_lines/<v>.png, redrawn
                      after every push
        banks         {"closed": bank, "opened": bank}: every push is estimated with the
                      models of its own gripper state (GRIPPER_MODE "both"); bank is then
                      ignored and may be None"""
        if banks is None:
            banks = {"closed": bank, "opened": bank}
        self.banks = banks
        # every estimator name, for the figure, the summary and the intersections
        self.bank = {}
        for b in banks.values():
            for k, v in (b or {}).items():
                self.bank.setdefault(k, v)
        self.data_dir, self.pair, self.m_gt, self.mu_gt = data_dir, pair, float(m_gt), float(mu_gt)
        self.start_mode = start_mode
        self.estimates_root = os.path.join(data_dir, "estimates", gripper_dir)
        self.out_dir = os.path.join(self.estimates_root, pair)
        self.session = session or time.strftime("%Y%m%d-%H%M%S")
        self.source = source
        self.polar, self.intersection = str(polar).lower(), str(intersection).lower()
        self.hdr, self.alpha = float(hdr), float(alpha)
        self.plot = EstimatePlot(self.bank.keys(), live_enabled(live), pair, self.m_gt, self.mu_gt,
                                 self.session, start_mode, source=source, vel_note=vel_note)
        # one off-screen figure per variant: its PhyPush and ProPPush lines together
        # (the live window keeps showing all lines)
        groups = {}
        for v in self.bank:
            groups.setdefault(_base(v), []).append(v)
        self.line_plots = ({b: EstimatePlot(vs, False, pair, self.m_gt, self.mu_gt, self.session,
                                            start_mode, source=source, vel_note=vel_note, label=b)
                            for b, vs in groups.items()} if save_each_line else {})
        self.rows = []
        self.n = 0
        self.prop = []          # ProPPush pushes: trial, angle, closed, {variant: samples}

    # --- polar -----------------------------------------------------------------
    def session_polar(self, verbose):
        """This session's polar charts. Never raises."""
        out = os.path.join(self.out_dir, f"polar_{self.session}")
        try:
            paths = make_polar(root=self.estimates_root, out_dir=out,
                               sessions=[self.session], verbose=verbose)
            if not verbose:
                print(f"  -> {out}{os.sep}  ({len(paths)} polar image(s))")
        except (Exception, SystemExit) as exc:              # noqa: BLE001
            print(f"  [polar] skipped: {type(exc).__name__}: {exc}")

    # --- ProPPush samples and intersections ---------------------------------------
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
        dom = [self.pair + ("" if p["closed"] else "_gripper_opened") for p in self.prop]
        path = os.path.join(self.out_dir, f"estimates_{self.session}_samples.npz")
        np.savez_compressed(
            path, domain=np.array(dom), push_angle_deg=np.array([p["angle"] for p in self.prop]),
            run=np.array([f"trial{p['trial']}" for p in self.prop]),
            gripper_closed=np.array([int(p["closed"]) for p in self.prop]),
            m_gt=np.full(len(self.prop), self.m_gt), mu_gt=np.full(len(self.prop), self.mu_gt),
            start_mode=self.start_mode, session=self.session, source=self.source, **arr)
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
        out = os.path.join(self.out_dir, f"intersection_{self.session}")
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
                        self.m_gt, self.mu_gt, out, f"{v}_gripper_{g}",
                        f"{self.pair}   {_base(v)} (ProPPush), gripper {g}, "
                        f"{self.start_mode} start, {self.source}, session {self.session}",
                        q=self.hdr, alpha=self.alpha, trials=[p["trial"] for p in items])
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

    # --- one push -----------------------------------------------------------------
    def __call__(self, result):
        self.n += 1
        t0 = time.monotonic()
        bank = self.banks["closed" if result["gripper_closed"] else "opened"] or {}
        ests = estimate_all(bank, result["window"])
        t_est = time.monotonic() - t0
        os.makedirs(self.out_dir, exist_ok=True)
        data_csv = result.get("data_csv") or (
            os.path.join(result["csv_dir"], f"{result['base']}_100steps.csv")
            if "csv_dir" in result and "base" in result else "")

        print(f"\n--- PhyPush / ProPPush estimates ({self.source}, {self.start_mode}), "
              f"push {self.n} (trial {result['run_id']}, "
              f"{'closed' if result['gripper_closed'] else 'opened'}, "
              f"{result['push_angle_deg']:+.1f} deg) ---")
        print(f"  {'estimator':<28}{'m_est':>9}{'|err|':>8}{'mu_est':>9}{'|err|':>8}"
              f"   {'95% interval (ProPPush)':<37}arm input z")
        print(f"  {'ground truth':<28}{self.m_gt:>9.3f}{'':>8}{self.mu_gt:>9.4f}")
        new_rows = []
        for v, r in ests.items():
            row = dict(session=self.session, push_index=self.n, trial=result["run_id"],
                       timestamp=result["timestamp"], start_mode=self.start_mode,
                       backend=getattr(bank[v], "backend", "transformer"),
                       gripper_closed=int(result["gripper_closed"]),
                       action_0=result["action_0"],
                       push_angle_deg=round(float(result["push_angle_deg"]), 4),
                       obj_surface_pair=self.pair, m_gt=self.m_gt, mu_gt=self.mu_gt,
                       variant=v, checkpoint=bank[v].weights,
                       data_csv=data_csv, source=self.source)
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
                           abs_mass_err=abs(r["m_est"] - self.m_gt),
                           abs_mu_err=abs(r["mu_est"] - self.mu_gt),
                           z_arm=z, z_warn=int(r["z_warn"]), error="")
                flag = "  <-- outside training range" if r["z_warn"] else ""
                band = (f"m [{r['m_lo']:.3f}, {r['m_hi']:.3f}] mu [{r['mu_lo']:.3f}, "
                        f"{r['mu_hi']:.3f}]" if "m_lo" in r else "")
                print(f"  {v:<28}{r['m_est']:>9.3f}{abs(r['m_est'] - self.m_gt):>8.3f}"
                      f"{r['mu_est']:>9.4f}{abs(r['mu_est'] - self.mu_gt):>8.4f}"
                      f"   {band:<37}{z or '-'}{flag}")
            new_rows.append(row)
        self.rows += new_rows

        csv_path = os.path.join(self.out_dir, f"estimates_{self.session}.csv")
        new_file = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.CSV_FIELDS)
            if new_file:
                w.writeheader()
            w.writerows(new_rows)

        self.plot.add(result, ests)
        png = os.path.join(self.out_dir, f"estimates_{self.session}.png")
        self.plot.draw(png)
        if self.line_plots:
            ldir = os.path.join(self.out_dir, f"estimates_{self.session}_lines")
            os.makedirs(ldir, exist_ok=True)
            for b, lp in self.line_plots.items():
                lp.add(result, {v: ests[v] for v in lp.variants if v in ests})
                lp.draw(os.path.join(ldir, f"{b}.png"))
            print(f"  -> {ldir}{os.sep}  ({len(self.line_plots)} per-variant figure(s))")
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
            if self.intersection == "push":
                self.draw_intersections()
        print(f"  [time] estimation {t_est:.1f} s, everything after the push "
              f"{time.monotonic() - t0:.1f} s")
        if self.polar == "push":
            self.session_polar(verbose=False)

    # --- the end -------------------------------------------------------------------
    def summary(self):
        ok = [r for r in self.rows if not r.get("error")]
        if not ok:
            print("\nNo estimates were made.")
            return
        print(f"\n{'=' * 78}\n PhyPush / ProPPush estimates over the session  [{self.source}, "
              f"{self.start_mode}] ({self.pair}, m {self.m_gt:g}, mu {self.mu_gt:g})\n{'=' * 78}")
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
                      f"{np.abs(m - self.m_gt).mean():>8.3f}{mu.mean():>9.4f}"
                      f"{np.abs(mu - self.mu_gt).mean():>8.4f}")

    def finish(self, hold=True):
        """Summary, the session's polar charts (polar end|push), the intersections
        (intersection end), and with a live window and hold: wait until it is closed."""
        self.summary()
        if self.polar in ("end", "push") and self.rows:
            self.session_polar(verbose=True)
        if self.intersection == "end" and self.prop:
            self.draw_intersections()
        if self.plot.live and hold and self.rows:
            print("\nClose the estimate window to exit.")
            plt.show()
