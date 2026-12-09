"""
plot_estimate_polar.py  --  polar charts of the ONLINE estimates that
collect_estimate.py writes, drawn exactly as panda_phypush2/plot_estimator_polar.py
draws the offline evaluation.

The drawing code (panels, side table, legend, radial scale, broken rings,
labels) is copied unchanged from plot_estimator_polar.py. Only the input differs:
instead of eval_results/.../real_detailed_<tag>.csv this reads

    data_estimate[_contact]/estimates/gripper_<GRIPPER>/<OBJ_SURFACE_PAIR>/estimates_<session>.csv

(one row per push and variant), and an "estimator" is one variant with one
gripper state, because collect_estimate.py pushes every angle with the gripper
closed AND opened and the two must not be pooled.

WHAT EACH IMAGE SHOWS (same as plot_estimator_polar.py)
    One image per estimator (variant x gripper state), one polar panel per
    object-surface configuration. Angle = push direction; radius = NRMSE as a
    percentage of the real-world range (REAL_M_RANGE, REAL_MU_RANGE in consts.py),
    mass and friction as two series. Pushes repeated at one angle (several
    sessions) are combined as an RMSE.

OUTPUTS
    <out>/estimator_polar_<variant>_gripper_<closed|opened>.png      the grid
    <out>/<variant>_gripper_<state>/<configuration>.png              singles
    <out>/estimator_polar_per_angle.csv, estimator_polar_top<N>.csv
    <out>/estimator_polar_report.txt                                 (standalone)
    Singles are skipped when an image has only one panel: they would be identical.

USAGE  (from ~/panda-py)
    python -m active_proppush.plot_estimate_polar                    # every session pooled
    SESSIONS=latest python -m active_proppush.plot_estimate_polar    # newest session per pair
    SESSIONS="20261207-145950" python -m active_proppush.plot_estimate_polar
    VARIANTS="vel_only vel_eff_seq" GRIPPER=closed python -m active_proppush.plot_estimate_polar
    GRIPPER=opened python -m active_proppush.plot_estimate_polar    # estimates/gripper_opened/
    collect_estimate.py calls make_polar() itself at the end of every session.

Other knobs, as in plot_estimator_polar.py: DOMAINS, SINGLES, LABELS,
LABEL_PANEL_MAX, RSCALE, RMAX_CLIP, NCOLS, TOP_N, STYLE, DPI, REPORT.
"""

import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .consts import REAL_M_RANGE, REAL_MU_RANGE, GRIPPER_MODE
try:
    from .consts import START_MODE
except ImportError:
    START_MODE = "approach"

HERE = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# WHERE THE DATA IS
# =============================================================================
# per start mode, as collect_estimate.py writes them (data_estimate[_contact]/)
# and per gripper mode: <ESTIMATE_DATA_DIR>/estimates/gripper_<GRIPPER>/<pair>/
# (GRIPPER below, default consts.GRIPPER_MODE). ESTIMATE_ROOT=... points anywhere else.
ESTIMATES_BASE = os.path.join(os.path.expanduser(os.environ.get(
    "ESTIMATE_DATA_DIR",
    os.path.join(HERE, "data_estimate" + ("" if START_MODE == "approach" else "_" + START_MODE)))),
    "estimates")

# =============================================================================
# CONFIG
# =============================================================================
# all | latest (newest session of each configuration) | space-separated ids
SESSIONS = os.environ.get("SESSIONS", "all")
VARIANTS = os.environ.get("VARIANTS", "")          # "" = every variant present
# both | closed | opened. Default: consts.GRIPPER_MODE; the env var overrides.
GRIPPER = os.environ.get("GRIPPER", GRIPPER_MODE)
if GRIPPER not in ("both", "closed", "opened"):
    raise SystemExit(f"GRIPPER must be both|closed|opened, got {GRIPPER!r}")
ESTIMATE_ROOT = os.path.expanduser(os.environ.get(
    "ESTIMATE_ROOT", os.path.join(ESTIMATES_BASE, "gripper_" + GRIPPER)))
DOMAINS = os.environ.get("DOMAINS", "")
SINGLES = os.environ.get("SINGLES", "on")
LABELS = os.environ.get("LABELS", "auto")
LABEL_PANEL_MAX = int(os.environ.get("LABEL_PANEL_MAX", 6))
RSCALE = os.environ.get("RSCALE", "shared")
RMAX_CLIP = float(os.environ.get("RMAX_CLIP", 60.0))
NCOLS = int(os.environ.get("NCOLS", 0))
TOP_N = int(os.environ.get("TOP_N", 3))
STYLE = os.environ.get("STYLE", "light")
DPI = int(os.environ.get("DPI", 150))
REPORT = os.environ.get("REPORT", "on")

# The push-angle grid. "auto" (default) = the angles actually in the loaded CSVs,
# so any _MAG list in collect_multi_angle_data.py works (e.g. 0.30 0.35 0.40 0.45
# -> +/-54, 63, 72, 81 deg). Pushes within ANGLE_MERGE_DEG of each other count as
# one angle. Or a fixed list: A0_MAGNITUDES="0.30 0.40 0.50 0.60 0.70".
A0_MAGNITUDES = os.environ.get("A0_MAGNITUDES", "auto")
ANGLE_MERGE_DEG = float(os.environ.get("ANGLE_MERGE_DEG", 2.0))
PUSH_ANGLES_DEG = ()          # set by set_angle_grid() when the CSVs are loaded
ANGLE_TOL_DEG = 8.0


def set_angle_grid(angles_deg):
    """PUSH_ANGLES_DEG from A0_MAGNITUDES or from the data, and ANGLE_TOL_DEG
    below half the closest spacing, so no push lands in a neighbouring bin."""
    global PUSH_ANGLES_DEG, ANGLE_TOL_DEG
    if str(A0_MAGNITUDES).strip().lower() != "auto":
        mags = [float(m) for m in str(A0_MAGNITUDES).replace(",", " ").split()]
        grid = sorted(round(sg * m * 180.0, 6) for m in mags for sg in (-1, 1))
    else:
        a = np.sort(wrap180(np.asarray(angles_deg, float)))
        groups, cur = [], [a[0]] if len(a) else []
        for x in a[1:]:
            if x - cur[-1] <= ANGLE_MERGE_DEG:
                cur.append(x)
            else:
                groups.append(cur); cur = [x]
        if cur:
            groups.append(cur)
        grid = [round(float(np.mean(g)), 1) for g in groups]
    PUSH_ANGLES_DEG = tuple(grid)
    gaps = np.diff(grid)
    ANGLE_TOL_DEG = min(8.0, 0.49 * float(gaps.min())) if len(gaps) else 8.0
    return PUSH_ANGLES_DEG

# =============================================================================
# PALETTE -- two series, so a categorical pair: slots 1 and 2 of the validated
# order. Identity never rests on hue alone: mass is solid with round markers,
# friction dashed with squares, and both are named in the legend, so the figure
# survives greyscale printing and colour-vision deficiency.
# =============================================================================
THEME = {
    "light": dict(surface="#fcfcfb", text="#0b0b0b", text2="#52514e",
                  muted="#8a8984", grid="#d9d8d4",
                  mass="#2a78d6", fric="#eb6834"),
    "dark": dict(surface="#1a1a19", text="#f0efec", text2="#c3c2b7",
                 muted="#8a8984", grid="#3a3a38",
                 mass="#3987e5", fric="#d95926"),
}
SERIES = {"mass": dict(label=r"mass $m$", ls="-", marker="o"),
          "fric": dict(label=r"friction $\mu$", ls="--", marker="s")}
METRICS = (("mass", "m_est", "m_gt", REAL_M_RANGE, "m", 3),
           ("fric", "mu_est", "mu_gt", REAL_MU_RANGE, r"$\mu$", 4))

OBJECT_DISPLAY = {"cube": "Plastic cube", "tincan": "Tin can",
                  "placon": "Plastic container", "container": "Plastic container",
                  "woodenbox": "Wooden box"}
SURFACE_DISPLAY = {"rubber": "rubber", "woodrough": "rough wood",
                   "woodsmooth": "smooth wood"}
DOMAIN_RE = re.compile(r"^(?P<obj>[A-Za-z]+)(?P<m>[\d.]*)[-_](?P<surf>[A-Za-z]+)"
                       r"(?:_(?P<mu>[\d.]+))?$")

METHOD_LABEL = {
    "vel_only": "PhyPush (vel only)", "vel_manip_cond": r"PhyPush ($w$ cond)",
    "vel_dirmanip_cond": r"PhyPush ($w_{dir}$ cond)",
    "vel_manip_seq": r"PhyPush ($w$ seq)",
    "vel_dirmanip_seq": r"PhyPush ($w_{dir}$ seq)",
    "vel_osim_seq": r"PhyPush ($\Lambda$ seq)",
    "vel_eff_seq": r"PhyPush ($m_{eff}$ seq)",
    "vel_osim_seq_scaled": r"PhyPush ($\Lambda$ seq, scaled)",
    "vel_eff_seq_scaled": r"PhyPush ($m_{eff}$ seq, scaled)",
    "eff_only": r"PhyPush ($m_{eff}$ only)",
    "eff_manip": r"PhyPush ($m_{eff}$ + $w$)",
    "eff_dirmanip": r"PhyPush ($m_{eff}$ + $w_{dir}$)",
}
# ProPPush Diffusion estimators are '<variant>_diffusion' in the estimates CSV
METHOD_LABEL.update({k + "_diffusion": v.replace("PhyPush", "ProPPush")
                     for k, v in list(METHOD_LABEL.items())})
FILTER_LABEL = {"none": "unsmoothed"}


class _Tee:
    def __init__(self, stream, fh):
        self._stream, self._fh = stream, fh

    def write(self, t):
        self._stream.write(t); self._fh.write(t); self._fh.flush(); return len(t)

    def flush(self):
        self._stream.flush(); self._fh.flush()

    def __getattr__(self, n):
        return getattr(self._stream, n)


# =============================================================================
# NAMING
# =============================================================================
def safe_name(s):
    return re.sub(r"[^A-Za-z0-9._+-]", "_", str(s))


def split_tag(tag):
    """(variant, gripper) from '<variant>_gripper_<closed|opened>'."""
    m = re.match(r"^(?P<v>.+)_gripper_(?P<g>closed|opened)$", tag)
    return (m.group("v"), m.group("g")) if m else (tag, "")


def title_for(tag):
    v, g = split_tag(tag)
    label = METHOD_LABEL.get(v, v.replace("_", " "))
    return (label + (f"  --  gripper {g}" if g else "")
            + f"  --  {START_MODE} start  --  online (collect_estimate.py)")


def display_domain(d):
    m = DOMAIN_RE.match(str(d))
    if not m:
        return str(d), ""
    return (OBJECT_DISPLAY.get(m.group("obj").lower(), m.group("obj").title()),
            SURFACE_DISPLAY.get(m.group("surf").lower(), m.group("surf").title()))



# =============================================================================
# LOADING
# =============================================================================
def wrap180(a):
    a = np.asarray(a, float)
    return -((-a + 180.0) % 360.0 - 180.0) + 0.0


def bin_angles(df):
    ang = wrap180(df["push_angle_deg"].values.astype(float))
    tgt = np.array(PUSH_ANGLES_DEG, float)
    d = np.abs(wrap180(ang[:, None] - tgt[None, :]))
    k = np.argmin(d, axis=1)
    ok = d[np.arange(len(ang)), k] <= ANGLE_TOL_DEG
    return df[ok].assign(_bin=tgt[k][ok]), int((~ok).sum())


def per_domain(df, domain):
    """{angle: {quantity: stats}} for one configuration.

    With one configuration selected there is a single push per angle, so the
    NRMSE reduces to that push's own |error| -- the right limit, and why this
    view needs no averaging.
    """
    sub = df[df["domain"].astype(str) == domain]
    if sub.empty:
        return None
    out = {}
    for a, g in sub.groupby("_bin"):
        rec = {}
        for key, est_c, gt_c, rng, _s, _d in METRICS:
            est = g[est_c].values.astype(float)
            gt = g[gt_c].values.astype(float)
            m = np.isfinite(est) & np.isfinite(gt)
            if not m.any():
                rec[key] = None
                continue
            e = est[m] - gt[m]
            rec[key] = dict(n=int(m.sum()), est=float(est[m].mean()),
                            gt=float(gt[m].mean()),
                            nrmse=100.0 * float(np.sqrt(np.mean(e ** 2))) / rng)
        out[float(a)] = rec
    return out


def domains_of(df):
    fam = re.compile(r"^([A-Za-z]+)")
    seen = {}
    for d, g in df.groupby(df["domain"].astype(str)):
        seen[d] = (float(g["m_gt"].iloc[0]), float(g["mu_gt"].iloc[0]))
    return sorted(seen, key=lambda d: ((fam.match(d).group(1) if fam.match(d) else d),
                                       seen[d][0], seen[d][1])), seen


def overall(df):
    """NRMSE / bias / gain / skill for the whole run -- the context a reader
    needs before reading any single panel."""
    out = {}
    for key, est_c, gt_c, rng, _s, _d in METRICS:
        est = df[est_c].values.astype(float)
        gt = df[gt_c].values.astype(float)
        m = np.isfinite(est) & np.isfinite(gt)
        if m.sum() < 3:
            continue
        e = est[m] - gt[m]
        sd = float(np.std(gt[m]))
        # One configuration -> constant ground truth -> gain / skill undefined.
        rmse, bias = float(np.sqrt(np.mean(e ** 2))), float(np.mean(e))
        resid = np.sqrt(max(rmse ** 2 - bias ** 2, 0.0))
        out[key] = dict(nrmse=100 * rmse / rng, bias=bias,
                        gain=float(np.std(est[m])) / sd if sd > 1e-12 else np.nan,
                        skill=(1 - (resid / sd) ** 2) * 100 if sd > 1e-12 else np.nan,
                        base=100 * sd / rng)
    return out


# =============================================================================
# DRAWING
# =============================================================================
def nice_ticks(lim, want=3):
    """Round radial ticks: a data-driven limit gives 11.89 / 23.78 / 35.67,
    which is a scale nobody reads."""
    raw = lim / max(want, 1)
    mag = 10.0 ** np.floor(np.log10(max(raw, 1e-9)))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
    t = np.arange(step, lim + 1e-9, step)
    return t[t < lim * 0.995]


def arcs(angles):
    """Contiguous runs of the push grid, so the gaps around 0 and 180 deg stay open."""
    xs = sorted(angles)
    if len(xs) < 2:
        return [xs]
    step = np.median(np.diff(xs))
    runs, cur = [], [xs[0]]
    for a, b in zip(xs, xs[1:]):
        if (b - a) > 2.0 * step:
            runs.append(cur); cur = [b]
        else:
            cur.append(b)
    runs.append(cur)
    return runs


def side_table(dom, gts, d, n):
    """The text block beside one panel: what the object is, the ground truth,
    and the n best push directions with what was estimated there.

    Ranked by the mean of the two NRMSEs -- both are already percentages of
    their own real-world range, which is what lets them be averaged at all.
    """
    obj, surf = display_domain(dom)
    gt = gts[dom]
    out = [f"{obj} on {surf}", f"{dom}", "",
           f"ground truth   m = {gt[0]:.3f} kg", f"{'':15}" + f"mu = {gt[1]:.4f}", ""]
    scored = []
    for a in d:
        vals = [d[a][k]["nrmse"] for k, *_ in METRICS if d[a].get(k)]
        if vals:
            scored.append((float(np.mean(vals)), a))
    scored.sort()
    out.append(f"best {min(n, len(scored))} push direction(s)")
    out.append(f"{'angle':>6}{'m_est':>9}{'NRMSE':>8}{'mu_est':>9}{'NRMSE':>8}")
    for _s, a in scored[:n]:
        m, u = d[a].get("mass"), d[a].get("fric")
        out.append(f"{a:>+5.0f}°"
                   + (f"{m['est']:>9.3f}{m['nrmse']:>7.1f}%" if m else f"{'--':>9}{'--':>8}")
                   + (f"{u['est']:>9.4f}{u['nrmse']:>7.1f}%" if u else f"{'--':>9}{'--':>8}"))
    tot = []
    for key, _e, _g, _r, sym, _d in METRICS:
        rs = [d[a][key] for a in d if d[a].get(key)]
        if rs:
            num = sum(r["nrmse"] ** 2 * r["n"] for r in rs)
            den = sum(r["n"] for r in rs)
            tot.append(f"{sym} {np.sqrt(num / den):.1f}%")
    out += ["", f"all {len(d)} angles   " + "   ".join(tot)]
    return "\n".join(out)


def label_for(a, rec):
    lines = [f"{a:+.0f}$\\degree$"]
    for key, _e, _g, _r, sym, dec in METRICS:
        r = rec.get(key)
        lines.append(f"{sym} --" if not r else
                     f"{sym} {r['est']:.{dec}f}  {r['est'] - r['gt']:+.{dec}f}"
                     f"  {r['nrmse']:.0f}%")
    return "\n".join(lines)


def draw_panel(ax, d, t, lim, labels):
    """One configuration's polar chart, drawn into an existing polar axis.

    The grid and the singles both come through here, so a change to the styling,
    the clipping or the angular convention reaches both and the two cannot drift
    into showing the same data differently. Returns how many points were clipped
    at the rim, which the caller notes in its subtitle.
    """
    clipped = 0
    ax.set_facecolor(t["surface"])
    # +90 to the RIGHT and -90 to the LEFT. Zero at South with positive
    # counter-clockwise does exactly that: data +90 lands East, -90 West,
    # and the two 108-degree gaps in the push grid (around 0 and around
    # 180) fall at the bottom and the top, where they leave clean space for
    # the radial tick labels and nothing is hidden.
    ax.set_theta_zero_location("S")
    ax.set_theta_direction(1)
    ax.set_thetagrids([a % 360 for a in PUSH_ANGLES_DEG],
                      labels=([""] * len(PUSH_ANGLES_DEG) if labels else
                              [f"{a:+.0f}" for a in PUSH_ANGLES_DEG]))
    ax.tick_params(axis="x", labelsize=5.5, colors=t["muted"], pad=-2)
    ax.set_rlim(0, lim)
    ax.set_rlabel_position(0.0)         # into the empty wedge around 0 deg
    ax.set_rticks(nice_ticks(lim))
    ax.tick_params(axis="y", labelsize=5.5, colors=t["muted"])
    ax.grid(True, color=t["grid"], lw=0.5, alpha=0.9)
    ax.spines["polar"].set_color(t["grid"])

    for key, *_ in METRICS:
        spec = SERIES[key]
        for run in arcs([a for a in d if d[a].get(key)]):
            ax.plot(np.radians(run),
                    np.clip([d[a][key]["nrmse"] for a in run], 0, lim),
                    color=t[key], ls=spec["ls"], lw=1.6, zorder=3,
                    solid_capstyle="round")
        for a in d:
            r = d[a].get(key)
            if not r:
                continue
            over = r["nrmse"] > lim
            clipped += int(over)
            ax.plot([np.radians(a)], [min(r["nrmse"], lim)],
                    marker=spec["marker"], ms=5 if not labels else 7,
                    mfc=t["surface"] if over else t[key], mec=t[key],
                    mew=1.6 if over else 1.1, zorder=4, linestyle="none")

    if labels:
        for i, a in enumerate(sorted(d)):
            rad = np.radians(a)
            ha = ("left" if np.cos(rad) > 0.15
                  else "right" if np.cos(rad) < -0.15 else "center")
            va = ("bottom" if np.sin(rad) > 0.15
                  else "top" if np.sin(rad) < -0.15 else "center")
            ax.text(rad, lim * (1.06 if i % 2 == 0 else 1.58),
                    label_for(a, d[a]), fontsize=6.2, color=t["text2"],
                    ha=ha, va=va, linespacing=1.4, zorder=5)
    return clipped


def series_legend(fig, nrow, labels):
    handles = [Line2D([], [], color=THEME[STYLE][k], ls=SERIES[k]["ls"], lw=1.8,
                      marker=SERIES[k]["marker"], ms=6, label=SERIES[k]["label"])
               for k, *_ in METRICS]
    # Below the figure box, and further below when the label blocks are on:
    # those blocks are data-coordinate artists that tight_layout cannot measure,
    # so a legend placed by the usual margin lands on the -108 / -72 text.
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               fontsize=10,
               bbox_to_anchor=(0.5, (-0.07 if labels else -0.012) / nrow))



def draw(tag, data, gts, order, t, path, lim, labels):
    n = len(order)
    ncol = NCOLS or int(np.clip(np.ceil(np.sqrt(n)), 1, 6))
    nrow = int(np.ceil(n / ncol))
    size = 6.4 if labels else 3.6
    # Two columns per panel: the chart, and the numbers beside it. plt.subplots
    # cannot give one cell a polar projection and its neighbour a plain one, so
    # the axes are added individually against a GridSpec.
    # Wider when the number blocks are on: those extend to ~1.6x the radius and,
    # with +90 now pointing East, the +72/+90/+108 blocks land on the side the
    # table occupies.
    side = 0.95 if not labels else 1.35
    fig = plt.figure(figsize=(size * (1 + side) * ncol, size * nrow * 1.08))
    gs = fig.add_gridspec(nrow, 2 * ncol,
                          width_ratios=[1, side] * ncol,
                          wspace=0.05, hspace=0.42 if not labels else 0.9)
    axes, texts = [], []
    for i in range(nrow * ncol):
        r, c = divmod(i, ncol)
        axes.append(fig.add_subplot(gs[r, 2 * c], projection="polar"))
        texts.append(fig.add_subplot(gs[r, 2 * c + 1]))
    clipped = 0

    for ax, dom in zip(axes, order):
        clipped += draw_panel(ax, data[dom], t, lim, labels)

    # The name, the ground truth and the best directions live in the block
    # beside the chart rather than above it -- a title wide enough to hold a
    # table would set the panel spacing for the whole figure.
    for tx, dom in zip(texts, order):
        tx.axis("off")
        tx.text(0.0 if not labels else 0.30, 0.5,
                side_table(dom, gts, data[dom], TOP_N),
                transform=tx.transAxes, ha="left", va="center",
                fontsize=7.4 if not labels else 9.0, color=t["text2"],
                family="monospace", linespacing=1.5)

    for ax in axes[n:]:
        ax.set_visible(False)
    for tx in texts[n:]:
        tx.set_visible(False)

    series_legend(fig, nrow, labels)

    o = overall(ALL_ROWS[tag])
    head = title_for(tag)
    sub = (f"radius = NRMSE % of the real range   ·   {n} configuration(s)   ·   "
           f"pushes per angle: {NPUSH_NOTE.get(tag, '?')}")
    if "mass" in o:
        sub += f"\nwhole run:  mass NRMSE {o['mass']['nrmse']:.1f}%  "
        if np.isfinite(o["mass"]["gain"]):
            sub += f"(a constant at the mean scores {o['mass']['base']:.1f}%)   "
        sub += f"bias {o['mass']['bias']:+.3f} kg"
        if np.isfinite(o["mass"]["gain"]):
            sub += f"   gain {o['mass']['gain']:.2f}   skill {o['mass']['skill']:.1f}%"
    if "fric" in o:
        sub += f"   ·   mu NRMSE {o['fric']['nrmse']:.1f}%   bias {o['fric']['bias']:+.4f}"
    if clipped:
        sub += f"   ·   {clipped} point(s) beyond {RMAX_CLIP:g}% drawn hollow on the rim"
    fig.suptitle(head + "\n" + sub, fontsize=12, color=t["text"],
                 y=0.995, va="bottom")
    fig.subplots_adjust(top=0.995 - (0.10 / nrow), bottom=0.03 / nrow + 0.01,
                        left=0.015, right=0.99)
    fig.patch.set_facecolor(t["surface"])
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=t["surface"])
    plt.close(fig)
    return path


ALL_ROWS = {}
NPUSH_NOTE = {}


# =============================================================================
# LOADING THE ONLINE ESTIMATES
# =============================================================================
def load_estimates(root=ESTIMATE_ROOT, sessions=SESSIONS):
    """Every estimates_<session>.csv under root, error rows dropped, renamed to
    the columns plot_estimator_polar.py's functions read."""
    files = sorted(glob.glob(os.path.join(root, "*", "estimates_*.csv")))
    if not files:
        raise SystemExit(f"no estimates_*.csv under {root}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["session"] = df["session"].astype(str)
    if "error" in df.columns:
        df = df[df["error"].isna() | (df["error"].astype(str) == "")]
    df = df.dropna(subset=["m_est", "mu_est"])
    df = df.rename(columns={"obj_surface_pair": "domain"})

    if isinstance(sessions, (list, tuple)):
        df = df[df["session"].isin([str(s) for s in sessions])]
    elif str(sessions).strip().lower() == "latest":
        newest = df.groupby("domain")["session"].transform("max")
        df = df[df["session"] == newest]
    elif str(sessions).strip().lower() != "all":
        df = df[df["session"].isin(str(sessions).split())]

    if VARIANTS.strip():
        df = df[df["variant"].isin(VARIANTS.split())]
    if GRIPPER in ("closed", "opened"):
        df = df[df["gripper_closed"] == int(GRIPPER == "closed")]
    df["tag"] = (df["variant"].astype(str) + "_gripper_"
                 + np.where(df["gripper_closed"].astype(int) == 1, "closed", "opened"))
    if len(df):
        set_angle_grid(df["push_angle_deg"].values)
    return df, files


# =============================================================================
# MAIN
# =============================================================================
def make_polar(root=ESTIMATE_ROOT, out_dir=None, sessions=SESSIONS, verbose=True):
    """Draw every image; returns the list of grid images written.

    out_dir defaults to <root>/polar_<sessions> (polar_all for every session)."""
    ALL_ROWS.clear()
    NPUSH_NOTE.clear()
    if LABELS not in ("on", "off", "auto"):
        raise SystemExit(f"LABELS must be on|off|auto, got {LABELS!r}")
    if SINGLES not in ("on", "off", "only"):
        raise SystemExit(f"SINGLES must be on|off|only, got {SINGLES!r}")
    t = THEME[STYLE]
    sess_name = ("-".join(map(str, sessions)) if isinstance(sessions, (list, tuple))
                 else str(sessions).replace(" ", "-"))
    out_dir = out_dir or os.path.join(root, f"polar_{safe_name(sess_name)}")
    os.makedirs(out_dir, exist_ok=True)
    say = print if verbose else (lambda *a, **k: None)

    df_all, files = load_estimates(root, sessions)
    say("=" * 84)
    say(" PER-ESTIMATOR POLAR CHARTS  --  online estimates")
    say("=" * 84)
    say(f"  estimates : {root}  ({len(files)} file(s))")
    say(f"  sessions  : {sessions}  ->  {sorted(df_all['session'].unique())}")
    say(f"  out       : {out_dir}")
    if df_all.empty:
        say("  nothing left after the filters")
        return []

    loaded = {}
    for tag, df in df_all.groupby("tag", sort=False):
        df, n_out = bin_angles(df)
        if n_out:
            say(f"  [note] {tag}: {n_out} push(es) outside every angle bin")
        order, gts = domains_of(df)
        if DOMAINS.strip():
            order = [d for d in DOMAINS.split() if d in order]
        data = {d: per_domain(df, d) for d in order}
        data = {d: v for d, v in data.items() if v}
        order = [d for d in order if d in data]
        if not order:
            continue
        ALL_ROWS[tag] = df
        cnt = df.groupby(["domain", "_bin"]).size()
        NPUSH_NOTE[tag] = (f"{cnt.min()}" if cnt.min() == cnt.max()
                           else f"{cnt.min()}-{cnt.max()}")
        loaded[tag] = (data, gts, order)
        say(f"     {tag:<40} {len(order)} configuration(s), {len(df)} push(es)")
    if not loaded:
        say("  no usable rows")
        return []

    vals = [r[k]["nrmse"] for data, _g, _o in loaded.values()
            for d in data.values() for r in d.values()
            for k, *_ in METRICS if r.get(k)]
    shared = min(max(vals + [1.0]) * 1.08, RMAX_CLIP)
    n_panels = max(len(o) for _d, _g, o in loaded.values())
    labels = (LABELS == "on" or (LABELS == "auto" and n_panels <= LABEL_PANEL_MAX))
    say(f"  radial max: {shared:.0f}% ({RSCALE})   labels: {'on' if labels else 'off'}")

    rows, out_paths = [], []
    say("\n  written:")
    for tag, (data, gts, order) in loaded.items():
        lim = shared
        if RSCALE != "shared":
            own = [r[k]["nrmse"] for d in data.values() for r in d.values()
                   for k, *_ in METRICS if r.get(k)]
            lim = min(max(own + [1.0]) * 1.08, RMAX_CLIP)
        if SINGLES != "only" or len(order) == 1:
            png = os.path.join(out_dir, f"estimator_polar_{tag}.png")
            out_paths.append(draw(tag, data, gts, order, t, png, lim, labels))
            say(f"  {out_paths[-1]}")
        # A single of a one-panel image would be the same picture twice.
        if SINGLES != "off" and len(order) > 1:
            sd = os.path.join(out_dir, tag)
            os.makedirs(sd, exist_ok=True)
            for dom in order:
                draw(tag, data, gts, [dom], t, os.path.join(sd, f"{safe_name(dom)}.png"),
                     lim, labels)
            say(f"  {sd}{os.sep}   {len(order)} configuration(s)")
        for dom in order:
            for a in sorted(data[dom]):
                rec = {"tag": tag, "domain": dom, "push_angle_deg": a}
                for key, *_ in METRICS:
                    st = data[dom][a].get(key)
                    if st:
                        rec[f"{key}_n"] = st["n"]
                        rec[f"{key}_gt"] = round(st["gt"], 6)
                        rec[f"{key}_est"] = round(st["est"], 6)
                        rec[f"{key}_err"] = round(st["est"] - st["gt"], 6)
                        rec[f"{key}_nrmse_pct"] = round(st["nrmse"], 3)
                rows.append(rec)

    table = pd.DataFrame(rows)
    p = os.path.join(out_dir, "estimator_polar_per_angle.csv")
    table.to_csv(p, index=False)
    say(f"  {p}")
    if TOP_N > 0 and len(table):
        cols = [c for c in ("mass_nrmse_pct", "fric_nrmse_pct") if c in table.columns]
        best = (table.assign(_s=table[cols].mean(axis=1))
                .sort_values(["tag", "domain", "_s"])
                .groupby(["tag", "domain"]).head(TOP_N).drop(columns="_s"))
        p = os.path.join(out_dir, f"estimator_polar_top{TOP_N}.csv")
        best.to_csv(p, index=False)
        say(f"  {p}")

    say(f"\n  OVERALL, per estimator")
    say(f"  {'estimator':<58}{'NRMSE_m':>9}{'bias_m':>9}{'NRMSE_mu':>10}{'bias_mu':>9}")
    for tag in loaded:
        o = overall(ALL_ROWS[tag])
        if "mass" not in o:
            continue
        say(f"  {title_for(tag).split('  --  online')[0][:57]:<58}"
            f"{o['mass']['nrmse']:>8.1f}%{o['mass']['bias']:>+9.3f}"
            + (f"{o['fric']['nrmse']:>9.1f}%{o['fric']['bias']:>+9.4f}" if "fric" in o else ""))
    say("=" * 84)
    return out_paths


def main():
    root = ESTIMATE_ROOT
    sess = str(SESSIONS).replace(" ", "-")
    out_dir = os.path.join(root, f"polar_{safe_name(sess)}")
    if REPORT == "off":
        make_polar(root, out_dir)
        return
    os.makedirs(out_dir, exist_ok=True)
    rp = os.path.join(out_dir, "estimator_polar_report.txt")
    saved = sys.stdout
    with open(rp, "w") as fh:
        sys.stdout = _Tee(saved, fh)
        try:
            make_polar(root, out_dir)
        except BaseException:
            import traceback
            traceback.print_exc(file=sys.stdout)
            raise
        finally:
            sys.stdout = saved
    print(f"\n  report: {rp}")


if __name__ == "__main__":
    main()