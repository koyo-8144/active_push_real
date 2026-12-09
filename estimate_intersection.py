"""
estimate_intersection.py  --  ProPPush joint (mass, friction) distributions of one
online session, per push angle, and whether the ground truth lies in the
intersection of all of them.

collect_estimate.py calls session_figure() after every push (INTERSECTION=push) or
at the end of the session (INTERSECTION=end), once per ProPPush variant and gripper
state, with the 100 samples each push's diffusion drew.

WHAT EACH IMAGE SHOWS (the panda_phypush2/multipush_gain.py intersection figure)
    each push angle's 90 % highest-density region of (mass, mu)   coloured contour
    the intersection of all of them                               red, hatched
    the product of the per-angle densities and its 90 % region    grey / blue dashed
    the ground truth                                              yellow star
    the range of mass and of mu over the intersection             green dashed box
  plus a legend of the angles, each marked with whether its own region holds the
  truth. Two images: _log (log mass, log mu) and _linear (kg, mu, the cells' true
  widths).

The density machinery below -- log grid, KDE, HDR masks, intersection, product,
drawing -- is copied UNCHANGED from panda_phypush2/multipush_gain.py, so these
figures and the offline ones agree. Only session_figure() is new. Negative draws
(impossible masses / frictions) are dropped from the density, as there.
"""
import itertools
import os

import numpy as np

EPS_FLOOR = 0.02          # the pipeline's mixing floor: p~ = (1-e)p + e/A
GRID = 121                # cells per axis
HDR = 0.90
GRID_PCT = float(os.environ.get("GRID_PCT", 99.0))   # 100 = plain min/max
GRID_CAP = float(os.environ.get("GRID_CAP", 2.5))


def log_grid(all_samples, truths, pad=0.25, pct=None):
    """A shared (log m, log mu) grid wide enough for every draw and truth.

    Log space because mass spans 0.3 to 2 kg and friction 0.16 to 0.43: a
    fixed absolute error means something different at each end, and the
    pipeline already reports these on a log scale.

    Sized on PERCENTILES of the draws rather than their min and max. The
    grid is shared by every variant so that areas stay comparable, which
    means one variant emitting a few absurd samples stretches it for
    everybody: 121 cells then span orders of magnitude, every region looks
    tiny as a fraction of the grid, and the MAP is quantised to a lattice
    far coarser than the differences being measured. The tell is a heavily
    tempered fusion reporting a posterior-mean error of several log units,
    because a flattened posterior's mean sits at the middle of the grid.

    NON-POSITIVE DRAWS ARE EXCLUDED FROM THE SIZING, and this is the part
    that actually went wrong. The diffusion's output is not constrained to
    be positive, so every variant emits some negative mass and negative mu.
    Flooring those at 1e-6 before taking the log, as this did, parks them
    at log(1e-6) = -13.8 and the grid then has to stretch from there to the
    real data -- a span of nineteen log units, 21% of a kilogram per cell,
    and a grid centre at 0.0018 kg. The symptom looks like a runaway
    sample, but it is the FLOOR, not the data.

    They are excluded from the sizing only. What to do with them in the
    density is a separate question, answered in kde_on_grid.

    The truths are always inside, whatever the percentile does. The cap is
    applied LAST, after padding, or the padding re-expands past it.
    GRID_PCT=100 and a large GRID_CAP restore the old behaviour.
    """
    pct = GRID_PCT if pct is None else pct
    los, his = [], []
    for s in all_samples:
        f = np.asarray(s, float).reshape(-1, 2)
        f = f[np.isfinite(f).all(1) & (f > 0).all(1)]
        if not len(f):
            continue
        f = np.log(f)
        if pct >= 100:
            los.append(f.min(0))
            his.append(f.max(0))
        else:
            q = (100.0 - pct) / 2.0
            los.append(np.percentile(f, q, axis=0))
            his.append(np.percentile(f, 100.0 - q, axis=0))
    t = np.log(np.clip(truths, 1e-6, None))
    if not los:
        lo, hi = t.min(0), t.max(0)
    else:
        lo = np.min(np.asarray(los), axis=0)
        hi = np.max(np.asarray(his), axis=0)
    lo = np.minimum(lo, t.min(0))
    hi = np.maximum(hi, t.max(0))
    span = np.maximum(hi - lo, 1e-3)
    lo, hi = lo - pad * span, hi + pad * span
    # Cap AFTER padding, relative to the truths: everything of interest
    # lies near them, and this is what stops any one variant setting the
    # scale for all nine.
    lo = np.maximum(lo, t.min(0) - GRID_CAP)
    hi = np.minimum(hi, t.max(0) + GRID_CAP)
    axes = [np.linspace(lo[i], hi[i], GRID) for i in range(2)]
    return axes


def kde_on_grid(sample, axes):
    """Gaussian KDE of one push's draws, as a normalised density on the grid.

    Bandwidth N^(-1/6) * sd per axis, which is what the sequential update
    uses. A degenerate axis (every draw identical) gets a floor so the
    kernel stays finite.

    Draws with a non-positive mass or mu are DROPPED, not floored. They
    have no log, and flooring them at 1e-6 would pile them all onto one
    point 13 log units below the data, where they drag the bandwidth (the
    sd is computed from these numbers) and smear the whole density. The
    posterior that results is the model's, renormalised over the
    physically possible part; nonpositive_fraction() reports how much that
    renormalisation threw away, so it is visible rather than silent.

    If a push has fewer than two usable draws there is nothing to estimate
    a density from, and a flat grid is returned -- which scores as maximal
    ignorance rather than as a confident wrong answer.
    """
    f = np.asarray(sample, float).reshape(-1, 2)
    f = f[np.isfinite(f).all(1) & (f > 0).all(1)]
    if len(f) < 2:
        return np.full((GRID, GRID), 1.0 / (GRID * GRID))
    f = np.log(f)                                  # [N, 2]
    n = len(f)
    sd = f.std(0, ddof=1) if n > 1 else np.zeros(2)
    span = np.array([a[-1] - a[0] for a in axes])
    h = np.maximum(n ** (-1.0 / 6.0) * sd, 1e-3 * span)
    gm = (axes[0][:, None] - f[None, :, 0]) / h[0]          # [G, N]
    gu = (axes[1][:, None] - f[None, :, 1]) / h[1]
    km = np.exp(-0.5 * gm ** 2)
    ku = np.exp(-0.5 * gu ** 2)
    dens = km @ ku.T                                        # [G, G] over N
    tot = dens.sum()
    if not np.isfinite(tot) or tot <= 0:
        return np.full((GRID, GRID), 1.0 / (GRID * GRID))
    return dens / tot


def temper_and_floor(p, alpha, eps=EPS_FLOOR):
    """p~ = (1-eps) p + eps/A, then raised to alpha, as the pipeline does."""
    a = p.size
    q = (1.0 - eps) * p + eps / a
    if alpha != 1.0:
        q = q ** alpha
    return q / q.sum()


def combine(dens, rule, alpha):
    """dens: list of per-push grids -> one grid."""
    if rule == "pool":
        q = np.mean([temper_and_floor(p, 1.0) for p in dens], axis=0)
        return q / q.sum()
    acc = np.zeros_like(dens[0])
    for p in dens:
        acc += alpha * np.log(temper_and_floor(p, 1.0))
    acc -= acc.max()
    q = np.exp(acc)
    return q / q.sum()


def readout(p, axes):
    """-> (map_point, mean_point) in log space."""
    i, j = np.unravel_index(int(np.argmax(p)), p.shape)
    mp = np.array([axes[0][i], axes[1][j]])
    pm = p.sum(1) @ axes[0]
    pu = p.sum(0) @ axes[1]
    return mp, np.array([pm, pu])


def hdr_mask(p, q=HDR):
    """Cells in the highest-density region holding q of the mass."""
    flat = p.ravel()
    order = np.argsort(flat)[::-1]
    k = int(np.searchsorted(np.cumsum(flat[order]), q)) + 1
    m = np.zeros(flat.size, bool)
    m[order[:k]] = True
    return m.reshape(p.shape)


def truth_cell(axes, truth_log):
    i = int(np.clip(np.searchsorted(axes[0], truth_log[0]), 0, GRID - 1))
    j = int(np.clip(np.searchsorted(axes[1], truth_log[1]), 0, GRID - 1))
    return i, j


def depth_curve(masks, axes, truth_log, cell):
    """Where do at least k of the regions agree, for every k?

    The strict intersection is k = A, which is all-or-nothing: one bad
    angle empties it, and a variant whose regions are wide enough to
    survive that is wide enough to be useless. Requiring only k of A is
    the operating point in between, and unlike "drop the angles that
    miss" it needs no knowledge of the truth -- the depth map is built
    from the regions alone.

    -> list of (k, contains_truth, mass_ratio, mu_ratio, area_frac)
    """
    depth = np.zeros(masks[0].shape, dtype=int)
    for m in masks:
        depth += m
    ci, cj = cell
    out = []
    for k in range(1, len(masks) + 1):
        reg = depth >= k
        if not reg.any():
            out.append((k, False, float("nan"), float("nan"), 0.0))
            continue
        xi = np.where(reg.any(1))[0]
        yi = np.where(reg.any(0))[0]
        mr = float(np.exp(axes[0][xi[-1]] - axes[0][xi[0]]))
        ur = float(np.exp(axes[1][yi[-1]] - axes[1][yi[0]]))
        out.append((k, bool(reg[ci, cj]), mr, ur, float(reg.mean())))
    return out


def intersect_one(meta, sample, idx, axes, alpha, q=HDR):
    """Everything about one configuration's intersection across angles."""
    dens = [kde_on_grid(sample[i], axes) for i in idx]
    masks = [hdr_mask(d, q) for d in dens]
    inter = np.ones_like(masks[0])
    for m in masks:
        inter &= m
    fused = combine(dens, "fuse", alpha)
    fmask = hdr_mask(fused, q)

    i0 = idx[0]
    truth = np.log([meta["m_gt"][i0], meta["mu_gt"][i0]])
    ci, cj = truth_cell(axes, truth)

    per_angle_hit = [bool(m[ci, cj]) for m in masks]
    # mean pairwise overlap, as a share of the smaller of the two regions:
    # how much the angles agree with each other at all
    ov = []
    for a, b in itertools.combinations(masks, 2):
        both = float((a & b).sum())
        small = float(min(a.sum(), b.sum()))
        ov.append(both / small if small else 0.0)

    return dict(
        dens=dens, masks=masks, inter=inter, fused=fused, fmask=fmask,
        truth=truth, cell=(ci, cj),
        n_angles=len(masks),
        n_hit=int(sum(per_angle_hit)),
        per_angle_hit=per_angle_hit,
        inter_empty=bool(inter.sum() == 0),
        inter_area=float(inter.mean()),
        inter_has_truth=bool(inter[ci, cj]),
        bounds=None,          # filled by report_intersection, which has axes
        fused_has_truth=bool(fmask[ci, cj]),
        fused_area=float(fmask.mean()),
        mean_overlap=float(np.mean(ov)) if ov else float("nan"),
        depth=depth_curve(masks, axes, truth, (ci, cj)),
    )


def intersection_bounds(res, axes):
    """The plausible range of mass and of friction, given every angle.

    The smallest and largest value each coordinate takes anywhere in the
    intersection -- the MARGINAL range, which is what "what masses are still
    possible once all ten angles have had their say" asks for.

    It is not a box of jointly plausible pairs. The intersection is usually
    not rectangular, so the corners of this range can be outside it: a mass
    at the low end and a friction at the high end may each be possible while
    that COMBINATION is not. The figure draws the box dashed for that
    reason, and the region itself stays the thing to read.

    Values come back in kg and mu, and in the log coordinates the grid uses.
    Resolution is one grid cell, so they are quantised to the grid.
    """
    if res["inter_empty"]:
        return None
    xi = np.where(res["inter"].any(1))[0]
    yi = np.where(res["inter"].any(0))[0]
    lm, hm = float(axes[0][xi[0]]), float(axes[0][xi[-1]])
    lu, hu = float(axes[1][yi[0]]), float(axes[1][yi[-1]])
    return dict(log_m=(lm, hm), log_mu=(lu, hu),
                m=(float(np.exp(lm)), float(np.exp(hm))),
                mu=(float(np.exp(lu)), float(np.exp(hu))))


def _draw_intersection(ax, res, axes, space, q, member_word, cols):
    """Draw one panel, in log coordinates or in the original units.

    "linear" is not the same picture with relabelled ticks. The density
    lives on a grid that is uniform in log(m) and log(mu), so in kilograms
    and mu the cells have unequal widths and the regions genuinely change
    shape -- wider at the heavy end, narrower at the light end. Rather than
    resample onto a linear grid (which would blur the region boundaries
    that are the whole point here), the same cell edges are passed to
    matplotlib as non-uniform coordinates, which contour and pcolormesh
    both accept. Nothing is interpolated and the mask boundaries stay
    exact; only the axis mapping changes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    if space == "log":
        xs, ys = axes[0], axes[1]
        t = res["truth"]
        xlab, ylab = "log mass", "log friction"
    else:
        xs, ys = np.exp(axes[0]), np.exp(axes[1])
        t = np.exp(res["truth"])
        xlab, ylab = "mass [kg]", "friction mu"

    f = res["fused"]
    floor = max(f.max() * 1e-6, 1e-300)
    ax.pcolormesh(xs, ys, np.maximum(f.T, floor), cmap="Greys", alpha=0.75,
                  norm=LogNorm(vmin=floor, vmax=max(f.max(), floor * 10)),
                  shading="auto")

    for m, c in zip(res["masks"], cols):
        ax.contour(xs, ys, m.T.astype(float), levels=[0.5], colors=[c],
                   linewidths=1.0, alpha=0.9)

    if not res["inter_empty"]:
        ax.contourf(xs, ys, res["inter"].T.astype(float), levels=[0.5, 1.5],
                    colors=["#d62728"], alpha=0.55, hatches=["///"])
        ax.contour(xs, ys, res["inter"].T.astype(float), levels=[0.5],
                   colors=["#d62728"], linewidths=2.0)

    ax.contour(xs, ys, res["fmask"].T.astype(float), levels=[0.5],
               colors=["#1f77b4"], linewidths=1.8, linestyles="--")

    # the marginal range of each coordinate over the intersection
    bnd = intersection_bounds(res, axes)
    if bnd is not None:
        key = "log_m" if space == "log" else "m"
        keyu = "log_mu" if space == "log" else "mu"
        (bx0, bx1), (by0, by1) = bnd[key], bnd[keyu]
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0,
                               fill=False, ec="#2ca02c", lw=1.6, ls=(0, (6, 3)),
                               zorder=4))
        for v in (bx0, bx1):
            ax.axvline(v, color="#2ca02c", lw=0.7, ls=":", alpha=0.6,
                       zorder=1)
        for v in (by0, by1):
            ax.axhline(v, color="#2ca02c", lw=0.7, ls=":", alpha=0.6,
                       zorder=1)

    ax.plot(t[0], t[1], marker="*", ms=20, mfc="#ffd400", mec="k", mew=1.2,
            ls="none", zorder=5)
    mp, _pm = readout(res["fused"], axes)
    if space != "log":
        mp = np.exp(mp)
    ax.plot(mp[0], mp[1], marker="x", ms=11, color="#1f77b4", mew=2.5,
            ls="none", zorder=5)

    # The grid is shared by every configuration so densities stay
    # comparable, which makes it far wider than any one of them needs. Zoom
    # the AXES (not the grid) to the union of the regions plus the truth.
    union = np.zeros_like(res["inter"])
    for m in res["masks"]:
        union |= m
    union |= res["fmask"]
    xi = np.where(union.any(1))[0]
    yi = np.where(union.any(0))[0]
    if xi.size and yi.size:
        x0, x1 = xs[xi[0]], xs[xi[-1]]
        y0, y1 = ys[yi[0]], ys[yi[-1]]
        x0, x1 = min(x0, t[0]), max(x1, t[0])
        y0, y1 = min(y0, t[1]), max(y1, t[1])
        mx = max(0.12 * (x1 - x0), 1e-3 * max(abs(x1), 1.0))
        my = max(0.12 * (y1 - y0), 1e-3 * max(abs(y1), 1.0))
        lo_x = x0 - mx if space == "log" else max(x0 - mx, 0.0)
        lo_y = y0 - my if space == "log" else max(y0 - my, 0.0)
        ax.set_xlim(lo_x, x1 + mx)
        ax.set_ylim(lo_y, y1 + my)

    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [
        Line2D([], [], color=cols[len(cols) // 2], lw=1.0,
               label="each %s's %.0f%% region" % (member_word, 100 * q))]
    if not res["inter_empty"]:
        handles.append(
            Patch(facecolor="#d62728", alpha=0.40, edgecolor="#d62728",
                  label="intersection of all %ss" % member_word))
    ax.legend(handles=handles + [
        Line2D([], [], color="#1f77b4", lw=1.8, ls="--",
               label="product's %.0f%% region" % (100 * q)),
        Line2D([], [], color="k", marker="*", mfc="#ffd400", ms=14, ls="none",
               label="ground truth"),
        Line2D([], [], color="#1f77b4", marker="x", ms=9, mew=2, ls="none",
               label="product MAP"),
    ] + ([] if res["inter_empty"] else [
        Line2D([], [], color="#2ca02c", lw=1.6, ls=(0, (6, 3)),
               label="range of each value over the intersection")]),
        loc="best", fontsize=8, framealpha=0.9)


def nonpositive_fraction(all_samples):
    """Share of draws with a non-positive mass or mu, per variant.

    Not a plotting detail: mass and friction cannot be negative, so these
    draws are the model placing probability on the impossible. Whatever is
    done with them downstream, the posterior being scored is really the
    model's posterior RENORMALISED over the physically possible part, and
    how much was renormalised away belongs in the report.
    """
    out = {}
    for name, s in all_samples.items():
        f = np.asarray(s, float).reshape(-1, 2)
        ok = np.isfinite(f).all(1) & (f > 0).all(1)
        out[name] = 1.0 - float(ok.sum()) / max(len(f), 1)
    return out


# =============================================================================
# NEW: one session, one variant
# =============================================================================
def session_figure(samples, angles, m_gt, mu_gt, out_dir, stem, title,
                   q=HDR, alpha=1.0, spaces=("log", "linear"), trials=None):
    """samples: list of (n_z, 2) arrays, one per push, in push order;
    angles: push angle [deg] of each. Writes <out_dir>/<stem>_<space>.png and
    returns the intersect_one() result (with 'bounds')."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    S = np.asarray(samples, dtype=float)                      # (P, n_z, 2)
    P = len(S)
    meta = dict(m_gt=np.full(P, float(m_gt)), mu_gt=np.full(P, float(mu_gt)))
    axes = log_grid([S], np.array([[m_gt, mu_gt]], float))
    res = intersect_one(meta, S, list(range(P)), axes, alpha, q)
    res["bounds"] = intersection_bounds(res, axes)
    os.makedirs(out_dir, exist_ok=True)
    cols = plt.cm.viridis(np.linspace(0, 1, max(P, 2)))
    if res["inter_empty"]:
        verdict = "intersection EMPTY"
    elif res["inter_has_truth"]:
        verdict = "truth IS in the intersection"
    else:
        verdict = "truth NOT in the intersection"
    bnd = res["bounds"]
    for space in spaces:
        fig, ax = plt.subplots(figsize=(9.4, 6.4))
        _draw_intersection(ax, res, axes, space, q, "angle", cols)
        hand = [Line2D([], [], color=c, lw=1.6,
                       label=("%+.0f deg" % a) + (" (T%s)" % trials[k] if trials else "")
                             + ("   holds truth" if hit else "   misses"))
                for k, (c, a, hit) in enumerate(zip(cols, angles, res["per_angle_hit"]))]
        fig.legend(handles=hand, loc="center right", fontsize=8, title="push angle",
                   title_fontsize=9, frameon=False)
        ax.set_title("%s\n%s   (%d/%d angles' own %.0f%% regions hold the truth)%s"
                     % (title, verdict, res["n_hit"], res["n_angles"], 100 * q,
                        "" if space == "log" else "   [linear axes]"), fontsize=10)
        if bnd is None:
            cap = ("Intersection is empty: no (mass, friction) is plausible under all %d "
                   "push angles at once." % P)
        else:
            cap = ("Still plausible once all %d push angles agree:  mass %.4f to %.4f kg  |  "
                   "friction %.4f to %.4f   (truth m %.4g kg, mu %.4g). The box gives each "
                   "range separately; the hatched region is the jointly plausible set."
                   % (P, bnd["m"][0], bnd["m"][1], bnd["mu"][0], bnd["mu"][1], m_gt, mu_gt))
        fig.tight_layout(rect=(0, 0.075, 0.80, 1))
        fig.text(0.01, 0.012, cap, ha="left", va="bottom", fontsize=8, wrap=True)
        fig.savefig(os.path.join(out_dir, "%s_%s.png" % (stem, space)), dpi=120)
        plt.close(fig)
    return res