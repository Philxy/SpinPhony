"""
Mode-resolved temperatures of the bare dynamics (needs occupation_snapshots_bare.npz, written by SpinPhony.py with --snapshots K), PRB style
(python/pub_style.py, the style of the G_mp temperature plot).

    python python/plot_mode_temperatures.py RUN_DIR [--compare OTHER_RUN_DIR] [--times 0 1 5 20 100 250] [--curve_fraction 0.2] [--out DIR]

Mode temperature  T_mode = E / (k_B ln(1 + 1/n))  from the occupation n of the mode alone, i.e. the effective temperature for mu = 0 (the magnon
chemical potential is NOT included; low-energy magnons therefore come out too hot while mu grows). Gamma and modes below 0.2 meV are excluded.
Figures (in --out, default RUN_DIR/figures_modeT):
  mode_T_hist            histograms (linear counts, y axis cut where the t > 0 histograms end; the t = 0 spike runs off the top) of the magnon and phonon
                         mode temperatures; with --compare the second run dashed
  mode_T_vs_E_magnons / mode_T_vs_E_phonons   every mode as a dot, energy vs T_mode, one wide panel per time, stacked, shared axes
  mode_T_band_magnons    magnon band along Gamma-H-N-Gamma-P-H as a line coloured by the local mode temperature, one curve per time (cubic interpolation of the grid onto the exact path) stacked with an
                         scaled so that one curve takes --curve_fraction of the plot height, labelled with the time
"""
import argparse
import itertools
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pub_style  # noqa: F401

KB = 0.08617333262
ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--compare", default=None)
ap.add_argument("--times", type=float, nargs="+", default=[0, 1, 5, 20, 100, 250])
ap.add_argument("--out", default=None)
ap.add_argument("--curve_fraction", type=float, default=0.23,
                help="fraction of the total plot height taken by ONE band curve (0.25 = a quarter, 1/n_times = no overlap); the energy of each curve is "
                     "scaled to that height and the curves are stacked with equal spacing")
ap.add_argument("--ymax", type=float, default=None, help="upper limit of the histogram counts (default per panel: 1.15 x the tallest t > 0 histogram bin)")
ap.add_argument("--npath", type=int, default=160, help="points per path segment of the interpolated band curves")
ap.add_argument("--interp_order", type=int, default=3, help="spline order of the interpolation of E and T_mode on the path (1 = linear, 3 = cubic)")
ap.add_argument("--T_order", type=int, default=1, help="interpolation order of the mode temperature on the path (1 = linear, no ringing)")
ap.add_argument("--smooth_T", type=float, default=0.07,
                help="Gaussian smoothing length of the mode temperature along the path in units of 2 pi/a (0 = none); suppresses the grid-to-grid scatter of the low-energy modes")
ap.add_argument("--band_times", type=float, nargs="+", default=[0, 1, 2, 5, 10, 20, 30, 40, 50, 75, 100, 250],
                help="times (ps) of the stacked band curves in the combined magnon figure")
ap.add_argument("--scatter_times", type=float, nargs="+", default=[0, 5, 50, 100, 250],
                help="times (ps) of the stacked energy-vs-temperature panels in the combined magnon figure")
ap.add_argument("--combined_size", type=float, nargs=2, default=[7.0, 4.2], metavar=("W", "H"), help="size (inches) of the combined figure (two columns: 7.0 in)")
ap.add_argument("--band_lw", type=float, default=2.0, help="line width (pt) of the coloured band curves")
ap.add_argument("--band_fraction", type=float, default=0.30,
                help="--curve_fraction of the band panel (a) of the combined figure (larger = curves closer together, more overlap)")
ap.add_argument("--no_letters", action="store_true", help="no (a)/(b) panel letters in the combined figure")
ap.add_argument("--ecut", type=float, default=0.2)
a = ap.parse_args()

TCOL = {"mag": "#D55E00", "ph": "#0072B2"}


def load(run):
    z = np.load(os.path.join(run, "occupation_snapshots_bare.npz"))
    return {k: z[k] for k in z.files}


def mode_T(E, n):
    with np.errstate(divide="ignore", invalid="ignore"):
        T = E / (KB * np.log1p(1.0 / n))
    T[(n <= 0) | ~np.isfinite(T)] = np.nan
    return T


def pick(z, times):
    t = z["time_ps"]
    out = []
    for x in times:
        i = int(np.argmin(np.abs(t - x)))
        if i not in out:
            out.append(i)
    return out


def resample(z, times):
    """occupations at exactly the requested times: the snapshots are log-spaced in time, in between ln(n) of every mode is interpolated with a
    monotone cubic (PCHIP) in t, so that round times (10, 25, 50, 100 ps ...) can be shown"""
    from scipy.interpolate import PchipInterpolator
    ts = z["time_ps"]
    want = np.array(sorted(set(float(min(max(t, ts.min()), ts.max())) for t in times)))
    if np.any(np.array(times) > ts.max() + 1e-9):
        print(f"note: times beyond the last snapshot ({ts.max():g} ps) are clipped to it")
    exact = {int(np.argmin(np.abs(ts - t))) for t in want if np.min(np.abs(ts - t)) < 1e-9}
    new = dict(z)
    for key in ("n_mag", "n_phon"):
        arr = z[key].astype(np.float64)
        lnn = np.log(np.maximum(arr, 1e-30))
        f = PchipInterpolator(ts, lnn, axis=0)
        res = np.exp(f(want))
        res[:, (arr.max(axis=0) <= 0)] = 0.0                       # modes that are never occupied (excluded Gamma point)
        for k, t in enumerate(want):
            j = int(np.argmin(np.abs(ts - t)))
            if abs(ts[j] - t) < 1e-9:
                res[k] = arr[j]
        new[key] = res.astype(np.float32)
    new["time_ps"] = want
    return new


Z = resample(load(a.run), a.times)
Z2 = resample(load(a.compare), a.times) if a.compare else None
out = a.out or os.path.join(a.run, "figures_modeT")
os.makedirs(out, exist_ok=True)
sel = pick(Z, a.times)
gi = int(Z["gamma_idx"])
Em, Ep = Z["w_mag"][:, 0], Z["w_phon"]
nq = len(Em)
keep_m = (Em > a.ecut) & (np.arange(nq) != gi)
keep_p = (Ep > a.ecut) & (np.arange(nq)[:, None] != gi)
tag = lambda z, i: f"{z['time_ps'][i]:g} ps"
T_init = max(float(Z["T_mag_init"]), float(Z["T_phon_init"]))


def T_of(z, i):
    Tm = mode_T(z["w_mag"][:, 0], z["n_mag"][i][:, 0].astype(float))
    Tp = np.stack([mode_T(z["w_phon"][:, b], z["n_phon"][i][:, b].astype(float)) for b in range(z["w_phon"].shape[1])], 1)
    Tm[~keep_m] = np.nan
    Tp[~keep_p] = np.nan
    return Tm, Tp


cm_t = plt.get_cmap("viridis")
tcol = [cm_t(0.95 * j / max(1, len(sel) - 1)) for j in range(len(sel))]
TM = {i: T_of(Z, i) for i in sel}

# ---------------------------------------------------------------- histograms: one panel per time, magnons and phonons in the same panel
# fraction of the modes of each species per bin (the phonons have 3 branches, i.e. 3x more modes), common T axis, stacked panels
runs_h = [(Z, "-", 1.0)] + ([(Z2, (0, (4, 1.5, 1, 1.5)), 0.6)] if Z2 is not None else [])
Tall_h = np.concatenate([np.concatenate([T[np.isfinite(T)] for T in (T_of(zz, i)[0], T_of(zz, i)[1].ravel())]) for zz, _, _ in runs_h for i in pick(zz, a.times)])
lo_h, hi_h = np.percentile(Tall_h, [0.05, 99.95])
pad_h = 0.05 * (hi_h - lo_h)
bins_h = np.linspace(max(0.0, lo_h - pad_h), hi_h + pad_h, 81)
nh = len(sel)
fig, axh = plt.subplots(nh, 1, figsize=(3.4, 0.85 * nh + 0.8), sharex=True)
axh = np.atleast_1d(axh)
tall_h = 0.0
hist_data = []
for j, i in enumerate(sel):
    Tm, Tp = T_of(Z, i)
    row = []
    for T in (Tm, Tp.ravel()):
        T = T[np.isfinite(T)]
        hh, _ = np.histogram(T, bins=bins_h)
        row.append(hh / max(len(T), 1))
    hist_data.append(row)
    if Z["time_ps"][i] > 0:
        tall_h = max(tall_h, max(r.max() for r in row))
for j, i in enumerate(sel):
    for zz, ls, al in runs_h:
        k_ = pick(zz, a.times)[j] if j < len(pick(zz, a.times)) else None
        if k_ is None:
            continue
        Tm, Tp = T_of(zz, k_)
        for T, col, lab in ((Tm, TCOL["mag"], "Magnons"), (Tp.ravel(), TCOL["ph"], "Phonons")):
            T = T[np.isfinite(T)]
            hh, _ = np.histogram(T, bins=bins_h)
            hh = hh / max(len(T), 1)
            if zz is Z:
                axh[j].fill_between(bins_h[:-1], hh, step="post", color=col, alpha=0.30, lw=0)
            axh[j].step(bins_h[:-1], hh, where="post", color=col, ls=ls, lw=1.0, alpha=al, label=lab if (j == 0 and zz is Z) else None)
    axh[j].set_ylim(0, a.ymax or 1.15 * tall_h)                    # the t = 0 spikes run off the top
    axh[j].set_yticks([])
    axh[j].text(0.70, 0.78, tag(Z, i), transform=axh[j].transAxes, ha="center", va="top", fontsize=7)
    if j < nh - 1:
        axh[j].tick_params(axis="x", which="both", bottom=False, top=False)
axh[0].legend(frameon=False, loc="upper left", fontsize=7, ncol=2, handlelength=1.4, borderaxespad=0.2)
axh[-1].set_xlim(bins_h[0], bins_h[-1])
axh[-1].tick_params(axis="x", which="both", direction="out", top=False)
axh[-1].set_xlabel("Temperature (K)")
fig.text(0.02, 0.5, "Fraction of modes", rotation="vertical", va="center", ha="left", fontsize=10)
fig.tight_layout(pad=0.3, h_pad=0.15, rect=[0.07, 0, 1, 1])
fig.savefig(os.path.join(out, "mode_T_hist.pdf")); fig.savefig(os.path.join(out, "mode_T_hist.png")); plt.close(fig)

# ---------------------------------------------------------------- energy vs mode temperature: stacked wide panels
allT = np.concatenate([np.concatenate([TM[i][0][keep_m], TM[i][1][keep_p]]) for i in sel])
lo, hi = np.nanpercentile(allT, [0.05, 99.95])
pad = 0.09 * (hi - lo)
for name, E, Tsel, col in (("Magnons", lambda: [(Em[keep_m], TM[i][0][keep_m]) for i in sel], None, TCOL["mag"]),
                           ("Phonons", lambda: [(Ep[keep_p], TM[i][1][keep_p]) for i in sel], None, TCOL["ph"])):
    data = E()
    n = len(sel)
    fig, ax = plt.subplots(n, 1, figsize=(10/2.5, 1/2.5 * n + 0.7), sharex=True, sharey=True)
    ax = np.atleast_1d(ax)
    for j, (x, y) in enumerate(data):
        ax[j].scatter(x, y, s=0.8, alpha=0.3, color=col, linewidths=0, rasterized=True)
        ax[j].hlines(np.nanmean(y), np.nanmin(x), np.nanmax(x), color="k", lw=0.2, zorder=5)      # average mode temperature (mean of T_mode over all modes shown)
        ax[j].set_ylim(lo - pad, hi + pad)
        ax[j].set_yticks([300,600])
        ax[j].text(0.98, 0.5, tag(Z, sel[j]), transform=ax[j].transAxes, ha="right", va="center", fontsize=7)
    xmax = max(float(np.max(d[0])) for d in data)
    ax[0].set_xlim(-0.05 * xmax, 1.05 * xmax)                          # 5 % margin below zero and above the highest energy
    ax[-1].set_xlabel(f"{name[:-1]} energy (meV)")
    ax[-1].tick_params(axis="x", which="both", direction="out", top=False)          # only the bottom panel: x ticks point outwards
    for ax_ in ax[:-1]:
        ax_.tick_params(axis="x", which="both", bottom=False, top=False)       # no x ticks at all in the panels above
    fig.text(0.02, 0.5, "Temperature (K)", rotation="vertical", va="center", ha="left", fontsize=10)
    fig.tight_layout(pad=0.3, h_pad=0.15, rect=[0.07, 0, 1, 1])
    fig.savefig(os.path.join(out, f"mode_T_vs_E_{name}.pdf")); fig.savefig(os.path.join(out, f"mode_T_vs_E_{name}.png")); plt.close(fig)

# ---------------------------------------------------------------- magnon band along the cubic-bcc path, stacked, coloured by T
mesh = Z["mesh"].astype(float)
B = Z["reciprocal_lattice"]
fold = Z["q_grid"] / mesh
fold = fold - np.round(fold)
V = abs(np.linalg.det(np.linalg.inv(B).T))
alen = (2.0 * V) ** (1.0 / 3.0)
qn = (fold @ B) * alen                                           # q in units of 2 pi / a
G0, H_, N_, P_ = np.zeros(3), np.array([1.0, 0, 0]), np.array([0.5, 0.5, 0]), np.array([0.5, 0.5, 0.5])
PATH = [("$\\Gamma$", G0, "H", H_), ("H", H_, "N", N_), ("N", N_, "$\\Gamma$", G0), ("$\\Gamma$", G0, "P", P_), ("P", P_, "H", H_)]
# dense path: evaluate E and T_mode on the exact lines of the bcc path by cubic interpolation of the periodic grid (smooth curves, no
# jitter from grid points that lie slightly off the line)
from scipy.ndimage import map_coordinates

Ainv = np.linalg.inv(B)
qgrid = Z["q_grid"].astype(int)


def to_cube(v):
    cube = np.zeros(tuple(mesh.astype(int)))
    cube[qgrid[:, 0], qgrid[:, 1], qgrid[:, 2]] = v
    return cube


def fill_gamma(v):
    """the excluded Gamma point (NaN) is replaced by the mean of its neighbours so that it does not poison the interpolation"""
    v = v.copy()
    g = qgrid[gi]
    nb = []
    for ax_ in range(3):
        for sgn in (1, -1):
            c = g.copy(); c[ax_] = (c[ax_] + sgn) % int(mesh[ax_])
            nb.append(v[np.where((qgrid == c).all(1))[0][0]])
    v[gi] = np.nanmean(nb)
    return v


xs_l, frac_l, ticks, x0 = [], [], [(0.0, "$\\Gamma$")], 0.0
for na, A_, nb, B_ in PATH:
    seg = np.linalg.norm(B_ - A_)
    t = np.linspace(0.0, 1.0, a.npath)
    qcube = A_[None] + t[:, None] * (B_ - A_)[None]                  # in 2 pi / a
    frac_l.append((qcube / alen) @ Ainv)                              # fractional coordinates of the reciprocal primitive basis
    xs_l.append(x0 + t * seg)
    x0 += seg
    ticks.append((x0, nb))
xs = np.concatenate(xs_l)
coords = (np.concatenate(frac_l) * mesh[None]).T                      # grid index space, periodic


def on_path(v, order=None):
    return map_coordinates(to_cube(v), coords, order=a.interp_order if order is None else order, mode="grid-wrap")


Edense = on_path(Em)                                                   # the dispersion itself is smooth: cubic


def T_on_path(Tgrid):
    """Temperature along the path. Linear interpolation of the inverse temperature (no overshoot, no ringing between the grid points) and an
    optional Gaussian smoothing along each path segment (--smooth_T, in units of 2 pi/a) that removes the grid-to-grid scatter of the low-energy modes
    (few resonant channels, see the dots in mode_T_vs_E); the result stays within the range of the grid values"""
    from scipy.ndimage import gaussian_filter1d
    inv = on_path(fill_gamma(1.0 / Tgrid), order=a.T_order)
    if a.smooth_T > 0:
        out = np.empty_like(inv)
        lo_i = 0
        for xs_seg in xs_l:                                            # smooth within each segment only (the path turns at the vertices)
            hi_i = lo_i + len(xs_seg)
            seg_len = xs_seg[-1] - xs_seg[0]
            out[lo_i:hi_i] = gaussian_filter1d(inv[lo_i:hi_i], a.smooth_T / seg_len * (len(xs_seg) - 1), mode="nearest")
            lo_i = hi_i
        inv = out
    T = 1.0 / np.maximum(inv, 1e-9)
    ok = np.isfinite(Tgrid)
    return np.clip(T, Tgrid[ok].min(), Tgrid[ok].max())


Tdense = {i: T_on_path(TM[i][0]) for i in sel}
Tpath = np.concatenate([Tdense[i] for i in sel])
vlo, vhi = np.nanpercentile(Tpath, 1), min(np.nanpercentile(Tpath, 99.5), 1.08 * max(float(Z['T_mag_init']), float(Z['T_phon_init'])))   # hot low-energy tail saturates
norm = Normalize(vmin=vlo, vmax=vhi)
n = len(sel)
Emax = float(np.nanmax(Edense))
step = (1.0 / a.curve_fraction - 1.0) / max(1, len(sel) - 1)            # spacing between the curves in units of one curve height
fig, ax = plt.subplots(figsize=(8/2.52, 6/2.52))
lc_last = None
for j in reversed(range(n)):                                       # later times first (behind), earlier times in front
    off = j * step
    y = Edense / Emax + off
    Tj = Tdense[sel[j]]
    pts = np.column_stack([xs, y])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    Tseg = 0.5 * (Tj[:-1] + Tj[1:])
    ok = np.isfinite(Tseg)
    lc = LineCollection(segs[ok], cmap="coolwarm", norm=norm, linewidths=a.band_lw, zorder=3 + (n - j))
    lc.set_array(Tseg[ok])
    ax.add_collection(lc); lc_last = lc
    ax.text(-0.012 * x0, off + float(Edense[0]) / Emax, tag(Z, sel[j]), fontsize=7, va="center", ha="right", clip_on=False)      # time at the start of each curve
ax.set_xlim(0, x0)
ax.set_ylim(-0.03, 1.03 + (n - 1) * step)
ax.set_xticks([t for t, _ in ticks]); ax.set_xticklabels([nm for _, nm in ticks])
for t, _ in ticks[1:-1]:
    ax.axvline(t, color="0.75", lw=0.5, zorder=0)
ax.set_yticks([])                                                  # the energy axis is offset per curve: no numbers, the time labels mark the curves
cb = fig.colorbar(lc_last, ax=ax, orientation="horizontal", location="top", pad=0.015, fraction=0.035, aspect=28)
cb.set_label("Temperature (K)", fontsize=9)
cb.ax.tick_params(labelsize=7)
cb.ax.xaxis.set_label_position("top")
fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(out, "mode_T_band_magnons.pdf")); fig.savefig(os.path.join(out, "mode_T_band_magnons.png")); plt.close(fig)

# ---------------------------------------------------------------- combined figure: (a) stacked magnon band curves, (b) stacked energy-vs-temperature panels
raw = load(a.run)
Zb, Zs = resample(raw, a.band_times), resample(raw, a.scatter_times)
sel_b, sel_s = pick(Zb, a.band_times), pick(Zs, a.scatter_times)
Tm_b = {i: T_on_path(T_of(Zb, i)[0]) for i in sel_b}
TMs = {i: T_of(Zs, i) for i in sel_s}
Tp_b = np.concatenate([Tm_b[i] for i in sel_b])
norm_b = Normalize(vmin=np.nanpercentile(Tp_b, 1), vmax=min(np.nanpercentile(Tp_b, 99.5), 1.08 * max(float(Z["T_mag_init"]), float(Z["T_phon_init"]))))
nb, ns = len(sel_b), len(sel_s)
step_b = (1.0 / a.band_fraction - 1.0) / max(1, nb - 1)

figc = plt.figure(figsize=tuple(a.combined_size))
gs = figc.add_gridspec(1, 2, width_ratios=[1.0, 1.10], wspace=0.36, left=0.075, right=0.945, top=0.955, bottom=0.14)
gsL = gs[0, 1].subgridspec(1, 2, width_ratios=[1.0, 0.045], wspace=0.06)         # band panel with its colour bar directly at the right
axL = figc.add_subplot(gsL[0, 0])
cax = figc.add_subplot(gsL[0, 1])
lcb = None
for j in reversed(range(nb)):
    off = j * step_b
    pts = np.column_stack([xs, Edense / Emax + off])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    Tj = Tm_b[sel_b[j]]
    Tseg = 0.5 * (Tj[:-1] + Tj[1:])
    okb = np.isfinite(Tseg)
    lc = LineCollection(segs[okb], cmap="coolwarm", norm=norm_b, linewidths=a.band_lw, zorder=3 + (nb - j))
    lc.set_array(Tseg[okb])
    axL.add_collection(lc); lcb = lc
    axL.text(-0.012 * x0, off + float(Edense[0]) / Emax, tag(Zb, sel_b[j]), fontsize=7, va="center", ha="right", clip_on=False)
axL.set_xlim(0, x0)
axL.set_ylim(-0.03, 1.03 + (nb - 1) * step_b)
axL.set_xticks([t for t, _ in ticks]); axL.set_xticklabels([nm for _, nm in ticks])
for t, _ in ticks[1:-1]:
    axL.axvline(t, color="0.75", lw=0.5, zorder=0)
axL.set_yticks([])
cbc = figc.colorbar(lcb, cax=cax, orientation="vertical")
cax.yaxis.set_ticks_position("right"); cax.yaxis.set_label_position("right")
cbc.set_label("Temperature (K)", fontsize=9)
cax.tick_params(labelsize=7)

sub = gs[0, 0].subgridspec(ns, 1, hspace=0.0)
axR = []
for j in range(ns):
    axR.append(figc.add_subplot(sub[j, 0], sharex=axR[0] if axR else None, sharey=axR[0] if axR else None))
allT_s = np.concatenate([np.concatenate([TMs[i][0][keep_m], TMs[i][1][keep_p]]) for i in sel_s])
lo_s, hi_s = np.nanpercentile(allT_s, [0.05, 99.95])
pad_s = 0.06 * (hi_s - lo_s)
xmax_s = float(Em[keep_m].max())
for j, i in enumerate(sel_s):
    xj, yj = Em[keep_m], TMs[i][0][keep_m]
    axR[j].scatter(xj, yj, s=0.8, alpha=0.3, color=TCOL["mag"], linewidths=0, rasterized=True)
    axR[j].hlines(np.nanmean(yj), np.nanmin(xj), np.nanmax(xj), color="k", lw=0.2, zorder=5)
    axR[j].set_ylim(lo_s - pad_s, hi_s + pad_s)
    axR[j].text(0.98, 0.5, tag(Zs, i), transform=axR[j].transAxes, ha="right", va="center", fontsize=7)
    if j < ns - 1:
        axR[j].tick_params(axis="x", which="both", bottom=False, top=False)
axR[0].set_xlim(-0.05 * xmax_s, 1.05 * xmax_s)
axR[-1].tick_params(axis="x", which="both", direction="out", top=False)
axR[-1].set_xlabel("Magnon energy (meV)")
axR[ns // 2].set_ylabel("Temperature (K)")
if not a.no_letters:                                                   # panel letters at the top-left of each column, outside the axes
    figc.canvas.draw()
    figc.text(axR[0].get_position().x0 - 0.06, 0.995, "(a)", va="top", ha="left", fontsize=10)      # energy vs temperature stack (left)
    figc.text(axL.get_position().x0 - 0.075, 0.995, "(b)", va="top", ha="left", fontsize=10)         # stacked band with colour bar (right)
figc.tight_layout()
figc.savefig(os.path.join(out, "mode_T_magnons_combined.pdf")); figc.savefig(os.path.join(out, "mode_T_magnons_combined.png")); plt.close(figc)
print(f"times {[round(float(Z['time_ps'][i]), 3) for i in sel]}; {len(xs)} interpolated path points; figures in {out}")
