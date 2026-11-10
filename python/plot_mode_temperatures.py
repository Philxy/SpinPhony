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
ap.add_argument("--curve_fraction", type=float, default=0.2,
                help="fraction of the total plot height taken by ONE band curve (0.25 = a quarter, 1/n_times = no overlap); the energy of each curve is "
                     "scaled to that height and the curves are stacked with equal spacing")
ap.add_argument("--ymax", type=float, default=None, help="upper limit of the histogram counts (default per panel: 1.15 x the tallest t > 0 histogram bin)")
ap.add_argument("--npath", type=int, default=160, help="points per path segment of the interpolated band curves")
ap.add_argument("--interp_order", type=int, default=3, help="spline order of the interpolation of E and T_mode on the path (1 = linear, 3 = cubic)")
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

# ---------------------------------------------------------------- histograms (linear counts)
fig, ax = plt.subplots(2, 1, figsize=(3.4, 4.3))
H = {0: [], 1: []}
Tvals = {0: [], 1: []}
for zz, ls, al in ((Z, "-", 1.0), (Z2, (0, (4, 1.5, 1, 1.5)), 0.6)):
    if zz is None:
        continue
    for i in pick(zz, a.times):
        Tm, Tp = T_of(zz, i)
        for k, T in enumerate((Tm, Tp.ravel())):
            Tvals[k].append(T[np.isfinite(T)])
lims = {k: np.percentile(np.concatenate(Tvals[k]), [0.05, 99.95]) for k in (0, 1)}
for k in (0, 1):                                                   # panel-wise x range, cut where the distributions end
    pad = 0.05 * (lims[k][1] - lims[k][0])
    lims[k] = (max(0.0, lims[k][0] - pad), lims[k][1] + pad)
bins = {k: np.linspace(lims[k][0], lims[k][1], 61) for k in (0, 1)}
tall = {0: 0.0, 1: 0.0}
for zz, ls, al in ((Z, "-", 1.0), (Z2, (0, (4, 1.5, 1, 1.5)), 0.6)):
    if zz is None:
        continue
    for j, i in enumerate(pick(zz, a.times)):
        Tm, Tp = T_of(zz, i)
        for k, T in enumerate((Tm, Tp.ravel())):
            hh, _ = np.histogram(T[np.isfinite(T)], bins=bins[k])
            ax[k].step(bins[k][:-1], hh, where="post", color=tcol[min(j, len(tcol) - 1)], ls=ls, lw=1.1, alpha=al,
                       label=tag(zz, i) if zz is Z else None)
            if zz["time_ps"][i] > 0:
                tall[k] = max(tall[k], hh.max())
for k, name in enumerate(("magnons", "phonons")):
    ax[k].set_xlim(*lims[k])
    ax[k].set_ylim(0, a.ymax or 1.15 * tall[k])                    # the t = 0 spike of the magnons runs off the top
    ax[k].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax[k].set_ylabel("number of modes")
    ax[k].set_xlabel("mode temperature (K)")
    ax[k].text(0.97, 0.93, f"({'ab'[k]}) {name}", transform=ax[k].transAxes, ha="right", va="top")
ax[0].legend(frameon=False, loc="upper left", fontsize=7, ncol=2)
fig.tight_layout(pad=0.4, h_pad=0.6)
fig.savefig(os.path.join(out, "mode_T_hist.pdf")); fig.savefig(os.path.join(out, "mode_T_hist.png")); plt.close(fig)

# ---------------------------------------------------------------- energy vs mode temperature: stacked wide panels
allT = np.concatenate([np.concatenate([TM[i][0][keep_m], TM[i][1][keep_p]]) for i in sel])
lo, hi = np.nanpercentile(allT, [0.05, 99.95])
pad = 0.06 * (hi - lo)
for name, E, Tsel, col in (("magnons", lambda: [(Em[keep_m], TM[i][0][keep_m]) for i in sel], None, TCOL["mag"]),
                           ("phonons", lambda: [(Ep[keep_p], TM[i][1][keep_p]) for i in sel], None, TCOL["ph"])):
    data = E()
    n = len(sel)
    fig, ax = plt.subplots(n, 1, figsize=(3.4, 0.78 * n + 0.65), sharex=True, sharey=True)
    ax = np.atleast_1d(ax)
    for j, (x, y) in enumerate(data):
        ax[j].scatter(x, y, s=0.8, alpha=0.3, color=col, linewidths=0, rasterized=True)
        ax[j].set_ylim(lo - pad, hi + pad)
        ax[j].text(0.98, 0.9, tag(Z, sel[j]), transform=ax[j].transAxes, ha="right", va="top", fontsize=7)
    xmax = max(float(np.max(d[0])) for d in data)
    ax[0].set_xlim(0, 1.02 * xmax)
    ax[-1].set_xlabel(f"{name[:-1]} energy (meV)")
    fig.text(0.02, 0.5, "mode temperature (K)", rotation="vertical", va="center", ha="left", fontsize=10)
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


def on_path(v):
    return map_coordinates(to_cube(v), coords, order=a.interp_order, mode="grid-wrap")


Edense = on_path(Em)


def T_on_path(Tgrid):
    """interpolate the inverse temperature (smoother than T for the steep low-energy rise) and keep the result inside the range of the grid values"""
    inv = on_path(fill_gamma(1.0 / Tgrid))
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
fig, ax = plt.subplots(figsize=(8/2.52, 8/2.52))
lc_last = None
for j in reversed(range(n)):                                       # later times first (behind), earlier times in front
    off = j * step
    y = Edense / Emax + off
    Tj = Tdense[sel[j]]
    pts = np.column_stack([xs, y])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    Tseg = 0.5 * (Tj[:-1] + Tj[1:])
    ok = np.isfinite(Tseg)
    lc = LineCollection(segs[ok], cmap="coolwarm", norm=norm, linewidths=1.3, zorder=3 + (n - j))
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
cb.set_label("mode temperature (K)", fontsize=9)
cb.ax.tick_params(labelsize=7)
cb.ax.xaxis.set_label_position("top")
fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(out, "mode_T_band_magnons.pdf")); fig.savefig(os.path.join(out, "mode_T_band_magnons.png")); plt.close(fig)
print(f"times {[round(float(Z['time_ps'][i]), 3) for i in sel]}; {len(xs)} interpolated path points; figures in {out}")
