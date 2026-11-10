"""
Mode-resolved temperatures of the bare dynamics (needs occupation_snapshots_bare.npz, written by SpinPhony.py with --snapshots K), PRB style
(python/pub_style.py, the style of the G_mp temperature plot).

    python python/plot_mode_temperatures.py RUN_DIR [--compare OTHER_RUN_DIR] [--times 0 1 5 20 100 250] [--offset 30] [--out DIR]

Mode temperature  T_mode = E / (k_B ln(1 + 1/n))  from the occupation n of the mode alone, i.e. the effective temperature for mu = 0 (the magnon
chemical potential is NOT included; low-energy magnons therefore come out too hot while mu grows). Gamma and modes below 0.2 meV are excluded.
Figures (in --out, default RUN_DIR/figures_modeT):
  mode_T_hist            histograms (linear counts, y axis cut where the t > 0 histograms end; the t = 0 spike runs off the top) of the magnon and phonon
                         mode temperatures; with --compare the second run dashed
  mode_T_vs_E_magnons / mode_T_vs_E_phonons   every mode as a dot, energy vs T_mode, one wide panel per time, stacked, shared axes
  mode_T_band_magnons    magnon band along Gamma-H-N-Gamma-P-H as a line coloured by the local mode temperature, one curve per time stacked with an
                         energy offset (--offset meV per time step), labelled with the time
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
ap.add_argument("--offset", type=float, default=30.0, help="energy offset between the stacked band curves (meV)")
ap.add_argument("--ymax", type=float, default=None, help="upper limit of the histogram counts (default per panel: 1.15 x the tallest t > 0 histogram bin)")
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


Z = load(a.run)
Z2 = load(a.compare) if a.compare else None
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
images = [(perm, np.array(sg)) for perm in itertools.permutations(range(3)) for sg in itertools.product([1, -1], repeat=3)]
tol = 0.6 / float(mesh.max())
xs, qi, ticks, x0 = [], [], [(0.0, "$\\Gamma$")], 0.0
for na, A_, nb, B_ in PATH:
    seg = np.linalg.norm(B_ - A_)
    best = {}
    for perm, sg in images:
        Ai, Bi = A_[list(perm)] * sg, B_[list(perm)] * sg
        d = Bi - Ai
        t = np.clip(((qn - Ai) @ d) / (d @ d), 0, 1)
        dist = np.linalg.norm(qn - (Ai + t[:, None] * d), axis=1)
        for q_i in np.where(dist < tol)[0]:
            if q_i not in best or dist[q_i] < best[q_i][0]:
                best[q_i] = (dist[q_i], t[q_i])
    # symmetry-equivalent grid points sit at (almost) the same t and carry identical occupations: keep one per t
    uniq = {}
    for q_i, (dist, t) in best.items():
        key = int(round(t * seg * 4000))
        if key not in uniq or dist < uniq[key][0]:
            uniq[key] = (dist, t, q_i)
    for key in sorted(uniq):
        _, t, q_i = uniq[key]
        xs.append(x0 + t * seg); qi.append(q_i)
    x0 += seg
    ticks.append((x0, nb))
xs, qi = np.array(xs), np.array(qi)
Tpath = np.concatenate([TM[i][0][qi] for i in sel])
vlo, vhi = np.nanpercentile(Tpath, [1, 99])
norm = Normalize(vmin=vlo, vmax=vhi)
n = len(sel)
fig, ax = plt.subplots(figsize=(3.4, 4.9))
lc_last = None
for j in reversed(range(n)):                                       # later times first (behind), earlier times in front
    off = j * a.offset
    y = Em[qi] + off
    Tj = TM[sel[j]][0][qi]
    pts = np.column_stack([xs, y])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    Tseg = 0.5 * (Tj[:-1] + Tj[1:])
    ok = np.isfinite(Tseg) & (np.diff(xs) < 0.6)                   # no segments over gaps (Gamma point, excluded modes)
    lc = LineCollection(segs[ok], cmap="coolwarm", norm=norm, linewidths=1.3, zorder=3 + (n - j))
    lc.set_array(Tseg[ok])
    ax.add_collection(lc); lc_last = lc
    ax.text(x0 * 1.01, off + Em[qi][np.argmax(xs)] if False else off + float(Em[qi][-1]), tag(Z, sel[j]), fontsize=7, va="center", ha="left")
ax.set_xlim(0, x0)
ax.set_ylim(-0.03 * Em.max(), Em.max() * 1.03 + (n - 1) * a.offset)
ax.set_xticks([t for t, _ in ticks]); ax.set_xticklabels([nm for _, nm in ticks])
for t, _ in ticks[1:-1]:
    ax.axvline(t, color="0.75", lw=0.5, zorder=0)
ax.set_ylabel(f"magnon energy + {a.offset:g} meV $\\times$ time index (meV)")
cb = fig.colorbar(lc_last, ax=ax, pad=0.12, fraction=0.05)
cb.set_label("mode temperature (K)", fontsize=9)
cb.ax.tick_params(labelsize=7)
fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(out, "mode_T_band_magnons.pdf")); fig.savefig(os.path.join(out, "mode_T_band_magnons.png")); plt.close(fig)
print(f"times {[round(float(Z['time_ps'][i]), 3) for i in sel]}; {len(qi)} path points; figures in {out}")
