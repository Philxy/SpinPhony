"""
Supplemental PRB (two-column) figure: three-phonon scattering rate of bcc Fe vs phonon energy for several broadenings, transverse and longitudinal phonons.

    python python/pub_phph_rates.py [SCAN] [--N 40] [--sigmas 0.01 0.05 0.1 0.2 0.4] [--out Outputs/rates_pub/phph_rates]

Writes <out>_lin.{pdf,png} (linear energy, linear rate) and <out>_log.{pdf,png} (linear energy, log rate). Panels (a)-(e): one per broadening sigma, points = phonon modes
(transverse indigo, longitudinal terracotta; low opacity so that overlap builds up density); panel (f): binned median of the two polarisations for all sigma.
Polarisation: longitudinal if |e . q^|^2 > 0.5 with e from the dynamical matrices of Inputs/bccFe/grid_40x40x40.h5 (q folded into the first BZ; Gamma is dropped).
gamma_phph_ps-1 of path_lifetimes.csv (single-mode relaxation-time rate from fc3, linearised) of the runs <SCAN>/bccFe_N<N>_s<sigma>.
"""
import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conv_common as cc
import phph

serif = [f for f in ("Times New Roman", "Nimbus Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif") if any(f == x.name for x in font_manager.fontManager.ttflist)]
plt.rcParams.update({
    "text.usetex": False, "font.family": "serif", "font.serif": serif or ["serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 8.0, "legend.fontsize": 6.5, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
    "axes.linewidth": 0.65, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True, "xtick.major.size": 3.2, "ytick.major.size": 3.2,
    "xtick.minor.size": 1.8, "ytick.minor.size": 1.8, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45, "ytick.minor.width": 0.45, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
CM = 2.54
C_T, C_L = "#1D4E89", "#C85A32"

ap = argparse.ArgumentParser()
ap.add_argument("scan", nargs="?", default="Outputs/convergence/conv_20261110")
ap.add_argument("--N", type=int, default=40)
ap.add_argument("--sigmas", type=float, nargs="+", default=[0.01, 0.05, 0.1, 0.2, 0.4])
ap.add_argument("--mesh", default="Inputs/bccFe/grid_40x40x40.h5")
ap.add_argument("--alpha", type=float, default=1.0)
ap.add_argument("--bins", type=int, default=22)
ap.add_argument("--out", default="Outputs/rates_pub/phph_rates")
ap.add_argument("--size", type=float, nargs=2, default=[17.0, 9.5], metavar=("W_CM", "H_CM"))
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

h = phph.harmonic_from_h5(a.mesh)
fold = h.q_int / h.mesh
fold = fold - np.round(fold)
Q = 2 * np.pi * fold @ h.B                       # cartesian q of every mesh point in the frame of the eigenvectors


def load(sig):
    tag = f"{sig:g}"
    d = cc.load_run(os.path.join(a.scan, f"bccFe_N{a.N}_s{tag}"))
    p = d[d.particle == "phonon"].copy()
    qi, br = p.q_idx.to_numpy(int), p.branch.to_numpy(int)
    q = Q[qi]
    qn = np.linalg.norm(q, axis=1)
    e = h.eig[qi, br].real
    fl = np.where(qn > 1e-9, (e * q).sum(1) ** 2 / np.maximum(qn, 1e-12) ** 2, np.nan)
    p["L"] = fl > 0.5
    p["ok"] = np.isfinite(fl)
    p["g"] = p["gamma_phph"].to_numpy(float)
    return p[p.ok]


data = {s: load(s) for s in a.sigmas}
print("longitudinal fraction (ideal 1/3):", {s: round(float(d.L.mean()), 3) for s, d in data.items()})


def binned_median(E, g, nb, emax):
    edges = np.linspace(0, emax, nb + 1)
    idx = np.digitize(E, edges) - 1
    xc, md = [], []
    for b in range(nb):
        m = g[idx == b]
        if len(m) >= 20:
            xc.append(0.5 * (edges[b] + edges[b + 1])); md.append(np.median(m))
    return np.array(xc), np.array(md)


emax = max(d.energy_meV.max() for d in data.values())
for mode in ("lin", "log"):
    fig, axs = plt.subplots(2, 3, figsize=(a.size[0] / CM, a.size[1] / CM), sharex=True, sharey=True)
    ax_flat = axs.ravel()
    ymax = max(d.g.max() for d in data.values()) * 1.05
    for k, s in enumerate(a.sigmas):
        ax = ax_flat[k]
        d = data[s]
        for L, c in ((False, C_T), (True, C_L)):
            q = d[d.L == L]
            ok = q.g > (1e-5 if mode == "log" else -1)
            ax.scatter(q.energy_meV[ok], q.g[ok], s=0.6, color=c, alpha=a.alpha, lw=0, rasterized=True, zorder=2 + L)   # longitudinal on top
        ax.text(0.04, 0.95, f"({'abcdef'[k]}) $\\sigma={s:g}$ meV", transform=ax.transAxes, va="top", ha="left", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
    # (f): binned medians for all sigma (T solid, L dashed)
    ax = ax_flat[len(a.sigmas)]
    cols = [plt.get_cmap("viridis")(0.08 + 0.78 * i / max(1, len(a.sigmas) - 1)) for i in range(len(a.sigmas))]
    for s, c in zip(a.sigmas, cols):
        d = data[s]
        for L, ls in ((False, "-"), (True, "--")):
            q = d[d.L == L]
            x, m = binned_median(q.energy_meV.to_numpy(), q.g.to_numpy(), a.bins, emax)
            ax.plot(x, m, ls=ls, color=c, lw=1.0)
    ax.text(0.04, 0.95, f"({'abcdef'[len(a.sigmas)]}) Median", transform=ax.transAxes, va="top", ha="left", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
    h1 = [Line2D([], [], marker="o", ls="", ms=3, color=C_T, label="Transverse"), Line2D([], [], marker="o", ls="", ms=3, color=C_L, label="Longitudinal")]
    ax_flat[0].legend(handles=h1, frameon=False, loc="upper left" if mode == "lin" else "lower left", bbox_to_anchor=(0.0, 0.86) if mode == "lin" else (0.0, 0.0), handletextpad=0.2, borderaxespad=0.3, labelspacing=0.3)
    h2 = [Line2D([], [], color="0.3", ls="-", lw=1.0, label="T"), Line2D([], [], color="0.3", ls="--", lw=1.0, label="L")] + [Line2D([], [], color=c, lw=1.4, label=f"$\\sigma={s:g}$") for s, c in zip(a.sigmas, cols)]
    ax.legend(handles=h2, frameon=False, loc="upper right" if mode == "lin" else "lower left", ncol=2, handlelength=1.4, handletextpad=0.4, columnspacing=0.8, borderaxespad=0.3, labelspacing=0.25)
    for ax in ax_flat:
        ax.set_xlim(0, emax * 1.01)
        if mode == "log":
            ax.set_yscale("log")
            ax.set_ylim(1e-5, ymax * 2)
            ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=12))
            ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
            ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        else:
            ax.set_ylim(0, ymax)
    for ax in axs[1]:
        ax.set_xlabel("Phonon energy (meV)")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"Ph-ph rate $\gamma$ (ps$^{-1}$)")
    fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.5)
    base = f"{a.out}_{mode}"
    fig.savefig(base + ".pdf"); fig.savefig(base + ".png", dpi=300)
    plt.close(fig)
    print("wrote", base)
