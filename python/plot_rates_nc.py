"""
Mode-resolved magnon and phonon scattering rates (log) vs energy (linear), number-conserving and number-nonconserving channels, no ph-ph.

    python python/plot_rates_nc.py Outputs/scans/bccFe_fullbz_Tscan_20261106/bccFe_fullbz_T300K [Outputs/scans/fccNi_.../fccNi_fullbz_T300K ...] [--out DIR]

Reads path_lifetimes.csv of a --relativistic run: gamma_exch (number-conserving magnon-phonon rate) and gamma_rel (number-nonconserving, relativistic).
Points: every mode with a non-zero rate; lines: running median in energy bins (non-zero modes only). Writes <out>/rates_nc_<material>.{pdf,png}
(magnons | phonons) and rates_nc_both.{pdf,png} (rows = materials).
"""
import argparse
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker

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
NAME = {"bccFe": "bcc Fe", "fccNi": "fcc Ni"}
FLOOR = 1e-12                                  # rates below are numerical zeros of the kernel (not shown)
C_CONS, C_NC = "#1D4E89", "#C85A32"          # number-conserving: indigo, number-nonconserving: terracotta

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--out", default="Outputs/rates_nc")
ap.add_argument("--bins", type=int, default=24)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def load(path):
    d = pd.read_csv(os.path.join(path, "path_lifetimes.csv"), comment="#")
    mat = re.match(r"^(bccFe|fccNi)", os.path.basename(path.rstrip("/"))).group(1)
    return mat, d


def binned_median(E, g, nb):
    edges = np.linspace(E.min(), E.max(), nb + 1)
    idx = np.digitize(E, edges) - 1
    xc, md = [], []
    for b in range(nb):
        s = g[idx == b]
        if len(s) >= 5:
            xc.append(0.5 * (edges[b] + edges[b + 1])); md.append(np.median(s))
    return np.array(xc), np.array(md)


def panel(ax, d, particle, letter, mat):
    p = d[d.particle == particle]
    E = p.energy_meV.to_numpy(float)
    for col, c, lab in (("gamma_exch_ps-1", C_CONS, "number-conserving"), ("gamma_rel_ps-1", C_NC, "number-nonconserving")):
        g = p[col].to_numpy(float)
        ok = (g > FLOOR) & (E > 0)
        ax.scatter(E[ok], g[ok], s=0.6, color=c, alpha=0.25, lw=0, rasterized=True, zorder=2)
        if ok.sum() >= 100:
            xc, md = binned_median(E[ok], g[ok], a.bins)
            ax.plot(xc, md, "-", color=c, lw=1.3, zorder=4, label=f"{lab} ($n={ok.sum()}$)")
        else:
            ax.plot([], [], "o", ms=2, color=c, label=f"{lab} ($n={ok.sum()}$)")
            ax.plot(xc, md, "-", color="white", lw=2.6, zorder=3)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=12))
    ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlim(0, None)
    ax.set_ylim(FLOOR, None)
    ax.set_ylabel(rf"{'Magnon' if particle == 'magnon' else 'Phonon'} rate $\gamma$ (ps$^{{-1}}$)")
    ax.set_xlabel("Energy (meV)")
    ax.text(0.04, 0.05, f"({letter}) {NAME[mat]} {'magnons' if particle == 'magnon' else 'phonons'}", transform=ax.transAxes, va="bottom", ha="left")
    ax.legend(frameon=False, loc="lower right" if particle == "magnon" else "lower right", handlelength=1.5, borderaxespad=0.3, labelspacing=0.3)


data = [load(r) for r in a.runs]
for mat, d in data:
    fig, axs = plt.subplots(1, 2, figsize=(17.0 / CM, 6.0 / CM))
    panel(axs[0], d, "magnon", "a", mat); panel(axs[1], d, "phonon", "b", mat)
    fig.tight_layout(pad=0.3)
    base = os.path.join(a.out, f"rates_nc_{mat}"); fig.savefig(base + ".pdf"); fig.savefig(base + ".png", dpi=300); plt.close(fig)
    print("wrote", base)
if len(data) > 1:
    fig, axs = plt.subplots(len(data), 2, figsize=(17.0 / CM, 6.0 * len(data) / CM))
    for i, (mat, d) in enumerate(data):
        panel(axs[i, 0], d, "magnon", "ac"[i], mat); panel(axs[i, 1], d, "phonon", "bd"[i], mat)
    fig.tight_layout(pad=0.3)
    base = os.path.join(a.out, "rates_nc_both"); fig.savefig(base + ".pdf"); fig.savefig(base + ".png", dpi=300); plt.close(fig)
    print("wrote", base)


# ---- 2x2 publication figure: columns magnons | phonons, rows number-conserving (top) | number-nonconserving (bottom); Fe and Ni overlaid
COL_MAT = {"bccFe": "#1D4E89", "fccNi": "#C85A32"}
CH = (("gamma_exch_ps-1", "Number-conserving"), ("gamma_rel_ps-1", "Number-nonconserving"))
fig, axs = plt.subplots(2, 2, figsize=(17.0 / CM, 10.5 / CM), sharex="col")
for r, (col, chname) in enumerate(CH):
    for c, particle in enumerate(("magnon", "phonon")):
        ax = axs[r, c]
        lo, hi = np.inf, 0.0
        for mat, d in data:
            p = d[d.particle == particle]
            E, g = p.energy_meV.to_numpy(float), p[col].to_numpy(float)
            ok = (g > FLOOR) & (E > 0)
            if not ok.any():
                continue
            sparse = ok.sum() < 1000                      # few non-conserving modes: larger, more opaque markers
            ax.scatter(E[ok], g[ok], s=6 if sparse else 0.7, color=COL_MAT[mat], alpha=0.7 if sparse else 0.25, lw=0, rasterized=True, zorder=2)
            if ok.sum() >= 100:
                xc, md = binned_median(E[ok], g[ok], a.bins)
                ax.plot(xc, md, "-", color="white", lw=2.8, zorder=3)
                ax.plot(xc, md, "-", color=COL_MAT[mat], lw=1.4, zorder=4)
            lo, hi = min(lo, np.percentile(g[ok], 0.1)), max(hi, g[ok].max())
            ax.plot([], [], "-" if ok.sum() >= 100 else "o", ms=2.5, color=COL_MAT[mat], lw=1.4, label=f"{NAME[mat]} ($n={ok.sum()}$)")
        ax.set_yscale("log")
        ax.set_ylim(lo / 3.0, hi * 3.0)
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=12))
        ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xlim(0, None)
        if c == 0:
            ax.set_ylabel(rf"{chname} rate $\gamma$ (ps$^{{-1}}$)", fontsize=7.2)
        if r == 1:
            ax.set_xlabel(f"{'Magnon' if particle == 'magnon' else 'Phonon'} energy (meV)")
        ax.text(0.03, 0.96, "(" + "abcd"[2 * r + c] + ")" + (f" {'Magnons' if particle == 'magnon' else 'Phonons'}" if r == 0 else ""), transform=ax.transAxes, va="top", ha="left",
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
        ax.legend(frameon=False, loc=("lower left" if c == 1 else "lower right") if r == 0 else "upper right", handlelength=1.5, borderaxespad=0.3, labelspacing=0.3)
fig.tight_layout(pad=0.3, w_pad=1.0, h_pad=0.6)
base = os.path.join(a.out, "rates_nc_grid")
fig.savefig(base + ".pdf"); fig.savefig(base + ".png", dpi=300); plt.close(fig)
print("wrote", base)
