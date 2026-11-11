"""
Publication-style convergence plots of G_mp (PRB single column / two-panel), every combination for the user to pick from.

    python python/pub_convergence_Gmp.py Outputs/convergence/conv_20261110 [--T 300]

Writes Outputs/.../figures_pub/Gmp_conv_<what>_<y>_<layout>[_x]. {pdf,png}:
  what   : vsN  (G_mp vs grid size N at fixed broadening)   | vsSigma (G_mp vs broadening at fixed N)
  y      : log (absolute, log axis) | lin (absolute, 1e16 W m^-3 K^-1) | rel (ratio to the best-converged point: largest N / smallest broadening)
  layout : <material> (single column, one material) | both (two panels: bcc Fe | fcc Ni) | overlay (both materials in one axes)
  x (vsN only): N (grid points per direction) or invN (1/N, converged limit on the left)
G_mp: magnon-phonon channel, python/conv_common.gmp_of_run. Broadening label = the `smearing` factor of the adaptive Gaussian delta.
Only single curves: vsN at fixed broadening --sigma (0.1), vsSigma at fixed --N (40), at --T (300 K). No literature line.
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conv_common as cc

serif = [f for f in ("Times New Roman", "Nimbus Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif") if any(f == x.name for x in font_manager.fontManager.ttflist)]
plt.rcParams.update({
    "text.usetex": False, "font.family": "serif", "font.serif": serif or ["serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 8.0, "legend.fontsize": 6.5, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
    "axes.linewidth": 0.65, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True, "xtick.major.size": 3.2, "ytick.major.size": 3.2,
    "xtick.minor.size": 1.8, "ytick.minor.size": 1.8, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45, "ytick.minor.width": 0.45, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
NAME = {"bccFe": "bcc Fe", "fccNi": "fcc Ni"}
CM = 2.54
LIT = "#718096"

COL = {"bccFe": "#1D4E89", "fccNi": "#C85A32"}
ap = argparse.ArgumentParser()
ap.add_argument("scan")
ap.add_argument("--T", type=float, default=300.0, help="temperature of G_mp (K)")
ap.add_argument("--sigma", type=float, default=0.1, help="fixed broadening of the G_mp vs N curve")
ap.add_argument("--N", type=int, default=40, help="fixed grid size of the G_mp vs broadening curve")
a = ap.parse_args()
out_dir = os.path.join(a.scan, "figures_pub")
os.makedirs(out_dir, exist_ok=True)
for f in os.listdir(out_dir):
    if f.startswith("Gmp_conv_"):
        os.remove(os.path.join(out_dir, f))

man = cc.load_scan(a.scan)
rows = []
for _, r in man[man.ok].iterrows():
    _, G, _ = cc.gmp_of_run(cc.load_run(r.path), r.material, a.T, None)
    rows.append(dict(material=r.material, N=int(r.N), smearing=float(r.smearing), T=a.T, G=G))
res = pd.DataFrame(rows).sort_values(["material", "smearing", "N"])
res.to_csv(os.path.join(out_dir, "Gmp_convergence_data.csv"), index=False)
mats = [m for m in ("bccFe", "fccNi") if m in set(res.material)]


def curve(m, what):
    r = res[res.material == m]
    if what == "vsN":
        q = r[np.isclose(r.smearing, a.sigma)].sort_values("N")
        return q.N.to_numpy(float), q.G.to_numpy(float)
    q = r[r.N == a.N].sort_values("smearing")
    return q.smearing.to_numpy(float), q.G.to_numpy(float)


def draw(ax, ms, what, y, xmode, letter=None):
    scale = 1e16 if y == "lin" else 1.0
    allx = []
    for m in ms:
        x, G = curve(m, what)
        if y == "rel":
            G = G / (G[-1] if what == "vsN" else G[0])
        xx = 1.0 / x if (what == "vsN" and xmode == "invN") else x
        allx += list(x)
        ax.plot(xx, G / scale, "-o", color=COL[m], lw=1.0, ms=3.6, mfc=COL[m], mec="white", mew=0.5, label=NAME[m], zorder=3)
    if y == "log":
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=8))
        ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    elif y == "rel":
        ax.axhline(1.0, color="0.7", lw=0.5, zorder=0)
    if what == "vsN":
        if xmode == "invN":
            ax.set_xlabel(rf"$1/N$  ($\sigma={a.sigma:g}$ meV)")
        else:
            ax.set_xlabel(rf"Grid size $N$ ($\sigma={a.sigma:g}$ meV)")
            ax.set_xticks(sorted(set(allx)))
    else:
        ax.set_xscale("log")
        ax.set_xlabel(rf"Broadening $\sigma$ (meV)  ($N={a.N}^3$)")
    tag = " ".join(t for t in (letter, NAME[ms[0]] if len(ms) == 1 else None) if t)
    if tag:
        if what == "vsN":      # curves rise with N: top left is free; fall with sigma: top right is free
            ax.text(0.04, 0.96, tag, transform=ax.transAxes, va="top", ha="left")
        else:
            ax.text(0.96, 0.96, tag, transform=ax.transAxes, va="top", ha="right")


YLAB = {"log": r"$G_{\mathrm{mp}}$ (W m$^{-3}$ K$^{-1}$)", "lin": r"$G_{\mathrm{mp}}$ ($10^{16}$ W m$^{-3}$ K$^{-1}$)",
        "rel": r"$G_{\mathrm{mp}}/G_{\mathrm{mp}}^{\mathrm{ref}}$"}
n_out = 0
for what in ("vsN", "vsSigma"):
    for y in ("log", "lin", "rel"):
        for xmode in (("N", "invN") if what == "vsN" else ("N",)):
            suffix = "_invN" if (what == "vsN" and xmode == "invN") else ""
            for layout in mats + ["both", "overlay"]:
                if layout in ("both", "overlay") and len(mats) < 2:
                    continue
                if layout == "both":
                    fig, axs = plt.subplots(1, len(mats), figsize=(17.0 / CM, 5.5 / CM))
                    for ax, m, L in zip(axs, mats, "(a) (b)".split()):
                        draw(ax, [m], what, y, xmode, letter=L)
                        ax.set_ylabel(YLAB[y])
                else:
                    fig, ax = plt.subplots(figsize=(8.6 / CM, 5.5 / CM))
                    draw(ax, mats if layout == "overlay" else [layout], what, y, xmode)
                    ax.set_ylabel(YLAB[y])
                    if layout == "overlay":
                        ax.legend(frameon=False, loc="best", handlelength=1.5, handletextpad=0.4, borderaxespad=0.3)
                fig.tight_layout(pad=0.3)
                base = os.path.join(out_dir, f"Gmp_conv_{what}_{y}_{layout}{suffix}")
                fig.savefig(base + ".pdf"); fig.savefig(base + ".png", dpi=300)
                plt.close(fig)
                n_out += 1

# 2x2 PRB figure, 8 x 8 cm: columns G_mp vs N (sigma fixed) | G_mp vs sigma (N fixed), rows bcc Fe | fcc Ni, absolute units
fig, axs = plt.subplots(len(mats), 2, figsize=(8.0 / CM, 8.0 / CM))
for i, m in enumerate(mats):
    for j, what in enumerate(("vsN", "vsSigma")):
        ax = axs[i, j]
        x, G = curve(m, what)
        ax.plot(x, G / 1e16, "-o", color=COL[m], lw=1.0, ms=3.2, mfc=COL[m], mec="white", mew=0.5, zorder=3)
        if what == "vsN":
            ax.set_xticks(x)
            ax.set_xlabel(r"Grid size $N$" if i == len(mats) - 1 else "")
            ax.text(0.05, 0.95, f"({'abcd'[2 * i + j]}) {NAME[m]}", transform=ax.transAxes, va="top", ha="left")
        else:
            ax.set_xscale("log")
            ax.set_xlabel(r"Broadening $\sigma$ (meV)" if i == len(mats) - 1 else "")
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo - 0.30 * (hi - lo), hi)                    # room for the label in the bottom right
            ax.text(0.95, 0.05, f"({'abcd'[2 * i + j]}) {NAME[m]}", transform=ax.transAxes, va="bottom", ha="right")
        if i < len(mats) - 1 and what == "vsSigma":
            ax.tick_params(labelbottom=False)
        if what == "vsN":
            ax.set_xlim(9, 43)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{int(v)}" for v in x])
            ax.minorticks_off()
            ax.tick_params(which="minor", length=0)
        ax.set_ylabel(r"$G_{\mathrm{mp}}$ ($10^{16}$ W m$^{-3}$ K$^{-1}$)", fontsize=6.3)
fig.text(0.28, 0.995, rf"$\sigma={a.sigma:g}$ meV", ha="center", va="top", fontsize=6.5)
fig.text(0.76, 0.995, rf"$N={a.N}^3$", ha="center", va="top", fontsize=6.5)
fig.tight_layout(pad=0.3, w_pad=1.2, h_pad=0.6, rect=(0, 0, 1, 0.97))
base = os.path.join(out_dir, "Gmp_conv_combined_2x2")
fig.savefig(base + ".pdf"); fig.savefig(base + ".png", dpi=300)
plt.close(fig)
print(f"wrote {n_out} figures + combined 2x2 to {out_dir}")
