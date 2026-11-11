"""
PRB figure: mode-resolved magnon-phonon scattering rates (log) vs energy (linear), bcc Fe (top) and fcc Ni (bottom), magnons (left) | phonons (right).
Number-conserving magnon-phonon channel only (gamma_mp of conv_common.load_run: no ph-ph, no relativistic channel).

    python python/pub_rates_mp.py Outputs/convergence/conv_20261110/bccFe_N40_s0.1 Outputs/convergence/conv_20261110/fccNi_N40_s0.1 [--out Outputs/rates_pub/rates_mp]
"""
import argparse
import os
import re
import sys
import numpy as np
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
CM = 2.54
NAME = {"bccFe": "bcc Fe", "fccNi": "fcc Ni"}
COL = {"bccFe": "#1D4E89", "fccNi": "#C85A32"}
FLOOR = 1e-12

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--out", default="Outputs/rates_pub/rates_mp")
ap.add_argument("--size", type=float, nargs=2, default=[8.6, 8.0], metavar=("W_CM", "H_CM"))
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

data = []
for r in a.runs:
    mat = re.match(r"^(bccFe|fccNi)", os.path.basename(r.rstrip("/"))).group(1)
    data.append((mat, cc.load_run(r)))

fig, axs = plt.subplots(len(data), 2, figsize=(a.size[0] / CM, a.size[1] / CM), sharex="col", squeeze=False)
for i, (mat, d) in enumerate(data):
    for j, particle in enumerate(("magnon", "phonon")):
        ax = axs[i, j]
        p = d[d.particle == particle]
        E, g = p.energy_meV.to_numpy(float), p.gamma_mp.to_numpy(float)
        ok = (g > FLOOR) & (E > 0)
        ax.scatter(E[ok], g[ok], s=0.5, color=COL[mat], alpha=0.3, lw=0, rasterized=True)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=12))
        ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xlim(0, None)
        lo, hi = np.percentile(g[ok], 0.1), g[ok].max()
        ax.set_ylim(lo / 2.0, hi * 3.0)
        if j == 0:
            ax.set_ylabel(r"Magnon rate $\gamma$ (ps$^{-1}$)")
        else:
            ax.set_ylabel(r"Phonon rate $\gamma$ (ps$^{-1}$)")
        if i == len(data) - 1:
            ax.set_xlabel(f"{'Magnon' if j == 0 else 'Phonon'} energy (meV)")
        ax.text(0.04, 0.95, f"({'abcd'[2 * i + j]}) {NAME[mat]}", transform=ax.transAxes, va="top", ha="left", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
fig.tight_layout(pad=0.3, w_pad=0.8, h_pad=0.5)
fig.savefig(a.out + ".pdf"); fig.savefig(a.out + ".png", dpi=300)
print("wrote", a.out)
