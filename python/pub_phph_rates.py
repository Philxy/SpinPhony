"""
PRB figure: three-phonon scattering rate of bcc Fe vs phonon energy (N = 40, broadening 0.4), all phonon modes, no polarisation distinction.
Left: linear rate, right: log rate; linear energy axis.

    python python/pub_phph_rates.py [RUN] [--out Outputs/rates_pub/phph_rates] [--alpha 0.3] [--size 17 6]

RUN defaults to Outputs/convergence/conv_20261110/bccFe_N40_s0.4; rate = gamma_phph_ps-1 of path_lifetimes.csv (single-mode relaxation-time rate from fc3, linearised).
Writes <out>.{pdf,png}.
"""
import argparse
import os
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
COL = "#1D4E89"

ap = argparse.ArgumentParser()
ap.add_argument("run", nargs="?", default="Outputs/convergence/conv_20261110/bccFe_N40_s0.4")
ap.add_argument("--alpha", type=float, default=0.3)
ap.add_argument("--out", default="Outputs/rates_pub/phph_rates")
ap.add_argument("--split", action="store_true", help="save the linear and the log plot as two separate single-column figures <out>_lin, <out>_log")
ap.add_argument("--split_size", type=float, nargs=2, default=[8.6, 6.0], metavar=("W_CM", "H_CM"), help="size of each separate figure (PRB single column: 8.6 cm wide)")
ap.add_argument("--size", type=float, nargs=2, default=[17.0, 6.0], metavar=("W_CM", "H_CM"))
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

d = cc.load_run(a.run)
p = d[(d.particle == "phonon") & (d.energy_meV > 0)]
E, g = p.energy_meV.to_numpy(float), p.gamma_phph.to_numpy(float)

def draw(ax, mode, letter):
    ok = g > (1e-5 if mode == "log" else -1)
    ax.scatter(E[ok], g[ok], s=0.6, color=COL, alpha=a.alpha, lw=0, rasterized=True)
    ax.set_xlim(0, E.max() * 1.01)
    if mode == "log":
        ax.set_yscale("log")
        ax.set_ylim(1e-5, g.max() * 2)
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=12))
        ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    else:
        ax.set_ylim(0, g.max() * 1.05)
    ax.set_xlabel("Phonon energy (meV)")
    ax.set_ylabel(r"Ph-ph rate $\gamma$ (ps$^{-1}$)")
    if letter:
        ax.text(0.04, 0.95, f"({letter}) bcc Fe", transform=ax.transAxes, va="top", ha="left", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))


if a.split:       # two separate single-column figures
    for mode in ("lin", "log"):
        fig, ax = plt.subplots(figsize=(a.split_size[0] / CM, a.split_size[1] / CM))
        draw(ax, mode, None)
        fig.tight_layout(pad=0.3)
        fig.savefig(f"{a.out}_{mode}.pdf"); fig.savefig(f"{a.out}_{mode}.png", dpi=300)
        plt.close(fig)
        print("wrote", f"{a.out}_{mode}")
else:
    fig, axs = plt.subplots(1, 2, figsize=(a.size[0] / CM, a.size[1] / CM))
    draw(axs[0], "lin", "a"); draw(axs[1], "log", "b")
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(a.out + ".pdf"); fig.savefig(a.out + ".png", dpi=300)
    print("wrote", a.out)
