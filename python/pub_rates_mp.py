"""
PRB figure: mode-resolved magnon-phonon scattering rates (log) vs energy (linear), bcc Fe (top) and fcc Ni (bottom), magnons (left) | phonons (right).
Number-conserving magnon-phonon channel only (gamma_mp of conv_common.load_run: no ph-ph, no relativistic channel).

    python python/pub_rates_mp.py            # N = 40, broadening 0.4, bcc Fe + fcc Ni -> Outputs/rates_pub/rates_mp.{pdf,png}
    python python/pub_rates_mp.py RUN_Fe RUN_Ni [--out ...] [--alpha 0.015] [--density] [--compare RUN_Fe2 RUN_Ni2 --labels A B]
"""
import argparse
import os
import re
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker, colors as mcolors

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
_C = "Outputs/convergence/conv_20261110"
ap.add_argument("runs", nargs="*", default=[f"{_C}/bccFe_N40_s0.4", f"{_C}/fccNi_N40_s0.4"], help="run folders (default: N=40, broadening 0.4 of bcc Fe and fcc Ni)")
ap.add_argument("--compare", nargs="*", default=[], metavar="RUN", help="runs (same material order) drawn on top in black, e.g. coarser grid / larger broadening")
ap.add_argument("--labels", nargs=2, default=None, metavar=("MAIN", "COMPARE"), help="legend labels of the two sets, e.g. '$N=40$, $\\sigma=0.1$' ...")
ap.add_argument("--density", action="store_true", help="2D density (log counts) instead of low-opacity points")
ap.add_argument("--bins", type=int, nargs=2, default=[110, 90], metavar=("NE", "NG"), help="density bins in energy and log10(rate)")
ap.add_argument("--alpha", type=float, default=0.015, help="point opacity: low, so that overlapping modes build up the density")
ap.add_argument("--out", default="Outputs/rates_pub/rates_mp")
ap.add_argument("--size", type=float, nargs=2, default=[8.6, 8.0], metavar=("W_CM", "H_CM"))
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

data = []
for r in a.runs:
    mat = re.match(r"^(bccFe|fccNi)", os.path.basename(r.rstrip("/"))).group(1)
    data.append((mat, cc.load_run(r)))

cmp = [(re.match(r"^(bccFe|fccNi)", os.path.basename(r.rstrip("/"))).group(1), cc.load_run(r)) for r in a.compare]
GREY = "#1A202C"                       # compare set (coarser grid, fewer points) drawn on top in near-black
fig, axs = plt.subplots(len(data), 2, figsize=(a.size[0] / CM, a.size[1] / CM), sharex="col", squeeze=False)
for i, (mat, d) in enumerate(data):
    for j, particle in enumerate(("magnon", "phonon")):
        ax = axs[i, j]
        p = d[d.particle == particle]
        E, g = p.energy_meV.to_numpy(float), p.gamma_mp.to_numpy(float)
        ok = (g > FLOOR) & (E > 0)
        if cmp:
            q = cmp[i][1]
            q = q[q.particle == particle]
            Ec, gc = q.energy_meV.to_numpy(float), q.gamma_mp.to_numpy(float)
            okc = (gc > FLOOR) & (Ec > 0)
            ax.scatter(Ec[okc], gc[okc], s=0.8, color=GREY, alpha=0.35, lw=0, rasterized=True, zorder=3)
        if not a.density or cmp:
            ax.scatter(E[ok], g[ok], s=0.5, color=COL[mat], alpha=(a.alpha if not cmp else 0.3), lw=0, rasterized=True, zorder=2)
        else:
            # density of modes in the (E, log gamma) plane: counts per bin on a log colour scale, white -> material colour
            H, xe, ye = np.histogram2d(E[ok], np.log10(g[ok]), bins=a.bins)
            rgb = np.array(mcolors.to_rgb(COL[mat]))
            cm = mcolors.LinearSegmentedColormap.from_list("m", [0.35 * rgb + 0.65, rgb, 0.45 * rgb])     # light tint -> material colour -> dark
            Hm = np.ma.masked_where(H == 0, H)
            ax.pcolormesh(xe, 10.0 ** ye, Hm.T, cmap=cm, norm=mcolors.LogNorm(vmin=1, vmax=H.max()), rasterized=True, zorder=2, linewidth=0, edgecolors="none")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=12))
        ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xlim(0, None)
        lo, hi = np.percentile(g[ok], 0.1), g[ok].max()
        if cmp:
            lo, hi = min(lo, np.percentile(gc[okc], 0.1)), max(hi, gc[okc].max())
        ax.set_ylim(lo / 2.0, hi * 3.0)
        if j == 0:
            ax.set_ylabel(r"Magnon rate $\gamma$ (ps$^{-1}$)")
        else:
            ax.set_ylabel(r"Phonon rate $\gamma$ (ps$^{-1}$)")
        if i == len(data) - 1:
            ax.set_xlabel(f"{'Magnon' if j == 0 else 'Phonon'} energy (meV)")
        ax.text(0.04, 0.95, f"({'abcd'[2 * i + j]}) {NAME[mat]}", transform=ax.transAxes, va="top", ha="left", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
if cmp and a.labels:
    from matplotlib.lines import Line2D
    axs[0, 0].legend(handles=[Line2D([], [], marker="o", ls="", ms=3, color="#7A8CA8", label=a.labels[0]), Line2D([], [], marker="o", ls="", ms=3, color=GREY, label=a.labels[1])],
                     frameon=False, loc="lower right", handletextpad=0.2, borderaxespad=0.3)
fig.tight_layout(pad=0.3, w_pad=0.8, h_pad=0.5)
fig.savefig(a.out + ".pdf"); fig.savefig(a.out + ".png", dpi=300)
print("wrote", a.out)
