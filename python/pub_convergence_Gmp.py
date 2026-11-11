"""
Publication-style convergence plots of G_mp (PRB single column / two-panel), every combination for the user to pick from.

    python python/pub_convergence_Gmp.py Outputs/convergence/conv_20261110 [--T 300]

Writes Outputs/.../figures_pub/Gmp_conv_<what>_<y>_<layout>[_x]. {pdf,png}:
  what   : vsN  (G_mp vs grid size N, one curve per broadening)   | vsSigma (G_mp vs broadening, one curve per N)
  y      : log (absolute, log axis) | lin (absolute, 1e16 W m^-3 K^-1) | rel (ratio to the best-converged point of the same curve)
  layout : <material> (single column, one material)              | both (two panels: bcc Fe | fcc Ni, shared style)
  x (vsN only): N (grid points per direction) or invN (1/N, converged limit on the left)
G_mp: magnon-phonon channel, python/conv_common.gmp_of_run. Broadening label = the `smearing` factor of the adaptive Gaussian delta.
Dashed grey line: arithmetic literature average (bcc Fe only), if available.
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

ap = argparse.ArgumentParser()
ap.add_argument("scan")
ap.add_argument("--T", type=float, default=None, help="temperature of G_mp (default: the run's)")
a = ap.parse_args()
out_dir = os.path.join(a.scan, "figures_pub")
os.makedirs(out_dir, exist_ok=True)

man = cc.load_scan(a.scan)
rows = []
for _, r in man[man.ok].iterrows():
    lit = cc.literature(r.material)["phonon"]
    T = a.T if a.T else r["T"]
    _, G, Gl = cc.gmp_of_run(cc.load_run(r.path), r.material, T, lit)
    rows.append(dict(material=r.material, N=int(r.N), smearing=float(r.smearing), T=T, G=G, lit=Gl))
res = pd.DataFrame(rows).sort_values(["material", "smearing", "N"])
res.to_csv(os.path.join(out_dir, "Gmp_convergence_data.csv"), index=False)
mats = [m for m in ("bccFe", "fccNi") if m in set(res.material)]


def colours(n):
    return [plt.get_cmap("viridis")(0.08 + 0.78 * i / max(1, n - 1)) for i in range(n)]


def curves(r, what):
    """list of (label, x, G) curves of one material; rel handled by caller"""
    out = []
    if what == "vsN":
        Ss = sorted(r.smearing.unique())
        for s in Ss:
            q = r[np.isclose(r.smearing, s)].sort_values("N")
            out.append((rf"$\sigma={s:g}$", q.N.to_numpy(float), q.G.to_numpy(float)))
    else:
        for n in sorted(r.N.unique()):
            q = r[r.N == n].sort_values("smearing")
            out.append((rf"$N={n}^3$", q.smearing.to_numpy(float), q.G.to_numpy(float)))
    return out


def draw(ax, r, what, y, xmode, letter=None, mat=None):
    cl = curves(r, what)
    cols = colours(len(cl))
    scale = 1e16 if y == "lin" else 1.0
    for (lab, x, G), c in zip(cl, cols):
        if y == "rel":
            ref = G[-1] if what == "vsN" else G[0]            # largest N / smallest broadening of this curve
            G = G / ref
        xx = 1.0 / x if (what == "vsN" and xmode == "invN") else x
        ax.plot(xx, G / scale, "-o", color=c, lw=1.0, ms=3.4, mfc=c, mec="white", mew=0.5, label=lab, zorder=3)
    lit = r.lit.dropna()
    if len(lit) and y != "rel":
        ax.axhline(lit.median() / scale, color=LIT, ls="--", lw=0.75, zorder=1, label="Literature")
    if y == "log":
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=8))
        ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    elif y == "rel":
        ax.axhline(1.0, color="0.7", lw=0.5, zorder=0)
    if what == "vsN":
        Ns = sorted(r.N.unique())
        if xmode == "invN":
            ax.set_xlabel(r"$1/N$")
        else:
            ax.set_xlabel(r"Grid size $N$ ($N^3$ $\mathbf{k}$-points)")
            ax.set_xticks(Ns)
    else:
        ax.set_xscale("log")
        ax.set_xlabel(r"Broadening $\sigma$ (meV)")
    tag = " ".join(t for t in (letter, NAME[mat] if mat else None) if t)
    if tag:
        ax.text(0.04, 0.96, tag, transform=ax.transAxes, va="top", ha="left")


YLAB = {"log": r"$G_{\mathrm{mp}}$ (W m$^{-3}$ K$^{-1}$)", "lin": r"$G_{\mathrm{mp}}$ ($10^{16}$ W m$^{-3}$ K$^{-1}$)",
        "rel": r"$G_{\mathrm{mp}}/G_{\mathrm{mp}}^{\mathrm{ref}}$"}
n_out = 0
for what in ("vsN", "vsSigma"):
    for y in ("log", "lin", "rel"):
        for xmode in (("N", "invN") if what == "vsN" else ("N",)):
            suffix = "" if what == "vsSigma" or xmode == "N" else "_invN"
            for layout in mats + ["both"]:
                if layout == "both":
                    if len(mats) < 2:
                        continue
                    fig, axs = plt.subplots(1, len(mats), figsize=(17.0 / CM, 6.0 / CM), sharey=(y == "rel"))
                    for ax, m, L in zip(axs, mats, "(a) (b)".split()):
                        draw(ax, res[res.material == m], what, y, xmode, letter=L, mat=m)
                        ax.legend(frameon=False, loc="best", handlelength=1.5, handletextpad=0.4, labelspacing=0.3, borderaxespad=0.3, ncol=2 if what == "vsN" else 1)
                    axs[0].set_ylabel(YLAB[y])
                    if y != "rel":
                        for ax in axs[1:]:
                            ax.set_ylabel(YLAB[y])
                else:
                    fig, ax = plt.subplots(figsize=(8.6 / CM, 6.0 / CM))
                    draw(ax, res[res.material == layout], what, y, xmode, mat=layout)
                    ax.set_ylabel(YLAB[y])
                    ax.legend(frameon=False, loc="best", handlelength=1.5, handletextpad=0.4, labelspacing=0.3, borderaxespad=0.3, ncol=2 if what == "vsN" else 1)
                fig.tight_layout(pad=0.3)
                base = os.path.join(out_dir, f"Gmp_conv_{what}_{y}_{layout}{suffix}")
                fig.savefig(base + ".pdf"); fig.savefig(base + ".png", dpi=300)
                plt.close(fig)
                n_out += 1
print(f"wrote {n_out} figures to {out_dir}")
