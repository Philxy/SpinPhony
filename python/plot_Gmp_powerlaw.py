"""
G_mp(T) of bcc Fe and fcc Ni on log-log axes with power-law guides to the eye (same data and style as Gmp_vs_T_FeNi from
python/plot_C_and_Gmp_TmTp.py: production Fe, new SPR-KKR Ni, N = 40, sigma = 0.2 meV).
Guides are NOT fits: each line T^n passes through the data point at its anchor temperature, shifted by a constant factor so it runs
beside the curve. The local exponents d ln G / d ln T between neighbouring scan temperatures are printed.
    python3 python/plot_Gmp_powerlaw.py [--csv Outputs/paper_JXC/Gmp_vs_T_FeNi.csv] [--out_dir Outputs/paper_JXC]
"""
import argparse, io, os, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="Outputs/paper_JXC/Gmp_vs_T_FeNi.csv"); ap.add_argument("--out_dir", default="Outputs/paper_JXC")
ap.add_argument("--no_ref", action="store_true", help="leave out the Beaurepaire line and the spin-ladder experiment")
a = ap.parse_args(); P.style()
W = 3.375
GCOL = {"bccFe": "#1D4E89", "fccNi": "#C85A32"}; NAME = {"bccFe": "bcc Fe", "fccNi": "fcc Ni"}; MK = {"bccFe": "o", "fccNi": "s"}
G_BEAUREPAIRE = 0.31e17
# (material, exponent, T range of the guide, anchor T, factor: >1 above the curve, <1 below)
GUIDES = [("bccFe", 2, (30, 250), 100, 0.4), ("bccFe", 3.5, (400, 1000), 600, 2.6),
          ("fccNi", 2.5, (30, 200), 100, 0.38), ("fccNi", 5, (300, 600), 400, 0.38)]


def ladder(path="python/expGmp.py"):
    raw = re.search(r'data_no_log\s*=\s*"""(.*?)"""', open(path).read(), re.S).group(1)
    Te, Ge = np.loadtxt(io.StringIO(raw.strip()), delimiter=",", unpack=True)
    x1, x2, y1, y2 = 50.0, 500.0, 0.02, 200.0
    return x1 * (x2 / x1) ** ((Te - x1) / (x2 - x1)), y1 * (y2 / y1) ** ((Ge - y1) / (y2 - y1)) * 1e15


tab = pd.read_csv(a.csv)
fig, ax = plt.subplots(figsize=(W, 2.6))
for m in ("bccFe", "fccNi"):
    g = tab[tab.material == m].sort_values("T_K"); T, G = g.T_K.to_numpy(), g.Gmp_W_m3K.to_numpy()
    ax.plot(T, G, ls="-", marker=MK[m], ms=3.5, color=GCOL[m], mec="w", mew=0.6, lw=1.0, label=NAME[m], zorder=4)
    s = np.diff(np.log(G)) / np.diff(np.log(T))
    print(m, "local exponents:", " ".join(f"{np.sqrt(T[i] * T[i + 1]):.0f}K:{s[i]:.2f}" for i in range(len(s))))
for m, n, (t0, t1), ta, f in GUIDES:
    g = tab[tab.material == m]; Ga = float(g.Gmp_W_m3K[np.isclose(g.T_K, ta)].iloc[0])
    Tg = np.geomspace(t0, t1, 40); Gg = f * Ga * (Tg / ta) ** n
    ax.plot(Tg, Gg, color=GCOL[m], ls=(0, (1.2, 1.4)), lw=1.0, zorder=2)
    lab = rf"$T^{{{n:g}}}$" if float(n).is_integer() else rf"$T^{{{n:g}}}$"
    up = f > 1; tx = np.sqrt(t0 * t1)
    ax.text(tx, f * Ga * (tx / ta) ** n * (1.9 if up else 1 / 1.9), lab, color=GCOL[m], fontsize=7, ha="right" if up else "left", va="bottom" if up else "top")
if not a.no_ref:
    Tl, Gl = ladder()
    ax.plot(Tl, Gl, ls="none", marker="^", ms=3.5, mfc="none", mec="0.35", mew=0.7, zorder=3, label=r"Ca$_9$La$_5$Cu$_{24}$O$_{41}$ (expt.)")
    ax.axhline(G_BEAUREPAIRE, color="0.35", ls="--", lw=0.8, zorder=1)
    ax.text(25, G_BEAUREPAIRE * 1.25, "Beaurepaire et al. (Ni)", color="0.35", fontsize=6.5, ha="left", va="bottom")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(22, 1200); ax.set_ylim(2e10, 3e17)
ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}")); ax.xaxis.set_minor_formatter(mt.NullFormatter())
ax.set_xticks([30, 100, 300, 1000])
ax.set_xlabel(r"$T$ (K)"); ax.set_ylabel(r"$G_\mathrm{mp}$ (W m$^{-3}$ K$^{-1}$)"); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(pad=0.3); P.save(fig, a.out_dir, "Gmp_vs_T_FeNi_powerlaw")
