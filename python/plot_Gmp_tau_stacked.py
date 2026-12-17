"""
Single-column PRB figure: (a) linear-response G_mp(T) and (b) 2TM relaxation time tau(T) = C_m C_p / [G_mp (C_m + C_p)] of bcc Fe and fcc Ni,
stacked with a shared temperature axis. Data: the csv written by python/plot_C_and_Gmp_TmTp.py (production Fe, new SPR-KKR Ni, N = 40,
sigma = 0.2 meV; one row per scan temperature, no interpolation). References in (a) as in Gmp_vs_T_FeNi (--no_ref to omit).
    python3 python/plot_Gmp_tau_stacked.py [--csv Outputs/paper_JXC/Gmp_vs_T_FeNi.csv] [--out_dir Outputs/paper_JXC] [--no_ref]
Writes Gmp_tau_FeNi.{pdf,png}.
"""
import argparse, io, os, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="Outputs/paper_JXC/Gmp_vs_T_FeNi.csv"); ap.add_argument("--out_dir", default="Outputs/paper_JXC")
ap.add_argument("--no_ref", action="store_true", help="leave out the Beaurepaire line and the spin-ladder experiment in (a)")
ap.add_argument("--height", type=float, default=3.6, help="figure height (in); width is the PRB column, 3.375 in")
a = ap.parse_args(); P.style()
W = 3.375
GCOL = {"bccFe": "#1D4E89", "fccNi": "#C85A32"}; NAME = {"bccFe": "bcc Fe", "fccNi": "fcc Ni"}; MK = {"bccFe": "o", "fccNi": "s"}
G_BEAUREPAIRE = 0.31e17


def ladder(path="python/expGmp.py"):
    raw = re.search(r'data_no_log\s*=\s*"""(.*?)"""', open(path).read(), re.S).group(1)
    Te, Ge = np.loadtxt(io.StringIO(raw.strip()), delimiter=",", unpack=True)
    x1, x2, y1, y2 = 50.0, 500.0, 0.02, 200.0
    return x1 * (x2 / x1) ** ((Te - x1) / (x2 - x1)), y1 * (y2 / y1) ** ((Ge - y1) / (y2 - y1)) * 1e15


tab = pd.read_csv(a.csv)
fig, (axG, axT) = plt.subplots(2, 1, sharex=True, figsize=(W, a.height), layout="constrained")
fig.get_layout_engine().set(h_pad=0.02, hspace=0.0)
for m in ("bccFe", "fccNi"):
    g = tab[tab.material == m].sort_values("T_K")
    kw = dict(ls="-", marker=MK[m], ms=3.5, color=GCOL[m], mec="w", mew=0.6, lw=1.0, zorder=4)
    axG.plot(g.T_K, g.Gmp_W_m3K, label=NAME[m], **kw)
    axT.plot(g.T_K, g.tau_ps, **kw)
if not a.no_ref:
    Tl, Gl = ladder()
    axG.plot(Tl, Gl, ls="none", marker="^", ms=3.5, mfc="none", mec="0.35", mew=0.7, zorder=3, label=r"Ca$_9$La$_5$Cu$_{24}$O$_{41}$ (expt.)")
    axG.axhline(G_BEAUREPAIRE, color="0.35", ls="--", lw=0.8, zorder=1)
    axG.text(760, G_BEAUREPAIRE * 1.25, "Beaurepaire et al. (Ni)", color="0.35", fontsize=6.5, ha="right", va="bottom")
axG.set_yscale("log"); axG.set_ylim(6e10, 3e17); axG.legend(frameon=False, loc="lower right")
axT.set_yscale("log"); axT.set_xlim(0, 1050); axT.set_xlabel(r"Temperature $T$ (K)")
axG.set_ylabel("Magnon-phonon coupling\n" + r"$G_\mathrm{mp}$ (W m$^{-3}$ K$^{-1}$)")
axT.set_ylabel("Relaxation time\n" + r"$\tau$ (ps)")
# letters in the free corners: (a) top left above the Beaurepaire line, (b) lower left below the curves
axG.text(0.03, 0.96, "(a)", transform=axG.transAxes, fontweight="bold", va="top", ha="left")
axT.text(0.03, 0.04, "(b)", transform=axT.transAxes, fontweight="bold", va="bottom", ha="left")
fig.align_ylabels((axG, axT))
P.save(fig, a.out_dir, "Gmp_tau_FeNi")
