"""
PRB figure: G_mp(T), the spin-lattice energy relaxation time tau_E(T) = C_m C_p / [G_mp (C_m + C_p)] (Eq. tau_E) and the direct
spin-lattice magnetization relaxation time tau_M(T) of bcc Fe (Eq. tau_M, thermal-excess weight dn/dT, relativistic rates only).
Data, all from the same production runs (N = 40, sigma = 0.2 meV; Fe Tscan_rel_20261112 + Tscan_rel_low, Ni Tscan_rel_JXC_20261207):
  Outputs/paper_JXC/Gmp_vs_T_FeNi.csv (G_mp, C_m, C_p, tau_E)   and   Outputs/paper_JXC/remag_time_Fe.csv (tau_M = tau_T_ps).
fcc Ni has no relativistic SLC in the SPR-KKR set, so tau_M(Ni) is infinite and not shown.
Layouts (--layout):
  A  single column, 2 stacked panels: (a) G_mp, (b) tau_E (Fe, Ni) and tau_M (Fe) on one log time axis (ns)
  B  single column, 3 stacked panels: (a) G_mp, (b) tau_E (ps), (c) tau_M (ns)
  C  double column, 3 panels side by side, same content as B
    python3 python/plot_Gmp_tauE_tauM.py --layout A [--no_ref] [--out_dir Outputs/paper_JXC]
Writes Gmp_tauE_tauM_<layout>.{pdf,png}.
"""
import argparse, io, os, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P
G_BEAUREPAIRE = 0.31e17


def ladder(path="python/expGmp.py"):
    """spin-ladder G_mp digitized in python/expGmp.py (same as plot_Gmp_tau_stacked.py)"""
    raw = re.search(r'data_no_log\s*=\s*"""(.*?)"""', open(path).read(), re.S).group(1)
    Te, Ge = np.loadtxt(io.StringIO(raw.strip()), delimiter=",", unpack=True)
    x1, x2, y1, y2 = 50.0, 500.0, 0.02, 200.0
    return x1 * (x2 / x1) ** ((Te - x1) / (x2 - x1)), y1 * (y2 / y1) ** ((Ge - y1) / (y2 - y1)) * 1e15


ap = argparse.ArgumentParser()
ap.add_argument("--layout", choices="ABC", default="A"); ap.add_argument("--no_ref", action="store_true")
ap.add_argument("--out_dir", default="Outputs/paper_JXC")
a = ap.parse_args(); P.style()
COL = {"bccFe": "#1D4E89", "fccNi": "#C85A32"}; NAME = {"bccFe": "bcc Fe", "fccNi": "fcc Ni"}; MK = {"bccFe": "o", "fccNi": "s"}
tab = pd.read_csv("Outputs/paper_JXC/Gmp_vs_T_FeNi.csv")
tm = pd.read_csv("Outputs/paper_JXC/remag_time_Fe.csv").sort_values("T_K")
fe = tab[tab.material == "bccFe"]
assert set(tm.T_K) == set(fe.T_K), "tau_M and G_mp temperature grids differ -> not the same runs"
kw = lambda m: dict(ls="-", marker=MK[m], ms=3.5, color=COL[m], mec="w", mew=0.6, lw=1.0, zorder=4)
kwM = dict(ls="--", marker="D", ms=3.2, color=COL["bccFe"], mfc="w", mew=0.8, lw=1.0, zorder=4)

if a.layout == "A":
    fig, axs = plt.subplots(2, 1, sharex=True, figsize=(3.375, 3.7), layout="constrained")
elif a.layout == "B":
    fig, axs = plt.subplots(3, 1, sharex=True, figsize=(3.375, 4.9), layout="constrained")
else:
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.35), layout="constrained")
fig.get_layout_engine().set(h_pad=0.02, hspace=0.0, w_pad=0.03)
axG = axs[0]

for m in ("bccFe", "fccNi"):
    g = tab[tab.material == m].sort_values("T_K")
    axG.plot(g.T_K, g.Gmp_W_m3K, label=NAME[m], **kw(m))
if not a.no_ref:
    Tl, Gl = ladder()
    axG.plot(Tl, Gl, ls="none", marker="^", ms=3.5, mfc="none", mec="0.35", mew=0.7, zorder=3, label=r"Ca$_9$La$_5$Cu$_{24}$O$_{41}$ (expt.)")
    axG.axhline(G_BEAUREPAIRE, color="0.35", ls="--", lw=0.8, zorder=1)
    axG.text(760, G_BEAUREPAIRE * 1.25, "Beaurepaire et al. (Ni)", color="0.35", fontsize=6.5, ha="right", va="bottom")
axG.set_yscale("log"); axG.set_ylim(6e10, 3e17); axG.legend(frameon=False, loc="lower right")
axG.set_ylabel("Magnon-phonon coupling\n" + r"$G_\mathrm{mp}$ (W m$^{-3}$ K$^{-1}$)")

if a.layout == "A":
    ax = axs[1]
    for m in ("bccFe", "fccNi"):
        g = tab[tab.material == m].sort_values("T_K")
        ax.plot(g.T_K, g.tau_ps / 1e3, label=rf"$\tau_E$, {NAME[m]}", **kw(m))
    ax.plot(tm.T_K, tm.tau_T_ps / 1e3, label=r"$\tau_M$, bcc Fe", **kwM)
    ax.set_yscale("log"); ax.set_ylim(3e-3, 2e3); ax.set_ylabel("Relaxation time\n" + r"$\tau_E,\ \tau_M$ (ns)")
    ax.legend(frameon=False, loc="center right", fontsize=6.5, bbox_to_anchor=(1.0, 0.42))
    tax = [ax]
else:
    axE, axM = axs[1], axs[2]
    for m in ("bccFe", "fccNi"):
        g = tab[tab.material == m].sort_values("T_K")
        axE.plot(g.T_K, g.tau_ps, **kw(m))
    axM.plot(tm.T_K, tm.tau_T_ps / 1e3, **{**kw("bccFe"), "label": "bcc Fe"})
    axE.set_yscale("log"); axM.set_yscale("log"); axM.set_ylim(30, 800); axM.set_yticks([30, 100, 300]); axM.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); axM.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axE.set_ylabel("Energy relaxation\n" + r"$\tau_E$ (ps)"); axM.set_ylabel("Magnetization relaxation\n" + r"$\tau_M$ (ns)")
    axM.legend(frameon=False, loc="upper right")
    tax = [axE, axM]

for ax in axs:
    ax.set_xlim(0, 1050)
    if a.layout == "C" or ax is axs[-1]:
        ax.set_xlabel(r"Temperature $T$ (K)")
for i, ax in enumerate(axs):
    corner = (0.03, 0.96, "top") if i == 0 else (0.03, 0.04, "bottom")
    if a.layout == "C":
        ax.set_title(f"({'abc'[i]})", loc="left", fontweight="bold", fontsize=8, pad=3); continue
    ax.text(corner[0], corner[1], f"({'abc'[i]})", transform=ax.transAxes, fontweight="bold", va=corner[2], ha="left")
if a.layout != "C":
    fig.align_ylabels(axs)
P.save(fig, a.out_dir, f"Gmp_tauE_tauM_{a.layout}")
