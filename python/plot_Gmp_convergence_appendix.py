"""
Appendix figure (PRB single column): convergence of G_mp with the full-BZ q mesh N^3 for bcc Fe and fcc Ni (SPR-KKR set),
T = 300 K for Gaussian smearing sigma = 0.1 / 0.2 / 0.4 meV.
G_mp is normalised to its value at the largest mesh of the same material, T and sigma = 0.2 meV; the grey band is +-2 %.
Data: Outputs/paper_JXC/convergence_Gmp_FeNi.csv (python/convergence_Gmp_tau.py; Fe N = 40 at 100 K is the production run,
bit-identical to the convergence-code control at 300 K).
    python3 python/plot_Gmp_convergence_appendix.py [--out_dir Outputs/paper_JXC]
(b) tau_E (Eq. tau_E) of Fe and Ni, (c) Fe tau_M (Eq. tau_M) vs N at 300 K; grey band = range of all N >= 50 runs.
Writes Gmp_tauM_convergence_FeNi.{pdf,png} (single-panel G_mp version: git history / Gmp_convergence_FeNi.pdf).
"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.lines import Line2D
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P

ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default="Outputs/paper_JXC"); a = ap.parse_args(); P.style()
COL = {"bccFe": "#1D4E89", "fccNi": "#C85A32"}; MK = {"bccFe": "o", "fccNi": "s"}; NAME = {"bccFe": "Fe", "fccNi": "Ni"}
d = pd.read_csv("Outputs/paper_JXC/convergence_Gmp_FeNi.csv").drop_duplicates(["material", "T_K", "N", "sigma_meV"])
d = d[d.sigma_meV.isin([0.1, 0.2, 0.4])]

fig, (ax0, axE, axM) = plt.subplots(3, 1, sharex=True, figsize=(3.375, 4.6), layout="constrained"); axs = [ax0]
fig.get_layout_engine().set(h_pad=0.02, hspace=0.0)
for ax, T in zip(axs, (300.0,)):
    ax.axhspan(0.98, 1.02, color="0.9", lw=0, zorder=0); ax.axhline(1.0, color="0.6", lw=0.6, zorder=0)
    for m in ("bccFe", "fccNi"):
        g = d[(d.material == m) & (d.T_K == T)]
        ref = g[g.sigma_meV == 0.2].sort_values("N").iloc[-1].Gmp_W_m3K
        s2 = g[g.sigma_meV == 0.2].sort_values("N")
        ax.plot(s2.N, s2.Gmp_W_m3K / ref, "-", marker=MK[m], color=COL[m], ms=4, mec="w", mew=0.5, lw=1.1, zorder=4)
        for s, mk in ((0.1, "v"), (0.4, "^")):
            gs = g[g.sigma_meV == s]
            ax.plot(gs.N, gs.Gmp_W_m3K / ref, ls="none", marker=mk, color=COL[m], ms=3.3, mfc="none", mew=0.7, zorder=3)
    ax.set_ylim(0.65, 1.08); ax.yaxis.set_major_locator(mt.MultipleLocator(0.1))
    ax.set_ylabel(r"$G_\mathrm{mp}(N)/G_\mathrm{mp}(N_\mathrm{max})$")
axM.set_xlim(8, 84); axM.xaxis.set_major_locator(mt.FixedLocator([12, 20, 30, 40, 50, 60, 70, 80]))
# (b) energy relaxation time tau_E (Eq. tau_E; C_m, C_p fixed at production 300 K values) from convergence_tauE_tauM_300K.csv
e = pd.read_csv("Outputs/paper_JXC/convergence_tauE_tauM_300K.csv").drop_duplicates(["material", "N", "sigma_meV"])
e = e[e.sigma_meV.isin([0.1, 0.2, 0.4]) & (e.N >= 20)]
for m in ("bccFe", "fccNi"):
    g = e[e.material == m]; s2 = g[g.sigma_meV == 0.2].sort_values("N")
    axE.plot(s2.N, s2.tau_E_ps, "-", marker=MK[m], color=COL[m], ms=4, mec="w", mew=0.5, lw=1.1, zorder=4)
    for s, mk in ((0.1, "v"), (0.4, "^")):
        gs = g[g.sigma_meV == s]
        axE.plot(gs.N, gs.tau_E_ps, ls="none", marker=mk, color=COL[m], ms=3.3, mfc="none", mew=0.7, zorder=3)
axE.set_ylim(30, 150); axE.yaxis.set_major_locator(mt.MultipleLocator(50)); axE.set_ylabel(r"$\tau_E$ (ps)")
axE.text(66, 116, "Ni", color=COL["fccNi"], ha="left", va="center"); axE.text(78, 56, "Fe", color=COL["bccFe"], ha="right", va="center")
# (c) Fe magnetization relaxation time tau_M (Eq. tau_M, thermal-excess weight); band = range of all N >= 50 runs
fe = d[(d.material == "bccFe") & (d.T_K == 300.0) & (d.N >= 20)]
band = fe[fe.N >= 50].tau_mr_T_ns
axM.axhspan(band.min(), band.max(), color="0.9", lw=0, zorder=0)
s2 = fe[fe.sigma_meV == 0.2].sort_values("N")
axM.plot(s2.N, s2.tau_mr_T_ns, "-", marker="o", color=COL["bccFe"], ms=4, mec="w", mew=0.5, lw=1.1, zorder=4)
for s, mk in ((0.1, "v"), (0.4, "^")):
    gs = fe[fe.sigma_meV == s]
    axM.plot(gs.N, gs.tau_mr_T_ns, ls="none", marker=mk, color=COL["bccFe"], ms=3.3, mfc="none", mew=0.7, zorder=3)
axM.set_ylim(50, 240); axM.set_ylabel(r"$\tau_M$ (ns)")
axM.text(0.97, 0.80, "Fe", color=COL["bccFe"], transform=axM.transAxes, ha="right", va="top")
axM.set_xlabel(r"Mesh size $N$ ($N^3$ $\mathbf{q}$ points)")
for ax, l in ((ax0, "(a)"), (axE, "(b)"), (axM, "(c)")):
    ax.text(0.03, 0.94, l, transform=ax.transAxes, fontweight="bold", va="top")
fig.align_ylabels((ax0, axE, axM))
h = [Line2D([], [], color=COL["bccFe"], marker="o", ms=4, mec="w", mew=0.5, lw=1.1), Line2D([], [], color=COL["fccNi"], marker="s", ms=4, mec="w", mew=0.5, lw=1.1),
     Line2D([], [], ls="none", marker="v", color="0.35", ms=3.3, mfc="none", mew=0.7), Line2D([], [], ls="none", marker="^", color="0.35", ms=3.3, mfc="none", mew=0.7)]
axs[0].legend(h, [r"Fe, $s$ = 0.2", r"Ni, $s$ = 0.2", r"$s$ = 0.1", r"$s$ = 0.4"],
              frameon=False, fontsize=6.5, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.16), handlelength=1.6, columnspacing=0.8)
P.save(fig, a.out_dir, "Gmp_tauM_convergence_FeNi")
