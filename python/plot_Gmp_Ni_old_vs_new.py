"""
fcc Ni G_mp(T): old production input (Pajda-based exchange + old SLC; Outputs/Gmp_vs_T_production.csv) vs the SPR-KKR exchange + SLC set
(convention A, python/convert_Ni_JXC.py; NI_SET=jxc python3 python/export_Gmp_vs_T.py --out Outputs/Gmp_vs_T_JXC.csv), N = 40, sigma = 0.2 meV,
T <= T_C. Star: 300 K run with the symmetric off-diagonal NN SLC part added (Tscan_rel_JXC_sym_20261207, python/add_Ni_sym_offdiag.py).
Top: G_mp(T), bottom: ratio new / old at the common scan temperatures.
    python3 python/plot_Gmp_Ni_old_vs_new.py [--out_dir Outputs/paper_JXC]
"""
import argparse, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
import plot_Gmp_rel_paper as P
from export_Gmp_vs_T import gmp, VOL

ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default="Outputs/paper_JXC"); a = ap.parse_args(); P.style()
old = pd.read_csv("Outputs/Gmp_vs_T_production.csv").query("material == 'fccNi'").set_index("T_K")
new = pd.read_csv("Outputs/Gmp_vs_T_JXC.csv").query("material == 'fccNi'").set_index("T_K")
assert new.source.str.startswith("Tscan_rel_JXC_20261207").all() and not old.source.str.contains("JXC").any()
g, k = gmp("Outputs/convergence_rel/Tscan_rel_JXC_sym_20261207/fccNi_JXC_sym_N40_s0.2_T300K/path_lifetimes.csv", 300.0, VOL["fccNi"])
G_sym, G_sym_rel = g["mp"] * k, g["rel"] * k

C = "#C85A32"
fig, (ax, axr) = plt.subplots(2, 1, figsize=(3.375, 3.0), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.06))
ax.plot(old.index, old.Gmp_W_m3K, "--", marker="o", ms=3.5, mfc="w", color=C, lw=1.0, label="old input")
ax.plot(new.index, new.Gmp_W_m3K, "-", marker="o", ms=3.5, mec="w", mew=0.6, color=C, lw=1.0, label="SPR-KKR $J_{ij}$, $J_{ijk}$")
ax.plot([300], [G_sym], "*", ms=7, color="k", mec="w", mew=0.4, label="+ sym. off-diagonal $J_{ijk}$", zorder=5)
ax.set_yscale("log"); ax.set_ylabel(r"$G_\mathrm{mp}$ (W m$^{-3}$ K$^{-1}$)"); ax.legend(frameon=False, loc="lower right")
ax.text(0.04, 0.93, "fcc Ni", transform=ax.transAxes, va="top")
Tc = sorted(set(old.index) & set(new.index)); r = new.loc[Tc, "Gmp_W_m3K"].to_numpy() / old.loc[Tc, "Gmp_W_m3K"].to_numpy()
axr.axhline(1, color="0.6", lw=0.6); axr.plot(Tc, r, "-o", ms=3, color=C, lw=1.0, mec="w", mew=0.5)
axr.set_yscale("log"); axr.set_ylabel("new / old"); axr.set_xlabel("$T$ (K)"); axr.set_xlim(0, 640)
P.save(fig, a.out_dir, "Gmp_Ni_old_vs_new")
tab = pd.DataFrame(dict(T_K=Tc, Gmp_old_W_m3K=old.loc[Tc, "Gmp_W_m3K"].to_numpy(), Gmp_new_W_m3K=new.loc[Tc, "Gmp_W_m3K"].to_numpy(), new_over_old=r))
tab.to_csv(os.path.join(a.out_dir, "Gmp_Ni_old_vs_new.csv"), index=False)
print(tab.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
print(f"300 K with symmetric off-diagonal part: G_mp = {G_sym:.4e} (relativistic part {G_sym_rel:.3e}); without: {new.loc[300, 'Gmp_W_m3K']:.4e}")
