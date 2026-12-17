"""
1 ns Boltzmann dynamics of bcc Fe (N = 40, sigma = 0.1 meV): with relativistic (magnon-number non-conserving) channels versus the number-conserving run.

    python python/plot_boltzmann_rel_vs_cons.py [--cons Outputs/dynamics_1ns] [--rel Outputs/dynamics_1ns_rel] [--twotemp Outputs/twotemp/evolution_bccFe_exact.csv] [--phph on] [--out_dir Outputs/paper]

Panels: (a) (T,mu)-reference temperatures of magnons and phonons (+ 2TM with the full rate), (b) magnon number change dN/N(0), (c) magnon chemical potential mu_m, (d) magnetization change dM/M0 = (N(0)-N)/(N_q S) with S = 1.1 (BTE; 2TM dotted), (e) difference rel - cons of T*_m and T*_p.
Data: cluster Outputs/dynamics/dyn_default (cons., job 5135007) and Outputs/dynamics/dyn_rel_1ns (rel., job 5767868), same code snapshot/settings, only --relativistic differs.
"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P

ap = argparse.ArgumentParser()
ap.add_argument("--cons", default="Outputs/dynamics_1ns"); ap.add_argument("--rel", default="Outputs/dynamics_1ns_rel"); ap.add_argument("--twotemp", default="Outputs/twotemp/evolution_bccFe_exact.csv")
ap.add_argument("--phph", default="on"); ap.add_argument("--t_max", type=float, default=1000.0); ap.add_argument("--out_dir", default="Outputs/paper")
a = ap.parse_args(); P.style(); os.makedirs(a.out_dir, exist_ok=True)
rd = lambda d: pd.read_csv(os.path.join(d, f"N40_s0.1_{a.phph}", "observables_dynamics.txt"), sep="\t")
c, r, tt = rd(a.cons), rd(a.rel), pd.read_csv(a.twotemp)
c, r, tt = [x[x.iloc[:, 1 if x is not tt else 0] <= a.t_max] if False else x for x in (c, r, tt)]
cm, cp = "#c0392b", "#2E4A7D"
S, Nq = 1.1, 64000
fig, ax = plt.subplots(5, 1, figsize=(3.4, 7.8), sharex=True, gridspec_kw=dict(height_ratios=[2.6, 1.1, 1.1, 1.1, 1.1], hspace=0.09))
for d, ls, lw, al in ((c, "-", 1.3, 0.45), (r, "--", 1.0, 1.0)):
    ax[0].plot(d.Time_ps, d.T_mag_fit_K, color=cm, ls=ls, lw=lw, alpha=al); ax[0].plot(d.Time_ps, d.T_phon_fit_K, color=cp, ls=ls, lw=lw, alpha=al)
ax[0].plot(tt.t_ps, tt.Tm_K, ":", color="k", lw=0.9); ax[0].plot(tt.t_ps, tt.Tp_K, ":", color="k", lw=0.9); ax[0].set_ylabel(r"$T^*$ (K)")
from matplotlib.lines import Line2D
ax[0].legend(handles=[Line2D([], [], color="0.4", lw=1.3, alpha=0.5, label="number-conserving"), Line2D([], [], color="0.2", ls="--", lw=1.0, label="+ relativistic"), Line2D([], [], color="k", ls=":", lw=0.9, label="2TM")], frameon=False, fontsize=6, loc="upper right")
for d, ls, lw, al in ((c, "-", 1.3, 0.45), (r, "--", 1.0, 1.0)):
    ax[1].plot(d.Time_ps, 100 * (d.N_mag / d.N_mag.iloc[0] - 1), color="k", ls=ls, lw=lw, alpha=al); ax[2].plot(d.Time_ps, d.mu_mag_meV, color=cm, ls=ls, lw=lw, alpha=al)
ax[1].set_ylabel(r"$\Delta N_\mathrm{m}/N_\mathrm{m}(0)$ (%)"); ax[2].set_ylabel(r"$\mu_\mathrm{m}$ (meV)")
for d, ls, lw, al in ((c, "-", 1.3, 0.45), (r, "--", 1.0, 1.0)): ax[3].plot(d.Time_ps, 100 * (d.N_mag.iloc[0] - d.N_mag) / (Nq * S), color="k", ls=ls, lw=lw, alpha=al)
ax[3].plot(tt.t_ps, 100 * tt.dM_over_M0, ":", color="k", lw=0.9); ax[3].set_ylabel(r"$\Delta M/M_0$ (%)")
ax[4].plot(r.Time_ps, r.T_mag_fit_K - c.T_mag_fit_K, color=cm, label=r"$\Delta T^*_\mathrm{m}$"); ax[4].plot(r.Time_ps, r.T_phon_fit_K - c.T_phon_fit_K, color=cp, label=r"$\Delta T^*_\mathrm{p}$")
ax[4].set_ylabel(r"rel $-$ cons (K)"); ax[4].legend(frameon=False, fontsize=6, loc="best"); ax[4].set_xlabel(r"$t$ (ps)"); ax[4].set_xlim(0, a.t_max)
for x, l in zip(ax, "abcde"): x.text(0.03, 0.93, f"({l})", transform=x.transAxes, fontweight="bold", va="top", bbox=dict(fc="w", ec="none", pad=1.0, alpha=0.8))
fig.subplots_adjust(left=0.2, right=0.97, top=0.99, bottom=0.05); P.save(fig, a.out_dir, f"boltzmann_rel_vs_cons_phph{a.phph}")
print("t(ps)  dN/N_rel(%)  mu_cons  mu_rel   T*m cons/rel     T*p cons/rel")
for t in (10, 50, 100, 200, 500, 1000):
    i = np.argmin(abs(r.Time_ps - t)); x, y = c.iloc[i], r.iloc[i]
    print(f"{y.Time_ps:6.0f} {100*(y.N_mag/r.N_mag.iloc[0]-1):8.3f} {x.mu_mag_meV:8.4f} {y.mu_mag_meV:8.4f}  {x.T_mag_fit_K:7.2f}/{y.T_mag_fit_K:7.2f}  {x.T_phon_fit_K:7.2f}/{y.T_phon_fit_K:7.2f}")
