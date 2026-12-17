"""
Boltzmann dynamics (SpinPhony --dynamics, 1 ns) versus the ab-initio two-temperature model, effective temperatures over time (bcc Fe, T_mag(0) = 600 K, T_phon(0) = 300 K).

    python python/plot_boltzmann_vs_2TM.py [--dyn Outputs/dynamics_1ns] [--twotemp Outputs/twotemp/evolution_bccFe_exact_exch.csv] [--t_max 1000] [--out_dir Outputs/paper]

Boltzmann data: observables_dynamics.txt of Outputs/dynamics/dyn_default/N40_s0.1_{on,off} on the cluster (phph on / off; N = 40, sigma = 0.1 meV, dt = 1 fs, 10^6 steps),
copied to Outputs/dynamics_1ns/. Two definitions of the effective temperature (columns of that file):
  (a) mu = 0: T_eff = energy-weighted mean of the mode temperatures w / (k_B ln(1 + 1/n)) obtained by inverting n_BE mode by mode (T_eff_mag_K, T_eff_phon_K);
  (b) magnons with chemical potential: (T, mu) of the Bose distribution with the SAME magnon number N and energy E as the populations (T_mag_fit_K, mu_mag_meV);
      phonons: mu = 0, T with the same energy E (T_phon_fit_K).
2TM: python/twotemp_2TM.py (mu = 0, T_m and T_p from energy conservation, C_m, C_p and G_mp(T_m,T_p) ab initio, magnon-number-conserving rate --channel exch).
"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P
from scipy.optimize import brentq


def stationary_T(dyn, Etot=None):
    """Stationary state of the number-conserving Boltzmann dynamics: magnons (T, mu) with the magnon number N of the run, phonons T (mu = 0), common T, total energy Etot
    (default: E_tot at t = 0). Mode sets as in the dynamics: magnons w > 1e-3 meV, Gamma excluded. Returns (T*, mu*)."""
    wm = np.loadtxt(os.path.join(dyn, "w_mag_grid.csv"), delimiter=",", ndmin=2).ravel()[1:]; wp = np.loadtxt(os.path.join(dyn, "w_phon_grid.csv"), delimiter=",", ndmin=2).ravel()[3:]
    wm, wp = wm[wm > 1e-3], wp[wp > 1e-5]; o = pd.read_csv(os.path.join(dyn, "observables_dynamics.txt"), sep="\t"); N0 = o.N_mag.iloc[0]; Etot = o.E_tot_meV.iloc[0] if Etot is None else Etot
    mu_of = lambda T: brentq(lambda mu: (1 / np.expm1((wm - mu) / (P.KB * T))).sum() - N0, wm.min() - 60 * P.KB * T, wm.min() - 1e-12 * P.KB * T)
    gap = lambda T: (wm / np.expm1((wm - mu_of(T)) / (P.KB * T))).sum() + (wp / np.expm1(wp / (P.KB * T))).sum() - Etot
    T = brentq(gap, 250, 700); return T, mu_of(T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dyn", default="Outputs/dynamics_1ns"); ap.add_argument("--twotemp", default="Outputs/twotemp/evolution_bccFe_exact_exch.csv")
    ap.add_argument("--twotemp_mp", default="Outputs/twotemp/evolution_bccFe_exact.csv", help="2TM with the full magnon-phonon rate (exchange + relativistic), for the (a)-(c) figure"); ap.add_argument("--t_max", type=float, default=1000.0); ap.add_argument("--out_dir", default="Outputs/paper")
    a = ap.parse_args(); P.style(); os.makedirs(a.out_dir, exist_ok=True)
    tt = pd.read_csv(a.twotemp); tt = tt[tt.t_ps <= a.t_max]
    B = {v: pd.read_csv(os.path.join(a.dyn, f"N40_s0.1_{v}", "observables_dynamics.txt"), sep="\t") for v in ("on", "off")}
    cm, cp = "#c0392b", "#2E4A7D"
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    defs = (("T_eff_mag_K", "T_eff_phon_K"), ("T_mag_fit_K", "T_phon_fit_K"))
    for ax, (cmag, cph) in zip(axs, defs):
        for v, ls, lw, al in (("off", "-", 0.8, 0.55), ("on", "-", 1.3, 1.0)):
            b = B[v]; b = b[b.Time_ps <= a.t_max]
            ax.plot(b.Time_ps, b[cmag], color=cm, ls=ls, lw=lw, alpha=al); ax.plot(b.Time_ps, b[cph], color=cp, ls=ls, lw=lw, alpha=al)
        ax.plot(tt.t_ps, tt.Tm_K, "--", color="k", lw=0.9); ax.plot(tt.t_ps, tt.Tp_K, "--", color="k", lw=0.9)
        ax.set_xlim(0, a.t_max); ax.set_xlabel(r"$t$ (ps)")
    Tst, must = stationary_T(os.path.join(a.dyn, "N40_s0.1_on")); Tf = tt.Tm_K.iloc[-1]
    axs[0].axhline(Tf, color="0.5", ls=":", lw=0.8); axs[1].axhline(Tst, color="0.5", ls=":", lw=0.8)
    axs[0].set_ylabel("Effective temperature (K)")
    axs[0].set_title(r"(a) $\mu=0$ for magnons and phonons", fontsize=8); axs[1].set_title(r"(b) magnons with $\mu$ ($N$, $E$ conserved)", fontsize=8)
    from matplotlib.lines import Line2D
    axs[0].text(995, Tf + 4, rf"$T_f={Tf:.1f}$ K", fontsize=6, ha="right", color="0.35"); axs[1].text(995, Tst - 5, rf"$T^*={Tst:.1f}$ K ($\mu^*={must:.2f}$ meV)", fontsize=6, ha="right", va="top", color="0.35")
    h = [Line2D([], [], color=cm, lw=1.3, label="magnons, Boltzmann"), Line2D([], [], color=cp, lw=1.3, label="phonons, Boltzmann"), Line2D([], [], color=cm, lw=0.8, alpha=0.55, label="magnons, phph off"),
         Line2D([], [], color="k", ls="--", lw=0.9, label=r"2TM ($T_m$, $T_p$)")]
    axs[1].legend(handles=h, frameon=False, fontsize=6, loc="center right")
    fig.tight_layout(); P.save(fig, a.out_dir, "boltzmann_vs_2TM_Teff")
    # (a)-(c) of the manuscript figure: BTE reference-state temperatures, magnetization, chemical potential, with the 2TM (full mp rate)
    t2 = pd.read_csv(a.twotemp_mp); t2 = t2[t2.t_ps <= a.t_max]; b = B["on"]; b = b[b.Time_ps <= a.t_max]; S = 1.1; Nq = 64000
    fig, ax = plt.subplots(3, 1, figsize=(3.4, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.1, 1.1], hspace=0.08))
    ax[0].plot(b.Time_ps, b.T_mag_fit_K, color=cm, label=r"$T^*_\mathrm{m}$ (BTE)"); ax[0].plot(b.Time_ps, b.T_phon_fit_K, color=cp, label=r"$T^*_\mathrm{p}$ (BTE)")
    ax[0].plot(t2.t_ps, t2.Tm_K, "--", color=cm, lw=1.0, label=r"$T_\mathrm{m}$ (2TM)"); ax[0].plot(t2.t_ps, t2.Tp_K, "--", color=cp, lw=1.0, label=r"$T_\mathrm{p}$ (2TM)"); ax[0].set_ylabel(r"$T$ (K)"); ax[0].legend(frameon=False, fontsize=6, loc="upper right")
    ax[1].plot(b.Time_ps, 100 * (b.N_mag.iloc[0] - b.N_mag) / (Nq * S), color="k", label="BTE"); ax[1].plot(t2.t_ps, 100 * t2.dM_over_M0, "--", color="k", lw=1.0, label="2TM"); ax[1].set_ylabel(r"$\Delta M/M_0$ (%)"); ax[1].legend(frameon=False, fontsize=6, loc="center right")
    ax[2].plot(b.Time_ps, b.mu_mag_meV, color=cm); ax[2].axhline(0, color="k", ls="--", lw=1.0); ax[2].set_ylabel(r"$\mu_\mathrm{m}$ (meV)"); ax[2].set_xlabel(r"$t$ (ps)"); ax[2].set_xlim(0, a.t_max)
    for x, l, yy in zip(ax, "abc", (0.93, 0.62, 0.62)): x.text(0.03, yy, f"({l})", transform=x.transAxes, fontweight="bold", va="top")
    fig.subplots_adjust(left=0.19, right=0.97, top=0.98, bottom=0.09); P.save(fig, a.out_dir, "dynamics_abc_2TM")
    o_ = B["on"]; print(f"BTE energy drift (phph on): E_tot(1 ns)/E_tot(0) - 1 = {100*(o_.E_tot_meV.iloc[-1]/o_.E_tot_meV.iloc[0]-1):.3f} %; stationary state of the conserving BTE: T* = {Tst:.3f} K, mu* = {must:.3f} meV; "
          f"with E_tot(1 ns): T* = {stationary_T(os.path.join(a.dyn, 'N40_s0.1_on'), o_.E_tot_meV.iloc[-1])[0]:.3f} K; 2TM T_f = {Tf:.3f} K")
    for v in ("on", "off"):
        b = B[v].iloc[-1]; print(f"Boltzmann phph {v}, t = {b.Time_ps:g} ps: T_eff mag/phon = {b.T_eff_mag_K:.2f}/{b.T_eff_phon_K:.2f} K, fit mag (mu = {b.mu_mag_meV:.3f} meV)/phon = {b.T_mag_fit_K:.2f}/{b.T_phon_fit_K:.2f} K")
    e = tt.iloc[-1]; print(f"2TM, t = {e.t_ps:g} ps: T_m/T_p = {e.Tm_K:.2f}/{e.Tp_K:.2f} K")
    for t in (1, 5, 10, 20, 50, 100, 200, 500):
        i = np.argmin(abs(B["on"].Time_ps - t)); j = np.argmin(abs(tt.t_ps - t)); b = B["on"].iloc[i]
        print(f"t = {t:4d} ps  Boltz(on): T_eff {b.T_eff_mag_K:6.1f}/{b.T_eff_phon_K:6.1f}  fit {b.T_mag_fit_K:6.1f}/{b.T_phon_fit_K:6.1f} (mu {b.mu_mag_meV:.3f})   2TM: {tt.Tm_K.iloc[j]:6.1f}/{tt.Tp_K.iloc[j]:6.1f}")


if __name__ == "__main__":
    main()
