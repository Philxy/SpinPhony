"""
Magnon effective temperature of the 1 ns bcc Fe Boltzmann runs (40^3, sigma 0.1, phph on) under three mappings, from the magnon
number N_mag(t) and energy E_mag(t) of observables_dynamics.txt. The Gamma magnon has n = 0 in the run and is excluded from the
BE sums (the in-code fit drops it too once mu > 0.011 meV), so mu is bounded by the lowest nonzero magnon energy 0.441 meV:
  (1) N and E matched, free mu:   sum n_BE(T,mu) = N,  sum eps n_BE(T,mu) = E      (manuscript Eq. fit_magnons; = column T_mag_fit_K)
  (2) E matched only, mu = 0:     sum eps n_BE(T,0) = E
  (3) N and E at mu = 0:          overdetermined -> least squares in the relative residuals (N(T)/N-1)^2 + (E(T)/E-1)^2
Phonons: T*_p (energy matched, mu = 0, column T_phon_fit_K) for reference. Both runs (number-conserving, relativistic) from their own files.
    python3 python/plot_magnon_T_mappings.py
"""
import os, sys
LIN = "--linear" in sys.argv   # linear time axis
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.optimize import brentq, minimize_scalar

KB = 0.08617333262
RUNS = [("number-conserving", "Outputs/dynamics_1ns/N40_s0.1_on"), ("with relativistic channel", "Outputs/dynamics_1ns_rel/N40_s0.1_on")]
OUT = "Outputs/dynamics_1ns_rel/figures_triple/magnon_T_mappings"
FIG = OUT + ("_linear" if LIN else "")


def NE(w, T, mu=0.0):
    n = 1.0 / np.expm1((w - mu) / (KB * T)); return n.sum(), (w * n).sum()


def fit_free(w, N0, E0):
    def mu_of_T(T): return brentq(lambda m: NE(w, T, m)[0] - N0, w.min() - 200 * KB * T, w.min() - 1e-10 * KB * T, xtol=1e-14)
    T = brentq(lambda T: NE(w, T, mu_of_T(T))[1] - E0, 20, 5000, xtol=1e-8); return T, mu_of_T(T)


fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, (lab, run) in zip(axs, RUNS):
    obs = pd.read_csv(os.path.join(run, "observables_dynamics.txt"), sep="\t")
    w = np.loadtxt(os.path.join(run, "w_mag_grid.csv")); w = np.delete(w, np.argmin(w))   # Gamma magnon (0.011 meV): n = 0 throughout the run (not dynamical), so it is left out of the BE sums
    assert len(w) == 63999 and w.min() > 0.4
    t = obs.Time_ps.values; T1 = np.empty(len(t)); mu1 = np.empty(len(t)); T2 = np.empty(len(t)); T3 = np.empty(len(t)); TN = np.empty(len(t))
    for i, (N0, E0) in enumerate(zip(obs.N_mag.values, obs.E_mag_meV.values)):
        T1[i], mu1[i] = fit_free(w, N0, E0)
        T2[i] = brentq(lambda T: NE(w, T)[1] - E0, 1, 5000, xtol=1e-8)
        TN[i] = brentq(lambda T: NE(w, T)[0] - N0, 1, 5000, xtol=1e-8)
        T3[i] = minimize_scalar(lambda T: (NE(w, T)[0] / N0 - 1) ** 2 + (NE(w, T)[1] / E0 - 1) ** 2, bounds=(min(T2[i], TN[i]) - 1, max(T2[i], TN[i]) + 1), method="bounded", options=dict(xatol=1e-6)).x
    dev = np.nanmax(np.abs(T1 - obs.T_mag_fit_K.values))
    print(f"{lab}: |T1 - T_mag_fit_K| max {dev:.3f} K; mu range {mu1.min():.3f}..{mu1.max():.3f} meV; at 1 ns: T1 {T1[-1]:.1f}, T2 {T2[-1]:.1f}, "
          f"T3 {T3[-1]:.1f}, T_N-only {TN[-1]:.1f}, T_p {obs.T_phon_fit_K.values[-1]:.1f} K")
    pd.DataFrame(dict(Time_ps=t, T_NE_freemu_K=T1, mu_meV=mu1, T_E_mu0_K=T2, T_NE_mu0_lsq_K=T3, T_N_mu0_K=TN, T_phon_fit_K=obs.T_phon_fit_K)).to_csv(f"{OUT}_{lab.split()[0].replace('-', '_')}.csv", index=False)
    ax.plot(t, T1, color="#C85A32", lw=1.6, label=r"(1) $N$ & $E$, free $\mu_\mathrm{m}$")
    ax.plot(t, T2, color="#1D4E89", lw=1.4, ls="--", label=r"(2) $E$ only, $\mu_\mathrm{m}=0$")
    ax.plot(t, T3, color="#3A8B4F", lw=1.4, ls="-.", label=r"(3) $N$ & $E$ (least sq.), $\mu_\mathrm{m}=0$")
    ax.plot(t, obs.T_phon_fit_K, color="0.4", lw=1.0, ls=":", label=r"phonons $T^*_\mathrm{p}$")
    (None if LIN else ax.set_xscale("symlog", linthresh=1)); ax.set_xlim(0, 1000); ax.set_xlabel("Time (ps)"); ax.set_title(f"bcc Fe 40$^3$, {lab}", fontsize=9)
    ins = ax.inset_axes([0.5, 0.55, 0.42, 0.25] if LIN else [0.12, 0.42, 0.33, 0.25]); ins.plot(t, mu1, color="#C85A32", lw=1); (None if LIN else ins.set_xscale("symlog", linthresh=1)); ins.set_xlim(0, 1000)
    ins.set_ylabel(r"$\mu_\mathrm{m}$ (meV)", fontsize=6); ins.tick_params(labelsize=6)
axs[0].set_ylabel("Magnon temperature (K)")
if LIN: axs[1].legend(frameon=False, fontsize=7, loc="lower right", bbox_to_anchor=(1, 0.2))
else: axs[0].legend(frameon=False, fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(FIG + ".png", dpi=200); fig.savefig(FIG + ".pdf"); print("wrote", FIG + ".png")
