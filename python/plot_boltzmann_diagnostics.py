"""
Particle-number and energy bookkeeping of the 1 ns Boltzmann dynamics of bcc Fe, and the magnon temperature for the different possible definitions.

    python python/plot_boltzmann_diagnostics.py [--dyn Outputs/dynamics_1ns] [--twotemp Outputs/twotemp/evolution_bccFe_exact.csv] [--t_max 1000] [--out_dir Outputs/paper]

Figure boltzmann_N_E_vs_t:
  (a) relative change of the magnon number N_mag(t)/N_mag(0) - 1 (Boltzmann: exactly 0, the vertex conserves the magnon number; 2TM: n_BE(T_m(t)) changes) and of the phonon number
  (b) energy changes of magnons, phonons and the total, each divided by the energy released by the magnons, Delta = E_mag(0) - E_mag(1 ns), so that the three share one scale
      (Boltzmann solid, 2TM dashed)
  (c) drift of the total energy of the Boltzmann runs (phonon-phonon scattering on / off) in % of E_tot(0) - the numerical broadening error, ideally 0
Figure boltzmann_Tmag_definitions: the magnon temperature from
  T_N     mu = 0, same magnon NUMBER as the populations         sum n_BE(w;T) = N(t)
  T_E     mu = 0, same ENERGY (the 2TM definition)              sum w n_BE(w;T) = E_mag(t)
  T_avg   mu = 0, energy-weighted mean of the mode temperatures (T_eff_mag_K of observables_dynamics.txt; no thermodynamic meaning)
  T*      (T, mu) with the same number AND energy (T_mag_fit_K, mu_mag_meV)
and the 2TM T_m. A table of the values at selected times is printed.
"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dyn", default="Outputs/dynamics_1ns"); ap.add_argument("--twotemp", default="Outputs/twotemp/evolution_bccFe_exact.csv")
    ap.add_argument("--t_max", type=float, default=1000.0); ap.add_argument("--stride", type=int, default=2, help="every n-th observation for the temperature inversions"); ap.add_argument("--out_dir", default="Outputs/paper")
    a = ap.parse_args(); P.style(); os.makedirs(a.out_dir, exist_ok=True)
    B = {v: pd.read_csv(os.path.join(a.dyn, f"N40_s0.1_{v}", "observables_dynamics.txt"), sep="\t") for v in ("on", "off")}
    tt = pd.read_csv(a.twotemp); tt = tt[tt.t_ps <= a.t_max]; b = B["on"]; b = b[b.Time_ps <= a.t_max].reset_index(drop=True)
    cm, cp = "#c0392b", "#2E4A7D"
    # ---------------- number and energy
    fig, ax = plt.subplots(3, 1, figsize=(3.4, 6.0), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1.2, 0.8], hspace=0.1))
    dN = 100 * (b.N_mag / b.N_mag.iloc[0] - 1); ax[0].plot(b.Time_ps, dN, color=cm, label="magnons, BTE")
    ax[0].plot(b.Time_ps, 100 * (b.N_phon / b.N_phon.iloc[0] - 1), color=cp, lw=0.9, label="phonons, BTE"); ax[0].plot(tt.t_ps, 100 * (tt.n_mag_per_cell / tt.n_mag_per_cell.iloc[0] - 1), "--", color=cm, lw=1.0, label="magnons, 2TM")
    ax[0].set_ylabel(r"$\Delta N/N(0)$ (%)"); ax[0].legend(frameon=False, fontsize=6, loc="center right")
    D = b.E_mag_meV.iloc[0] - b.E_mag_meV.iloc[-1]
    for col, e, lab in ((cm, b.E_mag_meV, "magnons"), (cp, b.E_phon_meV, "phonons"), ("k", b.E_tot_meV, "total")): ax[1].plot(b.Time_ps, (e - e.iloc[0]) / D, color=col, label=lab + ", BTE")
    D2 = tt.Um_J_m3.iloc[0] - tt.Um_J_m3.iloc[-1]
    for col, e in ((cm, tt.Um_J_m3), (cp, tt.Up_J_m3), ("k", tt.Um_J_m3 + tt.Up_J_m3)): ax[1].plot(tt.t_ps, (e - e.iloc[0]) / D2, "--", color=col, lw=1.0)
    ax[1].plot([], [], "--", color="0.3", lw=1.0, label="2TM"); ax[1].set_ylabel(r"$\Delta E/\Delta_\mathrm{m}$"); ax[1].legend(frameon=False, fontsize=6, loc="center right", bbox_to_anchor=(1.0, 0.72))
    for v, ls, lw in (("off", "-", 0.8), ("on", "-", 1.3)):
        o = B[v]; o = o[o.Time_ps <= a.t_max]; ax[2].plot(o.Time_ps, 100 * (o.E_tot_meV / o.E_tot_meV.iloc[0] - 1), color="k", ls=ls, lw=lw, alpha=1.0 if v == "on" else 0.5, label=f"phph {v}")
    ax[2].set_ylabel(r"$\Delta E_\mathrm{tot}/E_\mathrm{tot}(0)$ (%)"); ax[2].set_xlabel(r"$t$ (ps)"); ax[2].set_xlim(0, a.t_max); ax[2].legend(frameon=False, fontsize=6, loc="lower right")
    for x, l, yy in zip(ax, "abc", (0.93, 0.93, 0.93)): x.text(0.03, yy, f"({l})", transform=x.transAxes, fontweight="bold", va="top", bbox=dict(fc="w", ec="none", pad=1.0, alpha=0.8))
    fig.subplots_adjust(left=0.2, right=0.97, top=0.99, bottom=0.07); P.save(fig, a.out_dir, "boltzmann_N_E_vs_t")
    print(f"magnon number: max |N(t)/N(0) - 1| = {np.abs(b.N_mag / b.N_mag.iloc[0] - 1).max():.1e} (BTE), {100*(tt.n_mag_per_cell.iloc[-1]/tt.n_mag_per_cell.iloc[0]-1):.1f} % at {tt.t_ps.iloc[-1]:g} ps (2TM); phonon number +{100*(b.N_phon.iloc[-1]/b.N_phon.iloc[0]-1):.2f} % (BTE)")
    for v in ("on", "off"):
        o = B[v]; D_ = o.E_mag_meV.iloc[0] - o.E_mag_meV.iloc[-1]
        print(f"BTE phph {v}: E_mag {100*(o.E_mag_meV.iloc[-1]/o.E_mag_meV.iloc[0]-1):+.1f} %, E_phon {100*(o.E_phon_meV.iloc[-1]/o.E_phon_meV.iloc[0]-1):+.2f} %, E_tot {100*(o.E_tot_meV.iloc[-1]/o.E_tot_meV.iloc[0]-1):+.3f} % of its initial value; E_tot drift = {100*(o.E_tot_meV.iloc[-1]-o.E_tot_meV.iloc[0])/D_:.1f} % of the energy released by the magnons")
    # ---------------- magnon temperature definitions (mu = 0 inversions over all modes except Gamma, as the populations of the run)
    wm = np.loadtxt(os.path.join(a.dyn, "N40_s0.1_on", "w_mag_grid.csv"), delimiter=",", ndmin=2).ravel()[1:]; wm = wm[wm > 1e-5]
    nbe = lambda T: 1.0 / np.expm1(wm / (P.KB * T))
    rows = b.iloc[::a.stride]; TN = [brentq(lambda T: nbe(T).sum() - N, 20, 5000) for N in rows.N_mag]; TE = [brentq(lambda T: (wm * nbe(T)).sum() - E, 20, 5000) for E in rows.E_mag_meV]
    fig, ax = plt.subplots(figsize=(3.4, 3.1))
    ax.plot(rows.Time_ps, TN, color="#8e44ad", ls="-.", label=r"$\mu=0$, same $N$")
    ax.plot(b.Time_ps, b.T_eff_mag_K, color="#e67e22", ls=":", label=r"$\mu=0$, mode average")
    ax.plot(rows.Time_ps, TE, color=cm, ls="--", label=r"$\mu=0$, same $E$")
    ax.plot(b.Time_ps, b.T_mag_fit_K, color=cm, lw=1.3, label=r"$(T,\mu)$, same $N$ and $E$"); ax.plot(tt.t_ps, tt.Tm_K, color="k", lw=0.9, label=r"2TM $T_\mathrm{m}$")
    ax.plot(b.Time_ps, b.T_phon_fit_K, color=cp, lw=1.0, label=r"phonons"); ax.set_xlim(0, a.t_max); ax.set_xlabel(r"$t$ (ps)"); ax.set_ylabel(r"magnon temperature (K)"); ax.legend(frameon=False, fontsize=6, loc="upper right", bbox_to_anchor=(1.0, 0.93))
    fig.tight_layout(); P.save(fig, a.out_dir, "boltzmann_Tmag_definitions")
    print("\n   t(ps)   T_N     T_avg   T_E     T*(mu)  mu(meV)  2TM Tm   T_phon")
    for t in (0, 1, 5, 10, 20, 50, 100, 200, 500, 1000):
        i = np.argmin(abs(b.Time_ps - t)); j = np.argmin(abs(rows.Time_ps - t)); k = np.argmin(abs(tt.t_ps - t)); r = b.iloc[i]
        print(f"{r.Time_ps:7.1f} {TN[j]:7.1f} {r.T_eff_mag_K:7.1f} {TE[j]:7.1f} {r.T_mag_fit_K:7.1f} {r.mu_mag_meV:7.3f} {tt.Tm_K.iloc[k]:8.1f} {r.T_phon_fit_K:8.1f}")


if __name__ == "__main__":
    main()
