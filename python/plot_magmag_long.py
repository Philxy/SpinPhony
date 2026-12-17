"""
Four-way comparison of the long bare dynamics of bcc Fe (T_mag 600 K -> T_phon 300 K): four-magnon scattering on/off x three-phonon on/off
(runs of Outputs/magmag_dev/mm_dyn2.sh, observables_dynamics.txt).

    python python/plot_magmag_long.py --dir Outputs/magmag_dev/dyn600_long --tag 2ns --N 20 --out Outputs/magmag_dev/dyn600_long/figures

Figure magmag_long_4way (PRB column width, PDF + PNG):
  (a) T*_m (thermal fit with mu, from the magnon energy and number) and T*_p (phonon energy), log time axis
  (b) magnon chemical potential mu(t)
  (c) T*_m - T*_p (log scale): relaxation of the magnon-phonon temperature gap
  (d) accumulated change of the total energy per cell in % of the initial magnon energy (Gaussian broadening of the collision
      integrals; exactly zero with a delta function)
Figure magmag_long_energy_<tag>:
  (a) magnon energy E_m(t), (b) phonon energy change E_p(t) - E_p(0), (c) total energy change E_tot(t) - E_tot(0), all per unit cell
  (energies relative to the magnon/phonon vacuum), (d) magnetization M/M_0 = 1 - N_m/(N S) (magnon number N_m, N cells, spin S per cell);
  without relativistic channels both collision integrals conserve N_m, so M is constant.
colour: four-magnon on (orange) / off (grey); line: three-phonon on (solid) / off (dashed).
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_Gmp_rel_paper import save, style

COL = 3.375


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="Outputs/magmag_dev/dyn600_long")
    ap.add_argument("--tag", default="2ns")
    ap.add_argument("--N", type=int, default=20)
    ap.add_argument("--tmin", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--S", type=float, default=1.1, help="spin per cell (bcc Fe 1.1) for M/M0 = 1 - N_m/(N S)")
    a = ap.parse_args()
    style()
    out = a.out or os.path.join(a.dir, "figures")
    cfg = [("on", "on", "#D55E00", "-"), ("on", "off", "#D55E00", "--"), ("off", "on", "0.35", "-"), ("off", "off", "0.35", "--")]
    fig, axs = plt.subplots(4, 1, figsize=(COL, 6.6), sharex=True, gridspec_kw=dict(height_ratios=[1.5, 0.9, 1.1, 0.9]))
    ncell = a.N ** 3
    for mm, ph, col, ls in cfg:
        run = os.path.join(a.dir, f"N{a.N}_{a.tag}_mm{mm}_ph{ph}")
        d = pd.read_csv(os.path.join(run, "observables_dynamics.txt"), sep="\t")
        t = d.Time_ps.to_numpy()
        m = t >= a.tmin
        lab = f"4-magnon {mm}, 3-phonon {ph}"
        axs[0].plot(t[m], d.T_mag_fit_K[m], ls, color=col, lw=1.0, label=lab)
        axs[0].plot(t[m], d.T_phon_fit_K[m], ls, color="#0072B2" if mm == "on" else "#7fb8de", lw=0.8)
        axs[1].plot(t[m], d.mu_mag_meV[m], ls, color=col, lw=1.0)
        axs[2].plot(t[m], (d.T_mag_fit_K - d.T_phon_fit_K)[m], ls, color=col, lw=1.0)
        E = d.E_tot_meV.to_numpy()
        axs[3].plot(t[m], 100 * (E[m] - E[0]) / d.E_mag_meV.iloc[0], ls, color=col, lw=1.0)
    axs[0].plot([], [], "-", color="#0072B2", lw=0.8, label=r"$T^*_{\mathrm{p}}$ (blue)")
    axs[0].set_ylabel(r"$T^*_{\mathrm{m}}$, $T^*_{\mathrm{p}}$ (K)")
    axs[0].legend(frameon=False, fontsize=5.5, loc="upper right")
    axs[1].set_ylabel(r"$\mu_{\mathrm{m}}$ (meV)")
    axs[2].set_ylabel(r"$T^*_{\mathrm{m}} - T^*_{\mathrm{p}}$ (K)")
    axs[2].set_yscale("log")
    axs[3].set_ylabel(r"$\Delta E_{\mathrm{tot}}/E_{\mathrm{m}}(0)$ (%)")
    axs[3].set_xlabel("time (ps)")
    axs[3].set_xscale("log")
    axs[3].set_xlim(a.tmin, None)
    for ax, l in zip(axs, "abcd"):
        ax.text(0.02, 0.85, f"({l})", transform=ax.transAxes, fontsize=8)
    axs[0].set_title(rf"bcc Fe, ${a.N}^3$, $T_{{\mathrm{{m}}}}(0) = 600$ K, $T_{{\mathrm{{p}}}}(0) = 300$ K", fontsize=7)
    fig.tight_layout(h_pad=0.25)
    save(fig, out, f"magmag_long_4way_{a.tag}")

    # ---------------------------------------------------------------- energies and magnetization
    fig, axs = plt.subplots(4, 1, figsize=(COL, 6.4), sharex=True)
    for mm, ph, col, ls in cfg:
        run = os.path.join(a.dir, f"N{a.N}_{a.tag}_mm{mm}_ph{ph}")
        d = pd.read_csv(os.path.join(run, "observables_dynamics.txt"), sep="\t")
        t = d.Time_ps.to_numpy()
        m = t >= a.tmin
        Em, Ep, Et = (d[c].to_numpy() / ncell for c in ("E_mag_meV", "E_phon_meV", "E_tot_meV"))
        lab = f"4-magnon {mm}, 3-phonon {ph}"
        axs[0].plot(t[m], Em[m], ls, color=col, lw=1.0, label=lab)
        axs[1].plot(t[m], (Ep - Ep[0])[m], ls, color=col, lw=1.0)
        axs[2].plot(t[m], (Et - Et[0])[m], ls, color=col, lw=1.0)
        M = 1.0 - d.N_mag.to_numpy() / (ncell * a.S)
        axs[3].plot(t[m], M[m], ls, color=col, lw=1.0)
        print(f"{lab:28s} E_m {Em[0]:.3f} -> {Em[-1]:.3f}, dE_p {Ep[-1] - Ep[0]:+.3f}, dE_tot {Et[-1] - Et[0]:+.3f} meV/cell;  "
              f"M/M0 {M[0]:.6f} -> {M[-1]:.6f} (rel. change {M[-1] / M[0] - 1:+.1e})")
    axs[0].set_ylabel(r"$E_{\mathrm{m}}$ (meV/cell)")
    axs[0].legend(frameon=False, fontsize=5.5, loc="upper right")
    axs[1].set_ylabel(r"$E_{\mathrm{p}} - E_{\mathrm{p}}(0)$" "\n" r"(meV/cell)")
    axs[2].set_ylabel(r"$E_{\mathrm{tot}} - E_{\mathrm{tot}}(0)$" "\n" r"(meV/cell)")
    axs[3].set_ylabel(r"$M/M_0$")
    axs[3].ticklabel_format(axis="y", useOffset=False)
    axs[3].set_xlabel("time (ps)")
    axs[3].set_xscale("log")
    axs[3].set_xlim(a.tmin, None)
    for ax, l in zip(axs, "abcd"):
        ax.text(0.02, 0.85, f"({l})", transform=ax.transAxes, fontsize=8)
    axs[0].set_title(rf"bcc Fe, ${a.N}^3$, $T_{{\mathrm{{m}}}}(0) = 600$ K, $T_{{\mathrm{{p}}}}(0) = 300$ K", fontsize=7)
    fig.tight_layout(h_pad=0.25)
    save(fig, out, f"magmag_long_energy_{a.tag}")


if __name__ == "__main__":
    main()
