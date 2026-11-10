"""
Energy conservation and temperatures of a bare dynamics run (observables_dynamics.txt), PRB style (python/pub_style.py).

    python python/plot_dynamics_energy_temperature.py RUN_DIR [--compare OTHER_RUN_DIR] [--labels with without] [--logt] [--out DIR]

Figure 1 (energy_vs_time):   (a) energy per unit cell of the magnon and phonon subsystems and the total, (b) relative change of the total energy.
Figure 2 (temperature_vs_time): (a) thermal-fit temperatures T_mag, T_phon (N and E fit including the magnon chemical potential mu) solid, the
                             mu = 0 effective temperatures T_eff of the legacy definition dashed; (b) mu_mag.
Second run (--compare) in lighter colour and dash-dotted. Energies: sum over the grid / number of q-points (meV per cell).
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pub_style  # noqa: F401

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--compare", default=None)
ap.add_argument("--labels", nargs=2, default=None, metavar=("RUN", "COMPARE"))
ap.add_argument("--logt", action="store_true", help="logarithmic time axis")
ap.add_argument("--out", default=None)
a = ap.parse_args()

MAG, PH, TOT = "#D55E00", "#0072B2", "#000000"


def read(run):
    o = pd.read_csv(os.path.join(run, "observables_dynamics.txt"), sep=r"\s+")
    n_q = None
    pf = os.path.join(run, "params.txt")
    if os.path.exists(pf):
        for line in open(pf):
            if line.startswith("N="):
                n_q = int(line.strip().split("=")[1]) ** 3
    if n_q is None:
        raise SystemExit(f"no params.txt with N= in {run}")
    return o, n_q


runs = [(read(a.run), "-", 1.0, a.labels[0] if a.labels else os.path.basename(a.run.rstrip("/")))]
if a.compare:
    runs.append((read(a.compare), (0, (4, 1.5, 1, 1.5)), 0.55, a.labels[1] if a.labels else os.path.basename(a.compare.rstrip("/"))))
out = a.out or os.path.join(a.run, "figures_dynamics")
os.makedirs(out, exist_ok=True)
sfx = "_logt" if a.logt else ""


def tax(ax):
    t0 = [o.Time_ps[o.Time_ps > 0].min() for (o, _), *_ in runs]
    if a.logt:
        ax.set_xscale("log"); ax.set_xlim(min(t0), None)
    else:
        ax.set_xlim(0, None)
    ax.set_xlabel("time (ps)")


# ---- 1. energy
fig, ax = plt.subplots(2, 1, figsize=(3.4, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[1.35, 1]))
for (o, nq), ls, al, lab in runs:
    t = o.Time_ps
    ax[0].plot(t, o.E_mag_meV / nq, ls=ls, color=MAG, alpha=al, lw=1.2, label=f"magnons ({lab})")
    ax[0].plot(t, o.E_phon_meV / nq, ls=ls, color=PH, alpha=al, lw=1.2, label=f"phonons ({lab})")
    ax[0].plot(t, o.E_tot_meV / nq, ls=ls, color=TOT, alpha=al, lw=1.2, label=f"total ({lab})")
    ax[1].plot(t, 100.0 * (o.E_tot_meV / o.E_tot_meV.iloc[0] - 1.0), ls=ls, color=TOT, alpha=al, lw=1.2)
ax[0].set_ylabel("energy per cell (meV)")
ax[1].set_ylabel(r"$\Delta E_{tot}/E_{tot}(0)$ (%)")
ax[1].axhline(0, color="0.6", lw=0.6)
tax(ax[1])
ax[0].legend(frameon=False, loc="center right", fontsize=7)
for l, t in zip("ab", ax):
    t.text(0.03, 0.93, f"({l})", transform=t.transAxes, va="top")
fig.tight_layout(pad=0.4, h_pad=0.4)
fig.savefig(os.path.join(out, f"energy_vs_time{sfx}.pdf")); fig.savefig(os.path.join(out, f"energy_vs_time{sfx}.png")); plt.close(fig)

# ---- 2. temperature
fig, ax = plt.subplots(2, 1, figsize=(3.4, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
for (o, nq), ls, al, lab in runs:
    t = o.Time_ps
    ax[0].plot(t, o.T_mag_fit_K, ls=ls, color=MAG, alpha=al, lw=1.3, label=rf"$T_{{mag}}$ ({lab})")
    ax[0].plot(t, o.T_phon_fit_K, ls=ls, color=PH, alpha=al, lw=1.3, label=rf"$T_{{phon}}$ ({lab})")
    ax[0].plot(t, o.T_eff_mag_K, ls=":", color=MAG, alpha=al * 0.8, lw=0.9)
    ax[0].plot(t, o.T_eff_phon_K, ls=":", color=PH, alpha=al * 0.8, lw=0.9)
    ax[1].plot(t, o.mu_mag_meV, ls=ls, color=MAG, alpha=al, lw=1.3)
ax[0].plot([], [], ":", color="0.3", lw=0.9, label=r"$\mu=0$ effective $T_{eff}$")
ax[0].set_ylabel("temperature (K)")
ax[1].set_ylabel(r"$\mu_{mag}$ (meV)")
tax(ax[1])
ax[0].set_ylim(top=ax[0].get_ylim()[1] + 0.06 * (ax[0].get_ylim()[1] - ax[0].get_ylim()[0]))      # headroom for the panel letter
ax[1].legend(*ax[0].get_legend_handles_labels(), frameon=False, loc="lower right", fontsize=6.5, ncol=1, handlelength=2.2)      # free space of panel (b)
for l, t in zip("ab", ax):
    t.text(0.03, 0.95 if l == "a" else 0.93, f"({l})", transform=t.transAxes, va="top")
fig.tight_layout(pad=0.4, h_pad=0.4)
fig.savefig(os.path.join(out, f"temperature_vs_time{sfx}.pdf")); fig.savefig(os.path.join(out, f"temperature_vs_time{sfx}.png")); plt.close(fig)
print("figures in", out)
for (o, nq), _, _, lab in runs:
    print(f"{lab}: E_tot drift {100 * (o.E_tot_meV.iloc[-1] / o.E_tot_meV.iloc[0] - 1):+.3f} %, final T_mag {o.T_mag_fit_K.iloc[-1]:.1f} K, "
          f"T_phon {o.T_phon_fit_K.iloc[-1]:.1f} K, mu {o.mu_mag_meV.iloc[-1]:.3f} meV, t_end {o.Time_ps.iloc[-1]:g} ps")
