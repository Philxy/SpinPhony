"""
Two-temperature-model relaxation versus the microscopic bare dynamics (PRB style, python/pub_style.py).

    python python/plot_2TM_vs_micro.py [--twotm FILE.csv] [--micro RUN_DIR ...] [--labels L1 L2 ...] [--logt] [--out DIR]

2TM (columns Time(ps), Tm(K), Tp(K) of the separately computed BTE/2TM csv, default Outputs/dynamics/dyn_20261112/temperature_evolution_bte_output.csv):
dashed lines. Microscopic dynamics (observables_dynamics.txt of each RUN_DIR): solid lines, the thermal-fit temperatures T_mag_fit_K and T_phon_fit_K
(fit of N and E including the magnon chemical potential mu, NOT the mu = 0 effective temperatures). Magnons orange, phonons blue.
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
ap.add_argument("--twotm", default="Outputs/dynamics/dyn_20261112/temperature_evolution_bte_output.csv")
ap.add_argument("--micro", nargs="+", default=["Outputs/dynamics/dyn_20261112/N40_s0.1_on"])
ap.add_argument("--labels", nargs="+", default=None, help="legend text of the microscopic runs (default: run folder names)")
ap.add_argument("--logt", action="store_true")
ap.add_argument("--out", default="Outputs/dynamics/dyn_20261112/figures_2TM")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

MAG, PH = "#D55E00", "#0072B2"
tm = pd.read_csv(a.twotm)
tm = tm.dropna(subset=["Time(ps)", "Tm(K)", "Tp(K)"])
fig, ax = plt.subplots(figsize=(3.4, 2.7))
ax.plot(tm["Time(ps)"], tm["Tm(K)"], ls="--", color=MAG, lw=1.4, label="magnons, 2TM")
ax.plot(tm["Time(ps)"], tm["Tp(K)"], ls="--", color=PH, lw=1.4, label="phonons, 2TM")
styles = [("-", 1.4, 1.0), ((0, (4, 1.5, 1, 1.5)), 1.2, 0.7), (":", 1.2, 0.7)]
for k, run in enumerate(a.micro):
    o = pd.read_csv(os.path.join(run, "observables_dynamics.txt"), sep=r"\s+")
    lab = a.labels[k] if a.labels and k < len(a.labels) else os.path.basename(run.rstrip("/"))
    ls, lw, al = styles[min(k, len(styles) - 1)]
    ax.plot(o.Time_ps, o.T_mag_fit_K, ls=ls, color=MAG, lw=lw, alpha=al, label=f"magnons, {lab}")
    ax.plot(o.Time_ps, o.T_phon_fit_K, ls=ls, color=PH, lw=lw, alpha=al, label=f"phonons, {lab}")
    print(f"{lab}: t = {o.Time_ps.iloc[-1]:g} ps  T_mag {o.T_mag_fit_K.iloc[-1]:.1f} K  T_phon {o.T_phon_fit_K.iloc[-1]:.1f} K")
print(f"2TM: t = {tm['Time(ps)'].iloc[-1]:g} ps  T_mag {tm['Tm(K)'].iloc[-1]:.1f} K  T_phon {tm['Tp(K)'].iloc[-1]:.1f} K")
if a.logt:
    ax.set_xscale("log"); ax.set_xlim(0.5, None)
else:
    ax.set_xlim(0, None)
ax.set_xlabel("time (ps)")
ax.set_ylabel("temperature (K)")
ax.legend(frameon=False, fontsize=6.5, loc="upper right")
fig.tight_layout(pad=0.4)
base = os.path.join(a.out, "temperature_2TM_vs_micro" + ("_logt" if a.logt else ""))
fig.savefig(base + ".pdf"); fig.savefig(base + ".png")
print("wrote", base + ".png")
