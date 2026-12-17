"""
Microscopic Boltzmann dynamics (1 ns, bcc Fe, relativistic channels) with and without phonon-phonon coupling: reference-state temperatures T*_m, T*_p.
Styling identical to python/plot_dynamics_triple.py (PRB, serif, same colours).

    python python/plot_phph_on_off.py [--run_dir Outputs/dynamics_1ns_rel] [--t_max 1000] [--out_dir Outputs/paper]

Both curves of each pair come from the same code and parameters (N = 40, sigma = 0.1), only the phph switch differs (N40_s0.1_on / N40_s0.1_off).
"""
import argparse, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--run_dir", default="Outputs/dynamics_1ns_rel"); ap.add_argument("--t_max", type=float, default=1000.0); ap.add_argument("--out_dir", default="Outputs/paper")
a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)

serif = [f for f in ("Times New Roman", "Nimbus Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif") if any(f == x.name for x in font_manager.fontManager.ttflist)]
plt.rcParams.update({
    "text.usetex": False, "font.family": "serif", "font.serif": serif or ["serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 8.0, "legend.fontsize": 6.5, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
    "axes.linewidth": 0.65, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True, "xtick.major.size": 3.2, "ytick.major.size": 3.2,
    "xtick.minor.size": 1.8, "ytick.minor.size": 1.8, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45, "ytick.minor.width": 0.45, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
MAG, PH = "#C85A32", "#1D4E89"; DASH = (0, (3.8, 1.8)); LW = 0.9
B = {v: pd.read_csv(os.path.join(a.run_dir, f"N40_s0.1_{v}", "observables_dynamics.txt"), sep="\t") for v in ("on", "off")}
fig, ax = plt.subplots(figsize=(8 / 2.54, 4.4 / 2.54))
for v, ls in (("on", "-"), ("off", DASH)):
    b = B[v]; b = b[b.Time_ps <= a.t_max]
    ax.plot(b.Time_ps, b.T_mag_fit_K, color=MAG, ls=ls, lw=LW); ax.plot(b.Time_ps, b.T_phon_fit_K, color=PH, ls=ls, lw=LW)
ax.plot([], [], color="k", lw=LW, label="phonon-phonon on"); ax.plot([], [], color="k", lw=LW, ls=DASH, label="phonon-phonon off")
ax.text(30, 530, "magnons", color=MAG, ha="left", va="center"); ax.text(500, 285, "phonons", color=PH, ha="center", va="center")
ax.set_xlim(-0.05 * a.t_max, 1.05 * a.t_max); ax.set_ylim(265, 630); ax.set_xlabel(r"$t$ (ps)"); ax.set_ylabel("Temperature (K)")
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.72), handlelength=2.0)
fig.subplots_adjust(left=0.15, right=0.97, top=0.97, bottom=0.2)
for ext in ("pdf", "png"): fig.savefig(os.path.join(a.out_dir, f"boltzmann_phph_on_off.{ext}"))
print("saved", os.path.join(a.out_dir, "boltzmann_phph_on_off.{pdf,png}"))
for v in ("on", "off"):
    r = B[v].iloc[-1]; print(f"phph {v}: t = {r.Time_ps:g} ps  T*_m = {r.T_mag_fit_K:.2f} K  T*_p = {r.T_phon_fit_K:.2f} K")
