"""
Compact summary: mode-resolved effective temperatures (magnons and phonons, all modes of the BZ) of the 1 ns Boltzmann dynamics with (left) and without (right) phonon-phonon coupling,
same snapshots, same styling as panel (d) of python/plot_dynamics_triple.py (magnons | phonons, phonon-phonon coupling on vs off overlaid, few times).

    python python/plot_phph_on_off_combined.py [--run_dir Outputs/dynamics_1ns_rel] [--times 0 5 50 200 1000] [--out_dir Outputs/paper]
"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modeT_lib as ml

ap = argparse.ArgumentParser()
ap.add_argument("--run_dir", default="Outputs/dynamics_1ns_rel"); ap.add_argument("--times", type=float, nargs="+", default=[50, 1000])
ap.add_argument("--ecut", type=float, default=0.2); ap.add_argument("--out_dir", default="Outputs/paper"); ap.add_argument("--size", type=float, nargs=2, default=[8 / 2.54, 8.6 / 2.54])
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
MAG, PH, NEUT = "#C85A32", "#1D4E89", "#2D3748"

D = {}
for v in ("on", "off"):
    run = os.path.join(a.run_dir, f"N40_s0.1_{v}"); raw = ml.load(run); Z = ml.resample(raw, a.times); sel = ml.pick(Z, a.times)
    obs = pd.read_csv(os.path.join(run, "observables_dynamics.txt"), sep=r"\s+")
    D[v] = dict(Z=Z, sel=sel, obs=obs, Em=raw["w_mag"][:, 0], Tm={i: ml.magnon_T(Z, i, a.ecut) for i in sel}, Tp={i: ml.phonon_T(Z, i, a.ecut) for i in sel})
ns = len(a.times)
for v in D: print(v, "snapshot times used (ps):", [float(D[v]["Z"]["time_ps"][i]) for i in D[v]["sel"]])
TINT = {"magnons": "#E9B9A4", "phonons": "#A9BEDB"}; COL = {"magnons": MAG, "phonons": PH}
fig = plt.figure(figsize=a.size)
gt = fig.add_gridspec(1, 1, left=0.115, right=0.99, top=0.985, bottom=0.765); gs = fig.add_gridspec(2, 2, hspace=0.0, wspace=0.0, left=0.115, right=0.99, top=0.66, bottom=0.095)
axT = fig.add_subplot(gt[0, 0]); axs = np.empty((ns, 2), dtype=object)
for r in range(ns):
    for c in range(2): axs[r, c] = fig.add_subplot(gs[r, c], sharey=axs[0, 0] if (r or c) else None)
B = {v: pd.read_csv(os.path.join(a.run_dir, f"N40_s0.1_{v}", "observables_dynamics.txt"), sep="\t") for v in ("on", "off")}
for v in ("off", "on"):
    axT.plot(B[v].Time_ps, B[v].T_mag_fit_K, color=TINT["magnons"] if v == "off" else MAG, lw=0.9, zorder=2 if v == "off" else 3); axT.plot(B[v].Time_ps, B[v].T_phon_fit_K, color=TINT["phonons"] if v == "off" else PH, lw=0.9, zorder=2 if v == "off" else 3)
for t_ in a.times: axT.axvline(t_, color="0.6", lw=0.5, ls=(0, (1, 1.6)), zorder=1)
axT.set_xlim(-0.05 * 1000, 1.05 * 1000); axT.set_ylim(250, 630); axT.set_yticks([300, 400, 500, 600]); axT.set_xlabel(r"$t$ (ps)", labelpad=0); axT.set_ylabel("Temperature (K)")
axT.legend(handles=[Line2D([0], [0], color="0.25", lw=0.9, label="phph on"), Line2D([0], [0], color="0.75", lw=0.9, label="phph off")], frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.8), handlelength=1.6, labelspacing=0.2, fontsize=6.3)
axT.text(0.12, 0.8, "magnons", color=MAG, transform=axT.transAxes, ha="left", va="center", fontsize=7); axT.text(0.5, 0.075, "phonons", color=PH, transform=axT.transAxes, ha="left", va="center", fontsize=7)
xm = {}
for c, sp in enumerate(("magnons", "phonons")):
    for j in range(ns):
        ax = axs[j, c]
        for v in ("off", "on"):                                       # off underneath, on on top
            d = D[v]; i = d["sel"][j]; keep = d["Tm"][d["sel"][0]][1]
            x, y = (d["Em"][keep], d["Tm"][i][0][keep]) if sp == "magnons" else d["Tp"][i]
            xm[sp] = max(xm.get(sp, 0), float(np.nanmax(x)))
            ax.scatter(x, y, s=0.9, alpha=0.5 if v == "off" else 0.35, color=TINT[sp] if v == "off" else COL[sp], linewidths=0, rasterized=True, zorder=2 if v == "off" else 3)
        t = float(D["on"]["Z"]["time_ps"][D["on"]["sel"][j]]); ax.text(0.96, 0.92, f"{t:g} ps", transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
        ax.set_xlim(-0.04 * xm[sp], 1.04 * xm[sp])
        if j < ns - 1: ax.tick_params(axis="x", which="both", labelbottom=False)
        if c == 1: ax.tick_params(axis="y", labelleft=False)
    axs[-1, c].set_xlabel(r"$E_{\mathrm{m}}$ (meV)" if sp == "magnons" else r"$E_{\mathrm{p}}$ (meV)")
for r in range(ns):
    axs[r, 0].set_ylim(290, 640)
axs[0, 0].set_ylim(290, 640); axs[0, 0].set_ylabel("Temperature (K)", y=0.0)
for c, (sp, lab) in enumerate((("magnons", "magnons"), ("phonons", "phonons"))): None
for ext in ("pdf", "png"): fig.savefig(os.path.join(a.out_dir, f"boltzmann_phph_on_off_combined.{ext}"))
print("saved", os.path.join(a.out_dir, "boltzmann_phph_on_off_combined.{pdf,png}"))
