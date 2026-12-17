"""
Mode-resolved effective temperatures (magnons and phonons, all modes of the BZ) of the 1 ns Boltzmann dynamics with (left) and without (right) phonon-phonon coupling,
same snapshots, same styling as panel (d) of python/plot_dynamics_triple.py (one row per time; magnons and phonons in separate figures).

    python python/plot_phph_on_off_modes.py [--run_dir Outputs/dynamics_1ns_rel] [--times 0 5 50 200 1000] [--out_dir Outputs/paper]
"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modeT_lib as ml

ap = argparse.ArgumentParser()
ap.add_argument("--run_dir", default="Outputs/dynamics_1ns_rel"); ap.add_argument("--times", type=float, nargs="+", default=[0, 5, 50, 200, 1000])
ap.add_argument("--ecut", type=float, default=0.2); ap.add_argument("--out_dir", default="Outputs/paper"); ap.add_argument("--size", type=float, nargs=2, default=[8 / 2.54, 7.0 / 2.54])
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
for v in D:
    print(v, "snapshot times used (ps):", [float(D[v]["Z"]["time_ps"][i]) for i in D[v]["sel"]])
ns = len(a.times)
for v in D:
    print(v, "snapshot times used (ps):", [float(D[v]["Z"]["time_ps"][i]) for i in D[v]["sel"]])
allT = np.concatenate([np.concatenate([d["Tm"][i][0][d["Tm"][i][1]], d["Tp"][i][1]]) for d in D.values() for i in d["sel"]])
lo, hi = np.nanpercentile(allT, [0.05, 99.95]); pad = 0.06 * (hi - lo)       # one temperature range for both species and both runs
xm = {"magnons": max(float(d["Em"][d["Tm"][d["sel"][0]][1]].max()) for d in D.values()), "phonons": max(float(d["Tp"][i][0].max()) for d in D.values() for i in d["sel"])}

for sp, colr in (("magnons", MAG), ("phonons", PH)):
    fig, axs = plt.subplots(ns, 2, figsize=a.size, sharex=True, sharey=True, gridspec_kw=dict(hspace=0.0, wspace=0.0, left=0.13, right=0.99, top=0.95, bottom=0.12))
    for c, v in enumerate(("on", "off")):
        d = D[v]; keep = d["Tm"][d["sel"][0]][1]
        for j, i in enumerate(d["sel"]):
            ax = axs[j, c]; t = float(d["Z"]["time_ps"][i])
            x, y = (d["Em"][keep], d["Tm"][i][0][keep]) if sp == "magnons" else d["Tp"][i]
            ax.scatter(x, y, s=0.6, alpha=(1.0 if j == ns - 1 else 0.16), color=colr, linewidths=0, rasterized=True)
            if sp == "magnons":
                Ts, mu = (float(np.interp(t, d["obs"].Time_ps, d["obs"][k])) for k in ("T_mag_fit_K", "mu_mag_meV"))
                E = np.linspace(max(np.nanmin(x), mu * 1.002 + 1e-6), np.nanmax(x), 500); ax.plot(E, Ts * E / (E - mu), color=NEUT, lw=0.7, ls=(0, (1, 1.6)), alpha=0.8, zorder=6)
            ax.set_ylim(lo - pad, hi + pad); ax.text(0.97, 0.80, f"{t:g} ps", transform=ax.transAxes, ha="right", va="center", fontsize=6.5)
            if j < ns - 1: ax.tick_params(axis="x", which="both", bottom=False, top=False)
            if c == 1: ax.tick_params(axis="y", labelleft=False)
        axs[0, c].set_title("phonon-phonon " + v, fontsize=7.5, pad=3)
        axs[-1, c].tick_params(axis="x", which="both", direction="out", top=False); axs[-1, c].set_xlabel(r"$E_{\mathrm{m}}$ (meV)" if sp == "magnons" else r"$E_{\mathrm{p}}$ (meV)")
    axs[0, 0].set_xlim(-0.05 * xm[sp], 1.05 * xm[sp]); axs[ns // 2, 0].set_ylabel("Temperature (K)")
    for ext in ("pdf", "png"): fig.savefig(os.path.join(a.out_dir, f"boltzmann_phph_on_off_modes_{sp}.{ext}"))
    print("saved", os.path.join(a.out_dir, f"boltzmann_phph_on_off_modes_{sp}.{{pdf,png}}"))
