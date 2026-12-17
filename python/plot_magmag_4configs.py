"""
bcc Fe 600 K -> 300 K bare dynamics: all four configurations four-magnon (mm) on/off x three-phonon (ph) on/off of ONE run set, side by side.

    python3 python/plot_magmag_4configs.py --set Outputs/magmag_dev/dyn600_cons [--prefix N20_2ns] [--times 0 1 10 100 500 2000]

Each configuration is one run folder <set>/<prefix>_mm{on,off}_ph{on,off}/ (observables_dynamics.txt, occupation_snapshots_bare.npz).
Figure 4cfg_Teff  : (a) effective temperatures vs time (log t): magnon T*_m of the thermal fit n_BE(T*, mu) (thick) and the mu = 0
                    energy-matched T_eff,m (thin), phonon T_p; (b) magnon chemical potential mu_m; (c) relative energy drift E_tot(t)/E_tot(0) - 1.
Figure 4cfg_modeT : mode temperatures T_k = E/(k_B ln(1 + 1/n)) vs energy, rows = --times, columns = the four configurations;
                    magnons orange, phonons blue, dotted: T* E/(E - mu*) of the global fit.
Writes <set>/figures/4cfg_{Teff,modeT}_<prefix>.{pdf,png}.
"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modeT_lib as ml
from plot_Gmp_rel_paper import save, style

CFG = [("mmon_phon", "mm on, ph on", "k", "-"), ("mmon_phoff", "mm on, ph off", "#C85A32", "-"),
       ("mmoff_phon", "mm off, ph on", "0.45", "--"), ("mmoff_phoff", "mm off, ph off", "#E8A47F", "--")]
CM, CP = "#C85A32", "#1D4E89"

ap = argparse.ArgumentParser()
ap.add_argument("--set", default="Outputs/magmag_dev/dyn600_cons"); ap.add_argument("--prefix", default="N20_2ns")
ap.add_argument("--times", type=float, nargs="+", default=[1, 10, 100, 500, 2000])
a = ap.parse_args(); style()
runs = {k: os.path.join(a.set, f"{a.prefix}_{k}") for k, *_ in CFG}
miss = [r for r in runs.values() if not os.path.isdir(r)]
if miss:
    sys.exit(f"missing runs: {miss}")
obs = {k: np.genfromtxt(os.path.join(r, "observables_dynamics.txt"), names=True, delimiter="\t") for k, r in runs.items()}
par = {k: open(os.path.join(r, "params.txt")).read().split()[:6] for k, r in runs.items()}
for k in runs:
    print(k, " ".join(par[k]))
out = os.path.join(a.set, "figures")

# ---- effective temperatures
fig, axs = plt.subplots(3, 1, figsize=(3.375, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 0.9, 0.7]), layout="constrained")
for k, lab, c, ls in CFG:
    d = obs[k]; t = d["Time_ps"]; m = t > 0
    axs[0].plot(t[m], d["T_mag_fit_K"][m], ls, color=c, lw=1.2, label=lab)
    axs[0].plot(t[m], d["T_eff_mag_K"][m], ls, color=c, lw=0.5, alpha=0.7)
    axs[0].plot(t[m], d["T_phon_fit_K"][m], ls, color=c, lw=0.8)
    axs[1].plot(t[m], d["mu_mag_meV"][m], ls, color=c, lw=1.0)
    axs[2].plot(t[m], d["E_tot_meV"][m] / d["E_tot_meV"][0] - 1, ls, color=c, lw=1.0)
axs[0].text(0.35, 0.80, r"$T^*_\mathrm{m}$ (thick), $T^{\mu=0}_\mathrm{eff,m}$ (thin)", transform=axs[0].transAxes, fontsize=6.5)
axs[0].text(0.03, 0.06, r"$T_\mathrm{p}$", transform=axs[0].transAxes, fontsize=7)
axs[0].set_ylabel("Temperature (K)"); axs[0].legend(frameon=False, fontsize=6.5, loc="lower left", bbox_to_anchor=(0.0, 0.14))
axs[1].set_ylabel(r"$\mu_\mathrm{m}$ (meV)"); axs[1].axhline(0, color="0.8", lw=0.5, zorder=0)
axs[2].set_ylabel(r"$\Delta E_\mathrm{tot}/E_\mathrm{tot}$"); axs[2].axhline(0, color="0.8", lw=0.5, zorder=0)
axs[2].set_xscale("log"); axs[2].set_xlabel("Time (ps)"); axs[2].set_xlim(0.4, max(obs[k]["Time_ps"][-1] for k in obs) * 1.1)
for ax, l in zip(axs, "abc"):
    ax.text(0.97, 0.92, f"({l})", transform=ax.transAxes, ha="right", va="top", fontweight="bold")
save(fig, out, f"4cfg_Teff_{a.prefix}")

# ---- mode temperatures
Z = {k: ml.resample(ml.load(r), a.times) for k, r in runs.items()}
times = list(Z[CFG[0][0]]["time_ps"])
fig, axs = plt.subplots(len(times), 4, figsize=(7.0, 1.05 * len(times) + 0.6), sharex=True, sharey=True, layout="constrained")
allT = []
for c, (k, lab, *_) in enumerate(CFG):
    z = Z[k]; d = obs[k]
    for r, t in enumerate(times):
        ax = axs[r, c]; i = ml.pick(z, [t])[0]
        Tm = ml.magnon_T(z, i)[0]; Em = z["w_mag"][:, 0]; ok = np.isfinite(Tm); Ep, Tp = ml.phonon_T(z, i)
        ax.scatter(Ep, Tp, s=0.8, lw=0, color=CP, rasterized=True, zorder=2)
        ax.scatter(Em[ok], Tm[ok], s=0.8, lw=0, color=CM, rasterized=True, zorder=3)
        Ts, mu = (float(np.interp(t, d["Time_ps"], d[q])) for q in ("T_mag_fit_K", "mu_mag_meV"))
        E = np.linspace(max(Em[ok].min(), mu + 1e-3), Em[ok].max(), 300); ax.plot(E, Ts * E / (E - mu), ":", color="k", lw=0.7, zorder=4)
        allT += [Tm[ok], Tp]
        if r == 0:
            ax.set_title(lab, fontsize=7.5)
        if c == 3:
            ax.text(0.97, 0.55, f"{t:g} ps", transform=ax.transAxes, ha="right", va="top", fontsize=7)
lo, hi = np.nanpercentile(np.concatenate(allT), [0.2, 99.7])
axs[0, 0].set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo)); axs[0, 0].set_xscale("log"); axs[0, 0].set_xlim(2, 600)
for ax in axs[-1]:
    ax.set_xlabel("Energy (meV)")
fig.supylabel(r"Mode temperature $T_\mathbf{k}$ (K)", fontsize=8)
save(fig, out, f"4cfg_modeT_{a.prefix}")

print("\nT*_m / mu_m / T_p at selected times")
for k, lab, *_ in CFG:
    d = obs[k]
    print(f"{lab:16s} " + "  ".join(f"{d['Time_ps'][j]:6.0f} ps: {d['T_mag_fit_K'][j]:6.1f} K {d['mu_mag_meV'][j]:6.2f} meV {d['T_phon_fit_K'][j]:6.1f} K"
                                     for j in [int(np.argmin(abs(d['Time_ps'] - x))) for x in (10, 100, d['Time_ps'][-1])]) +
          f"  | dE/E end {d['E_tot_meV'][-1] / d['E_tot_meV'][0] - 1:+.2e}")
