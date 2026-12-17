"""
Raw mode occupations of the bare Boltzmann dynamics (bcc Fe) at selected times, and the energy-resolved energy transfer.

    python python/plot_occupation_spectra.py [--run Outputs/dynamics_1ns_rel/N40_s0.1_on] [--times 0 5 50 200 1000] [--nbins 60] [--out Outputs/dynamics_1ns_rel/figures_occupation]

Needs occupation_snapshots_bare.npz of the run (occupations interpolated to the requested times, python/modeT_lib.py).
occupation_change_vs_energy: dn = n(E,t) - n(E,0) of every mode (symmetric-log y axis: magnons lose, phonons gain).
occupation_vs_energy: n(E) of every magnon (left) and phonon (right) mode, one colour per time; dashed black = initial Bose-Einstein distribution (T_mag(0), T_phon(0)),
    dotted = thermal state at the last time, (T*, mu*) of the run (observables_dynamics.txt; phonons mu = 0), i.e. what the occupations tend to.
energy_transfer_vs_energy: dU/dE = (1/N_q) sum_{modes in bin} E [n(E,t) - n(E,0)] / dE (meV per cell per meV): where in energy the magnons lose and the phonons gain energy;
    lower panels: its running integral U(<E) (the cumulative energy change up to E); total of magnons + phonons = energy conservation check.
"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modeT_lib as ml
import plot_Gmp_rel_paper as P

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="Outputs/dynamics_1ns_rel/N40_s0.1_on"); ap.add_argument("--times", type=float, nargs="+", default=[0, 5, 50, 200, 1000])
ap.add_argument("--nbins", type=int, default=60); ap.add_argument("--ecut", type=float, default=0.2); ap.add_argument("--out", default="Outputs/dynamics_1ns_rel/figures_occupation")
a = ap.parse_args(); P.style(); os.makedirs(a.out, exist_ok=True)
raw = ml.load(a.run); Z = ml.resample(raw, a.times); ts = Z["time_ps"]; KB = P.KB
Em, Ep = Z["w_mag"][:, 0], Z["w_phon"].ravel(); nq = Em.size
km, kp = Em > a.ecut, Ep > a.ecut; Ep_ = Ep[kp]
nm = Z["n_mag"][:, :, 0].astype(float); npn = Z["n_phon"].reshape(len(ts), -1).astype(float)
obs = pd.read_csv(os.path.join(a.run, "observables_dynamics.txt"), sep="\t"); last = obs.iloc[-1]
Tm0, Tp0 = float(raw["T_mag_init"]), float(raw["T_phon_init"])
be = lambda E, T, mu=0.0: 1.0 / np.expm1((E - mu) / (KB * T))
cmap = plt.get_cmap("viridis"); col = [cmap(0.92 * i / max(1, len(ts) - 1)) for i in range(len(ts))]
lab = lambda t: f"{t:g} ps"

# ---- figure 1: raw occupations
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for i, t in enumerate(ts):
    ax[0].scatter(Em[km], nm[i][km], s=1.2, color=col[i], alpha=0.5, linewidths=0, rasterized=True, label=lab(t))
    ax[1].scatter(Ep_, npn[i][kp], s=0.8, color=col[i], alpha=0.35, linewidths=0, rasterized=True)
xm, xp = np.linspace(Em[km].min(), Em.max(), 400), np.linspace(Ep_.min(), Ep.max(), 400)
ax[0].plot(xm, be(xm, Tm0), "k--", lw=0.9, label=rf"BE, $T={Tm0:g}$ K (initial)"); ax[0].plot(xm, be(xm, last.T_mag_fit_K, last.mu_mag_meV), "k:", lw=1.0, label=rf"BE, $T^*={last.T_mag_fit_K:.0f}$ K, $\mu^*={last.mu_mag_meV:.2f}$ meV ({lab(last.Time_ps)})")
ax[1].plot(xp, be(xp, Tp0), "k--", lw=0.9, label=rf"BE, $T={Tp0:g}$ K (initial)"); ax[1].plot(xp, be(xp, last.T_phon_fit_K), "k:", lw=1.0, label=rf"BE, $T^*={last.T_phon_fit_K:.0f}$ K ({lab(last.Time_ps)})")
for x, tt, xl in zip(ax, ("magnons", "phonons"), (r"$E_\mathrm{m}$ (meV)", r"$E_\mathrm{p}$ (meV)")):
    x.set_yscale("log"); x.set_xlabel(xl); x.set_title(tt, fontsize=8); x.legend(frameon=False, fontsize=5.5, loc="upper right", markerscale=4)
ax[0].set_ylabel(r"occupation $n$"); ax[0].set_ylim(1e-3, None)
fig.tight_layout(); P.save(fig, a.out, "occupation_vs_energy")

# ---- figure 1b: change of the occupations  dn = n(E,t) - n(E,0)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
for i, t in enumerate(ts[1:], 1):
    ax[0].scatter(Em[km], (nm[i] - nm[0])[km], s=1.2, color=col[i], alpha=0.5, linewidths=0, rasterized=True, label=lab(t))
    ax[1].scatter(Ep_, (npn[i] - npn[0])[kp], s=0.8, color=col[i], alpha=0.35, linewidths=0, rasterized=True)
for x, tt, xl in zip(ax, ("magnons", "phonons"), (r"$E_\mathrm{m}$ (meV)", r"$E_\mathrm{p}$ (meV)")):
    x.set_yscale("symlog", linthresh=1e-2); x.axhline(0, color="0.5", lw=0.5); x.set_xlabel(xl); x.set_title(tt, fontsize=8)
ax[0].set_ylabel(r"$\Delta n = n(E,t)-n(E,0)$"); ax[0].legend(frameon=False, fontsize=6, loc="lower right", markerscale=4)
fig.tight_layout(); P.save(fig, a.out, "occupation_change_vs_energy")

# ---- figure 1c: same on a linear axis (the few lowest-energy magnons, |dn| up to ~10^3, are cut off by the y range)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
for i, t in enumerate(ts[1:], 1):
    ax[0].scatter(Em[km], (nm[i] - nm[0])[km], s=1.2, color=col[i], alpha=0.5, linewidths=0, rasterized=True, label=lab(t))
    ax[1].scatter(Ep_, (npn[i] - npn[0])[kp], s=0.8, color=col[i], alpha=0.35, linewidths=0, rasterized=True)
dm_all = np.concatenate([(nm[i] - nm[0])[km] for i in range(1, len(ts))]); dp_all = np.concatenate([(npn[i] - npn[0])[kp] for i in range(1, len(ts))])
for x, d, tt, xl in zip(ax, (dm_all, dp_all), ("magnons", "phonons"), (r"$E_\mathrm{m}$ (meV)", r"$E_\mathrm{p}$ (meV)")):
    lo, hi = np.percentile(d, [0.3, 99.7]); pad = 0.08 * (hi - lo); x.set_ylim(min(lo, 0) - pad, max(hi, 0) + pad)
    x.axhline(0, color="0.5", lw=0.5); x.set_xlabel(xl); x.set_title(tt, fontsize=8)
ax[0].set_ylabel(r"$\Delta n = n(E,t)-n(E,0)$"); ax[0].legend(frameon=False, fontsize=6, loc="lower right", markerscale=4)
fig.tight_layout(); P.save(fig, a.out, "occupation_change_vs_energy_linear")

# ---- figure 2: energy transfer resolved in energy
def binned(E, n, edges, dn):
    w = E * (n - dn)                                                  # E [n(t) - n(0)] per mode
    h, _ = np.histogram(E, bins=edges, weights=w); return h / nq / np.diff(edges)
em_edges, ep_edges = np.linspace(a.ecut, Em.max(), a.nbins + 1), np.linspace(a.ecut, Ep.max(), a.nbins + 1)
fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex="col", gridspec_kw=dict(hspace=0.08, height_ratios=[1.2, 1]))
cm_, cp_ = "#c0392b", "#2E4A7D"; tot = 0
for i, t in enumerate(ts[1:], 1):
    dm, dp = binned(Em[km], nm[i][km], em_edges, nm[0][km]), binned(Ep_, npn[i][kp], ep_edges, npn[0][kp])
    xm_, xp_ = 0.5 * (em_edges[1:] + em_edges[:-1]), 0.5 * (ep_edges[1:] + ep_edges[:-1])
    ax[0, 0].plot(xm_, dm, color=col[i], label=lab(t)); ax[0, 1].plot(xp_, dp, color=col[i])
    ax[1, 0].plot(xm_, np.cumsum(dm * np.diff(em_edges)), color=col[i]); ax[1, 1].plot(xp_, np.cumsum(dp * np.diff(ep_edges)), color=col[i])
    tot = (dm * np.diff(em_edges)).sum() + (dp * np.diff(ep_edges)).sum()
for x in ax.ravel(): x.axhline(0, color="0.7", lw=0.5)
ax[0, 0].set_ylabel(r"$\mathrm{d}\Delta U/\mathrm{d}E$ (meV/cell/meV)"); ax[1, 0].set_ylabel(r"$\Delta U(<E)$ (meV/cell)")
ax[1, 0].set_xlabel(r"$E_\mathrm{m}$ (meV)"); ax[1, 1].set_xlabel(r"$E_\mathrm{p}$ (meV)")
ax[0, 0].set_title("magnons", fontsize=8); ax[0, 1].set_title("phonons", fontsize=8); ax[0, 0].legend(frameon=False, fontsize=6, loc="lower right")
fig.subplots_adjust(left=0.11, right=0.98, top=0.95, bottom=0.09); P.save(fig, a.out, "energy_transfer_vs_energy")
print(f"energy conservation check at {ts[-1]:g} ps: magnons + phonons = {tot:+.4f} meV/cell (magnon change {(binned(Em[km], nm[-1][km], em_edges, nm[0][km]) * np.diff(em_edges)).sum():+.3f}); times {ts}")
