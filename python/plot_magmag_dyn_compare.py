"""
Bare dynamics with and without four-magnon scattering (--magmag): effective magnon temperature T*(t) and chemical potential mu(t) of the
thermal fit n = n_BE(T*, mu), the phonon temperature, and the magnon energy, from observables_dynamics.txt of the two runs.

    python python/plot_magmag_dyn_compare.py --on RUN_MMON --off RUN_MMOFF [--label "12^3"] [--tmax 250] [--out DIR]

Figure magmag_dyn_compare (PRB column width, PDF + PNG, style of python/plot_Gmp_rel_paper.py):
  (a) T*_mag (fit with mu) and T_phon, magmag on (solid) / off (dashed); thin dotted: mu = 0 effective magnon temperature T_eff (energy match)
  (b) magnon chemical potential mu(t)
  (c) T*_on - T*_off and mu_on - mu_off
Figure magmag_modeT_compare (needs occupation_snapshots_bare.npz of both runs): mode temperature T = E/(k_B ln(1 + 1/n)) (mu = 0) vs energy,
  one stacked panel per --times, magnons (on: filled orange, off: open grey) and phonons (on: blue, off: open light blue); dotted lines: the
  thermal reference T* E/(E - mu*) of the global fit of each run at that time (orange on, grey off)
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

import modeT_lib as ml
from plot_Gmp_rel_paper import save, style

COL = 3.375


def load(run):
    d = np.genfromtxt(os.path.join(run, "observables_dynamics.txt"), names=True, delimiter="\t")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--on", required=True)
    ap.add_argument("--off", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--tmax", type=float, default=None)
    ap.add_argument("--logt", action="store_true", help="logarithmic time axis")
    ap.add_argument("--out", default=None)
    ap.add_argument("--times", type=float, nargs="+", default=[0, 5, 20, 50, 250], help="snapshot times (ps) of the mode-temperature figure")
    a = ap.parse_args()
    style()
    on, off = load(a.on), load(a.off)
    tmax = a.tmax or min(on["Time_ps"][-1], off["Time_ps"][-1])
    cm, cp = "#D55E00", "#0072B2"

    fig, axs = plt.subplots(3, 1, figsize=(COL, 5.4), sharex=True, gridspec_kw=dict(height_ratios=[1.4, 1, 0.9]))
    for d, ls, lab in ((on, "-", "magmag on"), (off, "--", "magmag off")):
        t = d["Time_ps"]
        axs[0].plot(t, d["T_mag_fit_K"], ls, color=cm, lw=1.0, label=rf"$T^*_{{\mathrm{{m}}}}$, {lab}")
        axs[0].plot(t, d["T_eff_mag_K"], ":", color=cm, lw=0.6, alpha=0.8 if ls == "-" else 0.45)
        axs[0].plot(t, d["T_phon_fit_K"], ls, color=cp, lw=1.0, label=rf"$T_{{\mathrm{{p}}}}$, {lab}")
        axs[1].plot(t, d["mu_mag_meV"], ls, color=cm, lw=1.0, label=lab)
    axs[0].plot([], [], ":", color=cm, lw=0.6, label=r"$T^{\mu=0}_{\mathrm{eff}}$ (energy)")
    axs[0].set_ylabel("temperature (K)")
    axs[0].legend(frameon=False, fontsize=6, ncol=1, loc="upper right")
    axs[1].set_ylabel(r"$\mu_{\mathrm{m}}$ (meV)")
    axs[1].axhline(0, color="0.75", lw=0.5, zorder=0)
    axs[1].legend(frameon=False, fontsize=6)

    # differences on the common time grid
    t = on["Time_ps"]
    n = min(len(t), len(off["Time_ps"]))
    t = t[:n]
    assert np.allclose(t, off["Time_ps"][:n]), "observable time grids differ"
    dT = on["T_mag_fit_K"][:n] - off["T_mag_fit_K"][:n]
    dmu = on["mu_mag_meV"][:n] - off["mu_mag_meV"][:n]
    axs[2].plot(t, dT, "-", color=cm, lw=1.0, label=r"$\Delta T^*_{\mathrm{m}}$ (K)")
    axs[2].plot(t, on["T_phon_fit_K"][:n] - off["T_phon_fit_K"][:n], "-", color=cp, lw=1.0, label=r"$\Delta T_{\mathrm{p}}$ (K)")
    axs[2].plot(t, dmu, "--", color="k", lw=0.8, label=r"$\Delta\mu_{\mathrm{m}}$ (meV)")
    axs[2].axhline(0, color="0.75", lw=0.5, zorder=0)
    axs[2].set_ylabel("on $-$ off")
    axs[2].legend(frameon=False, fontsize=6, ncol=3, loc="best")
    axs[2].set_xlabel("time (ps)")
    if a.logt:
        for ax in axs:
            ax.set_xscale("log")
        axs[2].set_xlim(max(t[1], 1e-2), tmax)
    else:
        axs[2].set_xlim(0, tmax)
    for ax, l in zip(axs, "abc"):
        ax.text(0.02, 0.86, f"({l})", transform=ax.transAxes, fontsize=8)
    if a.label:
        axs[0].set_title(a.label, fontsize=7)
    fig.tight_layout(h_pad=0.3)
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.on)), "figures")
    save(fig, out, "magmag_dyn_compare" + ("_logt" if a.logt else ""))

    mode_T_figure(a, on, off, out)

    for d, name in ((on, "on"), (off, "off")):
        for tt in (0, 1, 5, 20, 50, 100, tmax):
            i = int(np.argmin(np.abs(d["Time_ps"] - tt)))
            if abs(d["Time_ps"][i] - tt) < 1.0:
                print(f"{name:3s} t = {d['Time_ps'][i]:7.2f} ps: T*_m {d['T_mag_fit_K'][i]:7.2f} K  mu {d['mu_mag_meV'][i]:8.3f} meV  "
                      f"T_eff {d['T_eff_mag_K'][i]:7.2f} K  T_p {d['T_phon_fit_K'][i]:7.2f} K  E_tot {d['E_tot_meV'][i]:.6e}")


def mode_T_figure(a, on, off, out):
    npz = [os.path.join(r, "occupation_snapshots_bare.npz") for r in (a.on, a.off)]
    if not all(os.path.exists(f) for f in npz):
        print("mode-temperature figure skipped: occupation_snapshots_bare.npz missing in", [f for f in npz if not os.path.exists(f)])
        return
    raw = [ml.load(a.on), ml.load(a.off)]
    tend = min(float(r["time_ps"][-1]) for r in raw)
    times = [t for t in a.times if t <= tend + 1e-9]
    Z = [ml.resample(r, times) for r in raw]
    sel = ml.pick(Z[0], times)
    ns = len(sel)
    fig, axs = plt.subplots(ns, 1, figsize=(COL, 1.05 * ns + 0.5), sharex=True, sharey=True)
    axs = np.atleast_1d(axs)
    cm, cp = "#D55E00", "#0072B2"
    sty = [dict(mag=dict(color=cm, s=1.6, linewidths=0), ph=dict(color=cp, s=1.2, linewidths=0), ref=cm),
           dict(mag=dict(facecolors="none", edgecolors="0.45", s=3.0, linewidths=0.35), ph=dict(facecolors="none", edgecolors="#7fb8de", s=2.4, linewidths=0.3), ref="0.45")]
    allT = []
    for j, i in enumerate(sel):
        ax = axs[j]
        for k, (z, obs) in enumerate(zip(Z, (on, off))):
            ii = ml.pick(z, [z["time_ps"][i]])[0]
            Tm = ml.magnon_T(z, ii)[0]
            Em = z["w_mag"][:, 0]
            ok = np.isfinite(Tm)
            Ep, Tp = ml.phonon_T(z, ii)
            ax.scatter(Ep, Tp, rasterized=True, zorder=2 - k, **sty[k]["ph"])
            ax.scatter(Em[ok], Tm[ok], rasterized=True, zorder=4 - k, **sty[k]["mag"])
            allT += [Tm[ok], Tp]
            t = z["time_ps"][ii]
            Ts, mu = (float(np.interp(t, obs["Time_ps"], obs[c])) for c in ("T_mag_fit_K", "mu_mag_meV"))
            E = np.linspace(max(Em[ok].min(), mu + 1e-3), Em[ok].max(), 400)
            ax.plot(E, Ts * E / (E - mu), ":", color=sty[k]["ref"], lw=0.8, zorder=5)
        ax.text(0.98, 0.82, f"{Z[0]['time_ps'][i]:g} ps", transform=ax.transAxes, ha="right", fontsize=7)
    lo, hi = np.nanpercentile(np.concatenate(allT), [0.2, 99.5])
    axs[0].set_ylim(lo - 0.08 * (hi - lo), hi + 0.12 * (hi - lo))
    axs[-1].set_xlabel("energy (meV)")
    fig.supylabel(r"mode temperature $T_{\mathbf{k}}$ (K)", fontsize=8, x=0.02)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", ms=2.5, color=cm, label="magnons, magmag on"),
         Line2D([], [], ls="", marker="o", ms=2.5, mfc="none", mec="0.45", label="magnons, magmag off"),
         Line2D([], [], ls="", marker="o", ms=2.5, color=cp, label="phonons, on"),
         Line2D([], [], ls="", marker="o", ms=2.5, mfc="none", mec="#7fb8de", label="phonons, off"),
         Line2D([], [], ls=":", color="k", lw=0.8, label=r"$T^*E/(E-\mu^*)$")]
    H = fig.get_figheight()
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.42 / H, top=1.0 - 0.62 / H, hspace=0.06)
    if a.label:
        fig.suptitle(a.label, fontsize=7, y=1.0 - 0.04 / H, va="top")
    fig.legend(handles=h, frameon=False, fontsize=5.5, ncol=3, loc="upper center", bbox_to_anchor=(0.57, 1.0 - 0.18 / H),
               columnspacing=0.8, handletextpad=0.2)
    save(fig, out, "magmag_modeT_compare")


if __name__ == "__main__":
    main()
