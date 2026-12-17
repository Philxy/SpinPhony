"""Single-column PRB figure (2 x 2): magnon mode temperatures (top) and occupations (bottom) vs energy at several times,
four-magnon scattering off (left) and on (right), both with three-phonon scattering; bcc Fe 600 K -> 300 K, 20^3 mesh,
energy-conserving set Outputs/magmag_dev/dyn600_cons (one run per column, same set).
    python3 python/plot_magmag_modes_times.py [--times 0 3 10 30 100 300 2000]
"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modeT_lib as ml
from plot_Gmp_rel_paper import save, style

KB = 0.08617333262
ap = argparse.ArgumentParser()
ap.add_argument("--set", default="Outputs/magmag_dev/dyn600_cons"); ap.add_argument("--prefix", default="N20_2ns")
ap.add_argument("--combined", action="store_true", help="add T*_m/T_p and mu_m vs time on top (4 configs); file magmag_combined")
ap.add_argument("--times", type=float, nargs="+", default=[0, 3, 10, 30, 100, 300, 2000])
a = ap.parse_args(); style()
cmap = plt.get_cmap("plasma")      # perceptually uniform, CVD-safe; truncated so no step is near the black reference lines
cols = [cmap(x) for x in np.linspace(0.0, 0.78, len(a.times))]

if a.combined:
    fig = plt.figure(figsize=(3.375, 6.9), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[2.9, 3.9], hspace=0.0)
    axT, axM = top.subplots(2, 1, sharex=True, height_ratios=[1.3, 1])
    CFG = [("mmon_phon", "mm on, ph on", "k", "-"), ("mmon_phoff", "mm on, ph off", "#C85A32", "-"),
           ("mmoff_phon", "mm off, ph on", "k", "--"), ("mmoff_phoff", "mm off, ph off", "#C85A32", "--")]
    for k, lab, c, ls in CFG:
        d = np.genfromtxt(os.path.join(a.set, f"{a.prefix}_{k}", "observables_dynamics.txt"), names=True, delimiter="\t")
        t = d["Time_ps"]; m = t >= 1.0
        axT.plot(t[m], d["T_mag_fit_K"][m], ls, color=c, lw=1.2, label=lab); axT.plot(t[m], d["T_phon_fit_K"][m], ls, color=c, lw=0.8)
        axM.plot(t[m], d["mu_mag_meV"][m], ls, color=c, lw=1.2)
    axM.set_xscale("log"); axM.set_xlim(1, 2000); axM.set_xlabel("Time (ps)")
    axT.set_ylabel("Temperature (K)"); axT.set_ylim(290, 610); axM.set_ylabel(r"$\mu_\mathrm{m}$ (meV)"); axM.set_ylim(0, 4.2)
    axT.text(1.3, 470, r"$T^*_\mathrm{m}$", fontsize=8); axT.text(1.3, 312, r"$T_\mathrm{p}$", fontsize=8)
    axT.legend(frameon=False, fontsize=6.5, loc="upper right", handlelength=2.2)
    for ax_, l in zip((axT, axM), "ab"):
        ax_.text(0.40 if l == "a" else 0.03, 0.95, f"({l})", transform=ax_.transAxes, ha="left", va="top", fontweight="bold")
    ax = bot.subplots(2, 2, sharex=True, sharey="row"); FIG = bot; LET = "cdef"
else:
    fig, ax = plt.subplots(2, 2, figsize=(3.375, 3.9), sharex=True, sharey="row", layout="constrained"); FIG = fig; LET = "abcd"
for j, (k, title) in enumerate((("mmoff_phon", "mm off"), ("mmon_phon", "mm on"))):
    run = os.path.join(a.set, f"{a.prefix}_{k}")
    z = ml.load(run); idx = ml.pick(z, a.times); E = z["w_mag"][:, 0]
    o = np.argsort(E)
    for i, t, c in zip(idx, a.times, cols):
        T, keep = ml.magnon_T(z, i); n = z["n_mag"][i][:, 0].astype(float)
        m = keep[o]
        ax[0, j].scatter(E[o][m], T[o][m], s=1.2, lw=0, color=c, rasterized=True, zorder=3)
        ax[1, j].scatter(E[o][m], n[o][m], s=1.2, lw=0, color=c, rasterized=True, zorder=3)
    Tp = float(np.genfromtxt(os.path.join(run, "observables_dynamics.txt"), names=True, delimiter="\t")["T_phon_fit_K"][-1])
    Eg = np.logspace(np.log10(3), np.log10(600), 300)
    ax[1, j].plot(Eg, 1 / np.expm1(Eg / (KB * Tp)), ":", color="0.25", lw=0.8)
    ax[0, j].axhline(Tp, ls=":", color="0.25", lw=0.8, zorder=0)
    d = np.genfromtxt(os.path.join(run, "observables_dynamics.txt"), names=True, delimiter="\t")
    Ts, mu = float(d["T_mag_fit_K"][-1]), float(d["mu_mag_meV"][-1]); Eq = Eg[Eg > mu + 0.2]
    ax[0, j].plot(Eq, Ts * Eq / (Eq - mu), "--", color="0.25", lw=0.8, zorder=0)
    ax[1, j].plot(Eq, 1 / np.expm1((Eq - mu) / (KB * Ts)), "--", color="0.25", lw=0.8)
    print(k, "T*", Ts, "mu", mu, "Tp", Tp)
    ax[0, j].set_title(title, fontsize=8, pad=3)
for a_ in ax.flat:
    a_.set_xscale("log"); a_.set_xlim(3, 600)
ax[0, 0].set_ylim(300, 700); ax[1, 0].set_yscale("log"); ax[1, 0].set_ylim(1e-6, 50)
ax[0, 0].set_ylabel(r"$T_{\mathrm{m},\mathbf{k}}$ (K)"); ax[1, 0].set_ylabel(r"$n_{\mathbf{k}}$")
FIG.supxlabel("Magnon energy (meV)", fontsize=plt.rcParams["axes.labelsize"])
for a_, l, r in zip(ax.flat, LET, (1, 1, 1, 1)):
    a_.text(0.95 if r else 0.05, 0.95, f"({l})", transform=a_.transAxes, ha="right" if r else "left", va="top", fontweight="bold")
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
ax[1, 0].legend(handles=[Line2D([], [], ls="--", color="0.25", lw=0.8, label=r"$T^*_\mathrm{m}, \mu_\mathrm{m}$ (2 ns)"),
                         Line2D([], [], ls=":", color="0.25", lw=0.8, label=r"$T_\mathrm{p}, \mu = 0$")],
                loc="lower left", frameon=False, fontsize=6.5, handlelength=1.8, handletextpad=0.4, borderaxespad=0.3)
sm = plt.cm.ScalarMappable(cmap=ListedColormap(cols), norm=BoundaryNorm(np.arange(len(a.times) + 1) - 0.5, len(a.times)))
cb = FIG.colorbar(sm, ax=ax, location="top", shrink=0.9, aspect=35, pad=0.01, ticks=range(len(a.times)))
cb.ax.set_xticklabels([f"{t:g}" for t in a.times], fontsize=7); cb.set_label("Time (ps)", fontsize=8); cb.ax.tick_params(length=0)
save(fig, os.path.join(a.set, "figures"), "magmag_combined" if a.combined else "magmag_modes_times")
