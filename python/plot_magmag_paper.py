"""
Paper figure (PRB figure*, 1 x 3): bcc Fe 600 K -> 300 K bare dynamics on the 20^3 mesh with exact energy conservation, from ONE run set
(default Outputs/magmag_dev/dyn600_cons, runs <prefix>_mm{on,off}_ph{on,off}).
  (a) T*_m(t) (magnon thermal fit n_BE(T*, mu)) and T_p(t) vs log t for mm on/off x ph on/off
  (b) magnon chemical potential mu_m(t)
  (c) magnon mode temperatures T_mk = E/(k_B ln(1 + 1/n)) at --t_modes, mm off (open) vs mm on (filled), both with ph on;
      dotted: quasi-equilibrium T*_m E/(E - mu_m) of each run at that time
    python3 python/plot_magmag_paper.py [--set Outputs/magmag_dev/dyn600_cons] [--prefix N20_2ns] [--t_modes 30] [--wide 7.0]
Writes <set>/figures/magmag_dyn_paper.{pdf,png} (and --single: 2 x 1 single-column version of (a),(b) + (c) below).
"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modeT_lib as ml
from plot_Gmp_rel_paper import save, style

CM, CP = "#C85A32", "#1D4E89"
CFG = [("mmon_phon", "mm on, ph on", "k", "-"), ("mmon_phoff", "mm on, ph off", CM, "-"),
       ("mmoff_phon", "mm off, ph on", "k", "--"), ("mmoff_phoff", "mm off, ph off", CM, "--")]

ap = argparse.ArgumentParser()
ap.add_argument("--set", default="Outputs/magmag_dev/dyn600_cons"); ap.add_argument("--prefix", default="N20_2ns")
ap.add_argument("--t_modes", type=float, default=30.0); ap.add_argument("--wide", type=float, default=7.0)
ap.add_argument("--single", action="store_true", help="single-column 3 x 1 version of (a)-(c); file magmag_dyn_paper_single")
ap.add_argument("--two_panel", action="store_true", help="single-column 2 x 1 version: (a) T*_m, T_p and (b) mu_m with the lowest magnon energy of the mesh; file magmag_dyn_paper_2panel")
a = ap.parse_args(); style()
runs = {k: os.path.join(a.set, f"{a.prefix}_{k}") for k, *_ in CFG}
obs = {k: np.genfromtxt(os.path.join(r, "observables_dynamics.txt"), names=True, delimiter="\t") for k, r in runs.items()}
for k, r in runs.items():      # all four runs must come from the same set: same mesh, dt, steps, energy conservation
    p = dict(x.split("=", 1) for x in open(os.path.join(r, "params.txt")).read().replace("extra=[", "extra=").split() if "=" in x)
    print(k, p.get("N"), p.get("dt"), p.get("steps"), p.get("job")); assert "--conserve_energy" in open(os.path.join(r, "params.txt")).read()

if a.two_panel:      # appendix version: (a) temperatures, (b) mu_m with its ceiling eps_min (lowest non-Gamma magnon energy of the mesh)
    Em = np.loadtxt(os.path.join(runs["mmon_phon"], "w_mag_grid.csv"), ndmin=1); emin = float(np.min(Em[Em > 0.2]))
    fig, (axT, axM) = plt.subplots(2, 1, figsize=(3.375, 3.6), sharex=True, layout="constrained")
    for k, lab, c, ls in CFG:
        d = obs[k]; t = d["Time_ps"]; m = t >= 1.0
        axT.plot(t[m], d["T_mag_fit_K"][m], ls, color=c, lw=1.2, label=lab); axT.plot(t[m], d["T_phon_fit_K"][m], ls, color=c, lw=0.8)
        axM.plot(t[m], d["mu_mag_meV"][m], ls, color=c, lw=1.2)
    axT.set_ylabel("Temperature (K)"); axT.set_ylim(290, 610)
    axT.text(1.3, 470, r"$T^*_\mathrm{m}$", fontsize=8); axT.text(1.3, 312, r"$T_\mathrm{p}$", fontsize=8)
    axT.legend(frameon=False, fontsize=6.5, loc="upper right", handlelength=2.2)
    axM.axhline(emin, color="0.5", lw=0.8, ls=(0, (4, 2)), zorder=1)
    axM.text(1.3, emin + 0.1, rf"$\varepsilon_\mathrm{{min}}$ ({int(round(len(Em) ** (1 / 3)))}$^3$ mesh)", fontsize=7, color="0.35", va="bottom")
    axM.set_ylabel(r"$\mu_\mathrm{m}$ (meV)"); axM.set_ylim(0, 5.5)
    axM.set_xscale("log"); axM.set_xlim(1, 2000); axM.set_xlabel("Time (ps)")
    for ax, l in zip((axT, axM), "ab"):
        ax.text(0.97, 0.30 if l == "a" else 0.06, f"({l})", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")
    save(fig, os.path.join(a.set, "figures"), "magmag_dyn_paper_2panel"); sys.exit()

if a.single:
    fig, (axT, axM) = plt.subplots(2, 1, figsize=(3.375, 3.3), sharex=True, height_ratios=[1.3, 1], layout="constrained")
    fig.get_layout_engine().set(h_pad=0.02, hspace=0.02)
    axT.set_xlim(1, 2000); axK = None
else:
    fig, (axT, axM, axK) = plt.subplots(1, 3, figsize=(a.wide, 2.3), layout="constrained")
for k, lab, c, ls in CFG:
    d = obs[k]; t = d["Time_ps"]; m = t >= 1.0
    axT.plot(t[m], d["T_mag_fit_K"][m], ls, color=c, lw=1.2, label=lab)
    axT.plot(t[m], d["T_phon_fit_K"][m], ls, color=c, lw=0.8)
    axM.plot(t[m], d["mu_mag_meV"][m], ls, color=c, lw=1.2)
for ax in (axT, axM):
    ax.set_xscale("log"); ax.set_xlim(1, 2000); ax.set_xlabel("Time (ps)")
if a.single:
    axT.set_xlabel(""); axT.tick_params(labelbottom=False)
axT.set_ylabel("Temperature (K)"); axT.set_ylim(290, 610)
axT.text(1.3, 470, r"$T^*_\mathrm{m}$", fontsize=8); axT.text(1.3, 312, r"$T_\mathrm{p}$", fontsize=8)
axT.legend(frameon=False, fontsize=6.5, loc="upper right", handlelength=2.2)
axM.set_ylabel(r"$\mu_\mathrm{m}$ (meV)"); axM.set_ylim(0, 4.2)

if a.single:
    for ax, l in zip((axT, axM), "ab"):
        ax.text(0.40 if l == "a" else 0.03, 0.95, f"({l})", transform=ax.transAxes, ha="left", va="top", fontweight="bold")
    save(fig, os.path.join(a.set, "figures"), "magmag_dyn_paper_single"); sys.exit()
# (c) magnon mode temperatures at t_modes, ph on: mm off vs mm on
for k, lab, mk in (("mmoff_phon", "mm off", dict(facecolors="none", edgecolors="0.45", s=4, linewidths=0.4)),
                   ("mmon_phon", "mm on", dict(color=CM, s=2.5, lw=0))):
    z = ml.resample(ml.load(runs[k]), [a.t_modes]); i = ml.pick(z, [a.t_modes])[0]
    Tm = ml.magnon_T(z, i)[0]; Em = z["w_mag"][:, 0]; ok = np.isfinite(Tm)
    axK.scatter(Em[ok], Tm[ok], rasterized=True, zorder=3 if k == "mmon_phon" else 2, **mk)
    d = obs[k]; Ts, mu = (float(np.interp(a.t_modes, d["Time_ps"], d[q])) for q in ("T_mag_fit_K", "mu_mag_meV"))
    E = np.linspace(mu + 0.3, Em[ok].max(), 400)
    axK.plot(E, Ts * E / (E - mu), ":", color=CM if k == "mmon_phon" else "0.45", lw=0.9, zorder=4)
axK.set_xscale("log"); axK.set_xlim(3, 600); axK.set_ylim(*( (300, 600) if a.t_modes >= 50 else (340, 640) ))
axK.set_xlabel("Magnon energy (meV)"); axK.set_ylabel(r"$T_{\mathrm{m},\mathbf{k}}$ (K)" if a.single else r"Mode temperature $T_{\mathrm{m},\mathbf{k}}$ (K)")
axK.legend(handles=[Line2D([], [], ls="", marker="o", ms=3, color=CM, label="mm on"),
                    Line2D([], [], ls="", marker="o", ms=3, mfc="none", mec="0.45", label="mm off"),
                    Line2D([], [], ls=":", color="k", lw=0.9, label=r"$T^*_\mathrm{m}\varepsilon/(\varepsilon-\mu_\mathrm{m})$")],
           frameon=False, fontsize=6.5, loc="upper right", handletextpad=0.3)
axK.text(0.04, 0.06, f"{a.t_modes:g} ps, ph on", transform=axK.transAxes, fontsize=7)
for ax, l in zip((axT, axM, axK), "abc"):
    if a.single:
        ax.text(0.40 if l == "a" else 0.03, 0.95, f"({l})", transform=ax.transAxes, ha="left", va="top", fontweight="bold")
    else:
        ax.text(-0.2, 1.03, f"({l})", transform=ax.transAxes, ha="left", va="bottom", fontweight="bold")
save(fig, os.path.join(a.set, "figures"), "magmag_dyn_paper" + ("_single" if a.single else "") + ("" if a.t_modes == 30 else f"_t{a.t_modes:g}"))
