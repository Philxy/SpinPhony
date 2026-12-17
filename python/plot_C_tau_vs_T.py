"""
Microscopic heat capacities C_m(T), C_p(T) of the 2TM (python/twotemp_2TM.py, from the magnon / phonon mode energies, J m^-3 K^-1) and the characteristic magnon-phonon time
tau_mp(T) = C_m C_p / [(C_m + C_p) G] of the linearised 2TM, for the full G = G_exch + G_rel (the rel-only and exch-only curves are not shown).

    python python/plot_C_tau_vs_T.py [--tau_dir Outputs/twotemp] [--gmp Outputs/Gmp_vs_T_production.csv] [--out_dir Outputs/paper]

C_m, C_p: columns of tau_vs_T_<material>.csv (same inputs as the 2TM); G_exch, G_rel: Outputs/Gmp_vs_T_production.csv (production set, N = 40, sigma = 0.2, relativistic bare).
"""
import argparse, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np, pandas as pd
from scipy.integrate import quad
from scipy.optimize import curve_fit

ap = argparse.ArgumentParser()
ap.add_argument("--tau_dir", default="Outputs/twotemp"); ap.add_argument("--gmp", default="Outputs/Gmp_vs_T_production.csv"); ap.add_argument("--out_dir", default="Outputs/paper")
ap.add_argument("--materials", nargs="+", default=["bccFe"], choices=["bccFe", "fccNi"]); ap.add_argument("--fit_Tmin_debye", type=float, default=75.0); ap.add_argument("--fit_range_m", type=float, nargs=2, default=[30.0, 300.0]); ap.add_argument("--size", type=float, nargs=2, default=[8 / 2.54, 8.0 / 2.54])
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
MAG, PH, NEUT, REL = "#C85A32", "#1D4E89", "#2D3748", "#8E6BBF"
G = pd.read_csv(a.gmp); LS = {"bccFe": "-", "fccNi": (0, (3.8, 1.8))}; NAME = {"bccFe": "bcc Fe", "fccNi": "fcc Ni"}
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=a.size, sharex=True, gridspec_kw=dict(hspace=0.06, left=0.17, right=0.98, top=0.985, bottom=0.095))
out = []
for m in a.materials:
    t = pd.read_csv(os.path.join(a.tau_dir, f"tau_vs_T_{m}.csv")); g = G[G.material == m].set_index("T_K").loc[t.T_K]
    assert np.allclose(g.Gmp_W_m3K.values, t.Gmp_W_m3K.values, rtol=1e-3), "G of the tau table and of the production csv differ"
    ax1.plot(t.T_K, t.Cm_J_m3K, color=MAG, ls=LS[m], lw=1.0); ax1.plot(t.T_K, t.Cp_J_m3K, color=PH, ls=LS[m], lw=1.0)
    VOLM = {"bccFe": 2.8665 ** 3 / 2.0, "fccNi": 3.516822176 ** 3 / 4.0}[m] * 1e-30 * 6.02214076e23; R_ = 8.314462618       # molar volume (m^3/mol)
    def debye(T_, th): return np.array([9 * R_ / VOLM * (x_ ** -3) * quad(lambda u: u ** 4 * np.exp(u) / np.expm1(u) ** 2, 0, x_)[0] for x_ in th / np.atleast_1d(T_)])
    sel = t.T_K.values >= a.fit_Tmin_debye; thD = curve_fit(debye, t.T_K.values[sel], t.Cp_J_m3K.values[sel], p0=[400.0])[0][0]
    Tf_ = np.linspace(t.T_K.min(), t.T_K.max(), 200); ax1.plot(Tf_, debye(Tf_, thD), color="k", lw=0.7, ls=(0, (1, 1.6)), zorder=4)
    selm = (t.T_K.values >= a.fit_range_m[0]) & (t.T_K.values <= a.fit_range_m[1]); bm, lnam = np.polyfit(np.log(t.T_K.values[selm]), np.log(t.Cm_J_m3K.values[selm]), 1)
    ax1.plot(Tf_, np.exp(lnam) * Tf_ ** bm, color="k", lw=0.7, ls=(0, (1, 1.6)), zorder=4); print(f"{m}: Debye fit (T >= {a.fit_Tmin_debye:g} K): Theta_D = {thD:.1f} K ;  C_m = {np.exp(lnam):.4g} T^{bm:.3f} J m^-3 K^-1 ({a.fit_range_m[0]:g}-{a.fit_range_m[1]:g} K)")
    FIT = (thD, bm)
    red = t.Cm_J_m3K * t.Cp_J_m3K / (t.Cm_J_m3K + t.Cp_J_m3K)
    for col, key, lw, lsc in ((NEUT, "Gmp_W_m3K", 1.0, LS[m]),):
        tau = red.values / g[key].values * 1e12; ax2.plot(t.T_K, tau, color=col, ls=lsc, lw=lw, zorder=2 + (key == "Gmp_exch_W_m3K"))
        out.append(pd.DataFrame({"material": m, "channel": key, "T_K": t.T_K, "tau_ps": tau}))
ax1.set_yscale("log"); ax2.set_yscale("log"); ax1.set_ylabel(r"$C$ (J m$^{-3}$ K$^{-1}$)"); ax2.set_ylabel(r"$\tau_{\mathrm{mp}}$ (ps)"); ax2.set_xlabel("Temperature (K)")
ax1.text(0.08, 0.72, r"$C_{\mathrm{p}}$", color=PH, transform=ax1.transAxes, fontsize=8); ax1.text(0.5, 0.33, r"$C_{\mathrm{m}}$", color=MAG, transform=ax1.transAxes, fontsize=8)
if len(a.materials) > 1: ax1.legend(handles=[Line2D([0], [0], color="0.3", ls=LS[m], lw=1.0, label=NAME[m]) for m in a.materials], frameon=False, loc="lower right", handlelength=2.0, labelspacing=0.2)
else: ax1.text(0.96, 0.06, NAME[a.materials[0]], transform=ax1.transAxes, ha="right", va="bottom")
ax1.text(0.5, 0.88, rf"Debye, $\Theta_{{\mathrm{{D}}}}={FIT[0]:.0f}$ K", transform=ax1.transAxes, fontsize=6.3, ha="left", va="center", color="0.25"); ax1.text(0.5, 0.45, rf"$\propto T^{{{FIT[1]:.2f}}}$", transform=ax1.transAxes, fontsize=6.3, ha="left", va="center", color="0.25")
ax2.text(0.96, 0.9, r"$G=G_{\mathrm{exch}}+G_{\mathrm{rel}}$", transform=ax2.transAxes, ha="right", va="top", fontsize=6.5)
ax1.text(0.04, 0.93, "(a)", transform=ax1.transAxes, va="top"); ax2.text(0.04, 0.06, "(b)", transform=ax2.transAxes, va="bottom")
for ext in ("pdf", "png"): fig.savefig(os.path.join(a.out_dir, f"C_tau_vs_T.{ext}"))
d = pd.concat(out); d.to_csv(os.path.join(a.out_dir, "tau_mp_vs_T.csv"), index=False)
print(d[d.T_K.isin([100, 300, 600])].pivot_table(index=["material", "T_K"], columns="channel", values="tau_ps").round(1).to_string())
