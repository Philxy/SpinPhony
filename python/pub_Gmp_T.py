"""
G_mp vs temperature of bcc Fe and fcc Ni in one PRB-style figure (linear temperature axis, only T <= T_C).

    python python/pub_Gmp_T.py Outputs/convergence/<Tscan tag> [--out fig] [--linear_y] [--beaurepaire T:Gmin:Gmax[:label]]

Reads the runs of a temperature scan (Submit_convergence/make_runs.py --temps ...), G_mp = (1/N) sum E gamma_mp dn_BE/dT over the phonon modes
(magnon-phonon channel only, python/conv_common.py). --beaurepaire adds the experimental reference as a vertical bar at temperature T spanning
Gmin..Gmax (W m^-3 K^-1).
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conv_common as cc

try:
    import scienceplots  # noqa: F401
    plt.style.use(["science", "no-latex"])
except Exception:
    plt.style.use("default")
serif = [f for f in ("Times New Roman", "Liberation Serif", "Nimbus Roman", "STIXGeneral", "DejaVu Serif")
         if any(f == x.name for x in font_manager.fontManager.ttflist)]
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": serif or ["serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "savefig.dpi": 600,
})

TC = {"bccFe": 1043.0, "fccNi": 627.0}
NAME = {"bccFe": "bcc Fe", "fccNi": "fcc Ni"}
COL = {"bccFe": "#0072B2", "fccNi": "#D55E00"}
MK = {"bccFe": "o", "fccNi": "s"}

ap = argparse.ArgumentParser()
ap.add_argument("scan")
ap.add_argument("--out", default=None)
ap.add_argument("--linear_y", action="store_true", help="linear y axis in units of 1e16 W m^-3 K^-1 (default: logarithmic)")
ap.add_argument("--show_tc", action="store_true", help="dotted vertical lines at the Curie temperatures")
ap.add_argument("--beaurepaire", default=None, metavar="T:Gmin:Gmax[:label]", help="experimental reference as a vertical bar (T in K, G in W m^-3 K^-1)")
a = ap.parse_args()

man = cc.load_scan(a.scan)
rows = []
for _, r in man[man.ok].iterrows():
    if r["T"] > TC[r.material] + 1e-9:
        continue
    lit = cc.literature(r.material)["phonon"]
    G_cell, G, _ = cc.gmp_of_run(cc.load_run(r.path), r.material, r["T"], lit)
    rows.append(dict(material=r.material, T=r["T"], N=r.N, smearing=r.smearing, G=G, G_cell=G_cell))
res = pd.DataFrame(rows).sort_values(["material", "T"])
base = a.out or os.path.join(a.scan, "Gmp_vs_T_prb")
res.to_csv(base + ".csv", index=False)
print(res.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

fig, ax = plt.subplots(figsize=(3.4, 2.7))
scale = 1e16 if a.linear_y else 1.0
for mat, g in res.groupby("material"):
    ax.plot(g["T"], g["G"] / scale, MK[mat] + "-", color=COL[mat], ms=4, lw=1.1, mfc="white" if mat == "fccNi" else COL[mat], mew=1.0,
            label=f"{NAME[mat]} ($N={int(g.N.iloc[0])}^3$, {g.smearing.iloc[0]:g} meV)")
    if a.show_tc:
        ax.axvline(TC[mat], color=COL[mat], ls=":", lw=0.8)
if a.beaurepaire:
    parts = a.beaurepaire.split(":")
    T0, g0, g1 = float(parts[0]), float(parts[1]), float(parts[2])
    lab = parts[3] if len(parts) > 3 else "Beaurepaire"
    ax.vlines(T0, g0 / scale, g1 / scale, color="k", lw=1.6, label=lab, zorder=6)
    ax.plot([T0, T0], [g0 / scale, g1 / scale], "_", color="k", ms=6, mew=1.4, zorder=6)
ax.set_xlabel("temperature $T$ (K)")
ax.set_ylabel(r"$G_{mp}$ (10$^{16}$ W m$^{-3}$ K$^{-1}$)" if a.linear_y else r"$G_{mp}$ (W m$^{-3}$ K$^{-1}$)")
ax.set_xlim(0, None)
if not a.linear_y:
    ax.set_yscale("log")
ax.legend(frameon=False, loc="best")
fig.tight_layout(pad=0.4)
fig.savefig(base + ".pdf"); fig.savefig(base + ".png")
print("wrote", base + ".png")
