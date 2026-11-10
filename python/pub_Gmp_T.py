"""
G_mp vs temperature of bcc Fe and fcc Ni in one PRB-style figure (linear temperature axis, only T <= T_C).

    python python/pub_Gmp_T.py Outputs/convergence/<Tscan tag> [--out fig] [--linear_y] [--beaurepaire T:Gmin:Gmax[:label]]

Reads the runs of a temperature scan (Submit_convergence/make_runs.py --temps ...), G_mp = (1/N) sum E gamma_mp dn_BE/dT over the phonon modes
(magnon-phonon channel only, python/conv_common.py). --hline adds horizontal reference lines at a constant G_mp (e.g. Beaurepaire et al.);
the digitised experimental G_mp(T) of the ladder compound Ca9La5Cu24O41 is read from python/expGmp.py (axis calibration as there) and plotted as open triangles.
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
ap.add_argument("--hline", action="append", default=[], metavar="G:label",
                help="horizontal reference line at constant G_mp (W m^-3 K^-1), repeatable, e.g. --hline 8e17:'Beaurepaire et al.'")
ap.add_argument("--exp", default="python/expGmp.py", help="script holding the digitised experimental G_mp(T) of Ca9La5Cu24O41 (string data_no_log); 'none' to skip")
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
if a.exp and a.exp.lower() != "none" and os.path.exists(a.exp):
    import io
    import re
    src = open(a.exp).read()
    raw = re.search(r'data_no_log\s*=\s*"""(.*?)"""', src, re.S).group(1)
    Te, Ge = np.loadtxt(io.StringIO(raw.strip()), delimiter=",", unpack=True)
    x1, x2, y1, y2 = 50.0, 500.0, 0.02, 200.0                       # axis calibration of the digitised log-log plot (as in expGmp.py)
    T_exp = x1 * (x2 / x1) ** ((Te - x1) / (x2 - x1))
    G_exp = y1 * (y2 / y1) ** ((Ge - y1) / (y2 - y1)) * 1e15       # W m^-3 K^-1
    ax.plot(T_exp, G_exp / scale, "^", color="k", ms=3.5, mfc="none", mew=0.8, ls="none", label=r"exp. Ca$_9$La$_5$Cu$_{24}$O$_{41}$", zorder=5)
    pd.DataFrame({"T_K": T_exp, "G_W_m3K": G_exp}).sort_values("T_K").to_csv(base + "_exp.csv", index=False)
for item in a.hline:
    g0, _, lab = item.partition(":")
    ax.axhline(float(g0) / scale, color="0.25", ls="--", lw=1.0, label=lab or None, zorder=1)
ax.set_xlabel("temperature $T$ (K)")
ax.set_ylabel(r"$G_{mp}$ (10$^{16}$ W m$^{-3}$ K$^{-1}$)" if a.linear_y else r"$G_{mp}$ (W m$^{-3}$ K$^{-1}$)")
ax.set_xlim(0, None)
if not a.linear_y:
    ax.set_yscale("log")
ax.legend(frameon=False, loc="best")
fig.tight_layout(pad=0.4)
fig.savefig(base + ".pdf"); fig.savefig(base + ".png")
print("wrote", base + ".png")
