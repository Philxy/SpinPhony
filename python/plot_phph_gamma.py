"""
Three-phonon scattering rate of bcc Fe against phonon energy: one panel, linear axes, all branches together (no branch distinction).

    python python/plot_phph_gamma.py [CSV] [--out NAME] [--ymin 0] [--ymax Y] [--xmax E] [--size 0.6] [--alpha 0.1] [--width 8] [--height 6]
                                     [--color "#2E4A7D"] [--fontsize 9] [--out_dir Outputs/paper/lifetimes]

CSV: path_lifetimes.csv of a bare run written with --phph (column gamma_phph_ps-1); default: Fe, N = 40, sigma = 2, 300 K.
One dot per phonon mode with a non-zero three-phonon rate. Writes <out_dir>/<NAME>.png and .pdf (width x height in cm).
"""
import argparse, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("csv", nargs="?", default="Outputs/convergence_rel/conv_rel_sigma_20261117/bccFe_N40_s2/path_lifetimes.csv")
ap.add_argument("--out", default="phph_gamma_bccFe_N40_s2")
ap.add_argument("--out_dir", default="Outputs/paper/lifetimes")
ap.add_argument("--ymin", type=float, default=0.0)
ap.add_argument("--ymax", type=float, default=None, help="default: 1.05 x the 99.9th percentile of the rates")
ap.add_argument("--xmax", type=float, default=None, help="default: 1.04 x the largest phonon energy")
ap.add_argument("--size", type=float, default=0.6, help="marker size (pt^2)")
ap.add_argument("--alpha", type=float, default=0.1)
ap.add_argument("--color", default="#2E4A7D", help="dot colour (default: the deep blue of the conserving phonons in plot_lifetimes_options.py)")
ap.add_argument("--width", type=float, default=8.0, help="figure width in cm")
ap.add_argument("--height", type=float, default=6.0, help="figure height in cm")
ap.add_argument("--fontsize", type=float, default=9.0)
a = ap.parse_args()

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": a.fontsize, "axes.labelsize": a.fontsize + 1, "xtick.labelsize": a.fontsize,
                     "ytick.labelsize": a.fontsize, "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "savefig.dpi": 400})
d = pd.read_csv(a.csv, comment="#")
if "gamma_phph_ps-1" not in d:
    raise SystemExit("no gamma_phph_ps-1 column: the run needs SpinPhony.py --phph")
p = d[(d.particle == "phonon") & (d["gamma_phph_ps-1"] > 0)]
E, g = p.energy_meV.to_numpy(float), p["gamma_phph_ps-1"].to_numpy(float)
ymax = a.ymax or 1.05 * np.quantile(g, 0.999)
fig, ax = plt.subplots(figsize=(a.width / 2.54, a.height / 2.54))
ax.scatter(E, g, s=a.size, color=a.color, alpha=a.alpha, linewidths=0, rasterized=True)
ax.set_xlim(0, a.xmax or 1.04 * E.max()); ax.set_ylim(a.ymin, ymax)
ax.set_xlabel("Energy (meV)"); ax.set_ylabel(r"Scattering rate (ps$^{-1}$)")
fig.tight_layout()
os.makedirs(a.out_dir, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(a.out_dir, f"{a.out}.{ext}"), bbox_inches="tight")
print(f"{len(p)} modes, E {E.min():.1f}-{E.max():.1f} meV, rate median {np.median(g):.3g}, mean {g.mean():.3g}, max {g.max():.3g} ps^-1 -> {os.path.join(a.out_dir, a.out)}.png")
