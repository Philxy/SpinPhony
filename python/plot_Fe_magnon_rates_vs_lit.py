"""
bcc Fe at 300 K: magnon AND phonon scattering rates of the magnon-phonon (magnon-number-conserving exchange) channel, this work vs the literature points
embedded in python/plot-hybrid-lifetimesbccFe.py (read by conv_common.literature). One run only: the same bcc Fe run as the paper lifetimes
figure (option H of plot_lifetimes_options.py, N = 40, sigma = 2 meV, T = 300 K). Every grey-free coloured point is one magnon mode of the
40^3 BZ mesh with E > 5 meV. Literature: open diamonds (magnons) and open circles (phonons). Log-log, no lines.
    python3 python/plot_Fe_magnon_rates_vs_lit.py [--run DIR] [--lit_label "Ref. [X]"] [--out_dir Outputs/paper/lifetimes]
Writes Fe_rates_vs_literature_logx_logy.{pdf,png}.
"""
import argparse, os, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_lifetimes_rel as L
import conv_common as cc

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="Outputs/convergence_rel/conv_rel_sigma_20261117/bccFe_N40_s2")
ap.add_argument("--lit_label", default="literature", help="legend text of the literature points, e.g. 'Ref. [12]'")
ap.add_argument("--out_dir", default="Outputs/paper/lifetimes")
ap.add_argument("--size", type=float, default=0.8); ap.add_argument("--alpha", type=float, default=0.25)
a = ap.parse_args(); L.style(); os.makedirs(a.out_dir, exist_ok=True)

T = float(re.search(r"^T=([\d.]+)", open(os.path.join(a.run, "params.txt")).read(), re.M).group(1))
assert abs(T - 300.0) < 1e-6, f"run is at {T} K, not 300 K"
df, _ = L.load(a.run)
lit = cc.literature("bccFe")
COL = {"magnon": "#C85A32", "phonon": "#1D4E89"}; NM = {"magnon": "Magnons", "phonon": "Phonons"}; LMK = {"magnon": "D", "phonon": "o"}

# one figure, log-log: every magnon and phonon mode of the run (magnon-phonon exchange channel) and the literature points; no lines
fig, ax = plt.subplots(figsize=(3.375, 2.6))
for part in ("phonon", "magnon"):
    k = L.keep(df, part, "cons"); E, g = df.E[k].to_numpy(), df["cons"][k].to_numpy()
    ax.scatter(E, g, s=a.size, color=COL[part], alpha=a.alpha, linewidths=0, rasterized=True, zorder=2)
    ax.scatter([], [], s=12, color=COL[part], label=f"{NM[part]}, this work")
    print(f"{part}: {k.sum()} modes, E {E.min():.1f}..{E.max():.1f} meV, rate {g.min():.2e}..{g.max():.2e} ps^-1")
for part in ("phonon", "magnon"):
    li = lit[part]
    ax.scatter(li.E, li.g, marker=LMK[part], s=10, facecolor="white", edgecolor="k", linewidth=0.7, zorder=4, label=f"{NM[part]}, {a.lit_label}")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1.8, 800)
ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_xlabel("Energy (meV)"); ax.set_ylabel(r"Scattering rate $\gamma$ (ps$^{-1}$)")
h, l = ax.get_legend_handles_labels(); o = [1, 3, 0, 2]      # magnons first
ax.legend([h[i] for i in o], [l[i] for i in o], frameon=False, loc="upper left", handletextpad=0.3, fontsize=6.5)
fig.tight_layout(pad=0.3)
name = "Fe_rates_vs_literature_logx_logy"
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(a.out_dir, f"{name}.{ext}"), dpi=400)
print(" ->", os.path.join(a.out_dir, name + ".pdf / .png"))
