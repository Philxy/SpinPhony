"""
Magnon-phonon coupling G_mp vs temperature T for bcc Fe and fcc Ni.
PRL-compliant style featuring harmonious palette, white-haloed markers,
and a permanent reference line for Beaurepaire et al. (0.31e17 W m^-3 K^-1).
"""
import argparse
import io
import os
import re
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conv_common as cc

# ---------------------------------------------------------
# PRL Typography & Layout Configuration
# ---------------------------------------------------------
serif_fonts = [
    f for f in ("Times New Roman", "Nimbus Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif")
    if any(f == x.name for x in font_manager.fontManager.ttflist)
]

plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": serif_fonts or ["serif"],
    "mathtext.fontset": "stix",
    # Single-column APS font hierarchy
    "font.size": 8.0,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    # Frame and inward tick specifications
    "axes.linewidth": 0.7,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 2.0,
    "ytick.minor.size": 2.0,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

TC = {"bccFe": 1043.0, "fccNi": 627.0}
NAME = {"bccFe": "bcc Fe", "fccNi": "fcc Ni"}

# Harmonious complementary palette: Deep Indigo Slate & Warm Terracotta
COL = {
    "bccFe": "#1D4E89",  # Deep indigo slate
    "fccNi": "#C85A32",  # Warm terracotta / rust
}

G_BEAUREPAIRE = 0.31e17  # W m^-3 K^-1 (Beaurepaire et al.)


def load_experimental_data(exp_path):
    """Loads digitized log-log calibration data for Ca9La5Cu24O41."""
    with open(exp_path, "r", encoding="utf-8") as f:
        src = f.read()
    raw = re.search(r'data_no_log\s*=\s*"""(.*?)"""', src, re.S).group(1)
    Te, Ge = np.loadtxt(io.StringIO(raw.strip()), delimiter=",", unpack=True)
    x1, x2, y1, y2 = 50.0, 500.0, 0.02, 200.0
    T_exp = x1 * (x2 / x1) ** ((Te - x1) / (x2 - x1))
    G_exp = y1 * (y2 / y1) ** ((Ge - y1) / (y2 - y1)) * 1e15  # W m^-3 K^-1
    return T_exp, G_exp


def main():
    ap = argparse.ArgumentParser(description="Generate PRL-formatted G_mp(T) figure.")
    ap.add_argument("scan", help="Path to convergence scan directory")
    ap.add_argument("--out", default=None, help="Output base filename")
    ap.add_argument("--linear_y", action="store_true", help="Linear y-axis in 10^16 W m^-3 K^-1 (default: log)")
    ap.add_argument("--show_tc", action="store_true", help="Vertical reference lines at Curie temperatures")
    ap.add_argument("--hline", action="append", default=[], metavar="G:label",
                    help="Additional horizontal line at G (W m^-3 K^-1), e.g., --hline 8e17:'label'")
    ap.add_argument("--exp", default="python/expGmp.py", help="Path to experimental data script ('none' to skip)")
    ap.add_argument("--nc_scan", action="append", default=[], metavar="DIR",
                    help="scan directory (subdirs <material>_..._T<T>K) whose gamma_rel (number-nonconserving, relativistic channel) gives an extra dashed G_mp curve; "
                         "writes a second figure <out>_nc. e.g. Outputs/scans/bccFe_fullbz_Tscan_20261106")
    a = ap.parse_args()

    # Load and process scan data
    man = cc.load_scan(a.scan)
    rows = []
    for _, r in man[man.ok].iterrows():
        if r["T"] > TC[r.material] + 1e-9:
            continue
        lit = cc.literature(r.material)["phonon"]
        G_cell, G, _ = cc.gmp_of_run(cc.load_run(r.path), r.material, r["T"], lit)
        rows.append(dict(material=r.material, T=r["T"], N=r.N, smearing=r.smearing, G=G, G_cell=G_cell))

    res = pd.DataFrame(rows).sort_values(["material", "T"])
    base = a.out or os.path.join(a.scan, "Gmp_vs_T_prl")
    res.to_csv(base + ".csv", index=False)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    # number-nonconserving G_mp (gamma_rel of the phonon rows, same formula)
    nc_rows = []
    for sd in a.nc_scan:
        for run in sorted(os.listdir(sd)):
            m = re.match(r"^(bccFe|fccNi)_.*_T(\d+)K$", run)
            f = os.path.join(sd, run, "path_lifetimes.csv")
            if not m or not os.path.exists(f):
                continue
            mat, T = m.group(1), float(m.group(2))
            if T > TC[mat] + 1e-9:
                continue
            d = pd.read_csv(f, comment="#")
            if "gamma_rel_ps-1" not in d:
                continue
            ph = d[d.particle == "phonon"]
            E = ph.energy_meV.to_numpy(float)
            keep = E > 0
            G_cell, G = cc.compute_Gmp(E[keep], ph["gamma_rel_ps-1"].to_numpy(float)[keep], np.ones(keep.sum()), T, d.q_idx.nunique(), cc.CELL_VOLUME[mat])
            nc_rows.append(dict(material=mat, T=T, G=G, G_cell=G_cell))
    nc_res = pd.DataFrame(nc_rows).sort_values(["material", "T"]) if nc_rows else None
    if nc_res is not None:
        nc_res.to_csv(base + "_nc.csv", index=False)
        print("number-nonconserving G_mp:")
        print(nc_res.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    for nc, base_out in ((None, base),) + (((nc_res, base + "_nc"),) if nc_res is not None else ()):
        draw(a, res, nc, base_out)


def draw(a, res, nc_res, base):
    # Single-column APS figure dimensions: 3.375 in x 2.45 in
    fig, ax = plt.subplots(figsize=(8/2.52, 6/2.52))
    scale = 1e16 if a.linear_y else 1.0

    # Plot simulation curves with white ring halo around solid central markers
    for mat, g in res.groupby("material"):
        ax.plot(
            g["T"], g["G"] / scale,
            linestyle="-",
            #marker="o",
            color=COL[mat],
            #markerfacecolor=COL[mat],
            #markeredgecolor="white",
            #markeredgewidth=1.1,
            #markersize=4.2,
            linewidth=1.0,
            label=NAME[mat],
            zorder=4,
        )
        if a.show_tc:
            ax.axvline(TC[mat], color=COL[mat], ls=":", lw=0.75, alpha=0.85, zorder=2)
            ax.text(
                TC[mat] - 14, ax.get_ylim()[1] if a.linear_y else 8e17 / scale,
                rf"$T_\mathrm{{C}}^{{\mathrm{{{mat[3:]}}}}}$",
                rotation=90, va="top", ha="right", fontsize=6.5, color=COL[mat]
            )

    if nc_res is not None:
        for mat, g in nc_res.groupby("material"):
            ax.plot(g["T"], g["G"] / scale, linestyle=(0, (3.8, 1.8)), color=COL[mat], linewidth=1.0, zorder=4,
                    label=NAME[mat] + r" (nc)")

    # Plot experimental comparison data
    if a.exp and a.exp.lower() != "none" and os.path.exists(a.exp):
        T_exp, G_exp = load_experimental_data(a.exp)
        ax.plot(
            T_exp, G_exp / scale,
            marker="^",
            color="#4A5568",  # Neutral slate grey to harmonize with indigo/terracotta
            markerfacecolor="none",
            markeredgewidth=0.75,
            markersize=3.6,
            linestyle="none",
            label=r"Expt. $\mathrm{Ca}_9\mathrm{La}_5\mathrm{Cu}_{24}\mathrm{O}_{41}$",
            zorder=3,
        )
        pd.DataFrame({"T_K": T_exp, "G_W_m3K": G_exp}).sort_values("T_K").to_csv(base + "_exp.csv", index=False)

    # Permanent reference level for Beaurepaire et al.
    ax.axhline(
        G_BEAUREPAIRE / scale,
        color="#718096",
        ls="--",
        lw=0.75,
        label=r"Beaurepaire et al.",
        zorder=1,
    )

    # Plot any additional user-specified horizontal reference lines
    for item in a.hline:
        g0, _, lab = item.partition(":")
        ax.axhline(float(g0) / scale, color="#718096", ls="--", lw=0.75, label=lab or None, zorder=1)

    # Axes limits and labels
    ax.set_xlabel(r"Temperature $T$ (K)")
    if a.linear_y:
        ax.set_ylabel(r"Coupling parameter $G_{\mathrm{mp}}$ ($10^{16}\ \mathrm{W}\ \mathrm{m}^{-3}\ \mathrm{K}^{-1}$)")
        ax.set_ylim(bottom=0)
    else:
        ax.set_ylabel(r"$G_{\mathrm{mp}}$ ($\mathrm{W}\ \mathrm{m}^{-3}\ \mathrm{K}^{-1}$)")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=8))
        ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=8))

    ax.set_xlim(0, 1100)

    # Clean borderless legend
    ax.legend(
        frameon=False,
        loc=("lower right" if nc_res is None else "center") if not a.linear_y else "best",
        bbox_to_anchor=(0.57, 0.27) if (nc_res is not None and not a.linear_y) else None,
        ncol=2 if nc_res is not None else 1, columnspacing=1.0,
        handlelength=1.6,
        handletextpad=0.5,
        labelspacing=0.35,
        borderaxespad=0.4,
    )

    fig.tight_layout(pad=0.2)
    fig.savefig(base + ".pdf", format="pdf")
    fig.savefig(base + ".png", dpi=600)
    plt.close(fig)
    print(f"Successfully generated {base}.pdf and {base}.png")


if __name__ == "__main__":
    main()