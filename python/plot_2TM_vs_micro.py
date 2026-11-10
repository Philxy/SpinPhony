"""
Two-temperature-model (2TM) relaxation versus microscopic bare dynamics.
Formatted for Physical Review B (PRB single-column width: 8.0 cm).
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import pub_style  # noqa: F401
except ImportError:
    pass

# ---------------------------------------------------------
# PRB Typography & Layout Configuration (8 cm / 3.15 in target)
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
    # Scaled font hierarchy for 8.0 cm width
    "font.size": 7.5,
    "axes.labelsize": 8.0,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    # Frame and inward tick styling
    "axes.linewidth": 0.65,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

# Harmonious complementary palette (Okabe-Ito / Slate)
MAG = "#C85A32"  # Warm terracotta / deep vermilion (magnons)
PH  = "#1D4E89"  # Deep indigo slate (phonons)


def main():
    ap = argparse.ArgumentParser(description="PRB-formatted 2TM vs microscopic dynamics.")
    ap.add_argument("--twotm", default="Outputs/dynamics/dyn_20261112/temperature_evolution_bte_output.csv")
    ap.add_argument("--micro", nargs="+", default=["Outputs/dynamics/dyn_20261112/N40_s0.1_on"])
    ap.add_argument("--labels", nargs="+", default=None, help="Legend text for microscopic runs")
    ap.add_argument("--logt", action="store_true", help="Logarithmic time axis")
    ap.add_argument("--only_T", action="store_true", help="Temperature panel only (the single-panel figure)")
    ap.add_argument("--out", default="Outputs/dynamics/dyn_20261112/figures_2TM")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # Physical dimensions: exactly 8.0 cm width (8.0 / 2.54 in), ~4:3 aspect ratio
    width_in = 8.0 / 2.54   # 3.1496 in
    height_in = 6.0 / 2.54  # 2.3622 in
    if a.only_T:
        fig, ax = plt.subplots(figsize=(width_in, height_in))
        axs = [ax]
    else:
        # (a) temperatures, (b) energy fractions E_m/E_tot and E_p/E_tot, (c) magnon chemical potential; common time axis, different heights
        fig, axs = plt.subplots(3, 1, figsize=(width_in, 13.0 / 2.54), sharex=True, gridspec_kw=dict(height_ratios=[3.0, 1.7, 1.3], hspace=0.08))
        ax = axs[0]
    micro_runs = []

    # 1. Plot Two-Temperature Model (2TM) reference curves
    tm = pd.read_csv(a.twotm).dropna()          # a csv that is still being written ends with a truncated row: drop rows with missing columns
    ax.plot(
        tm["Time(ps)"], tm["Tm(K)"],
        ls="--", color=MAG, lw=1.2, dashes=(4, 2),
        label=r"$T_{\mathrm{m}}$ (2TM)", zorder=3
    )
    ax.plot(
        tm["Time(ps)"], tm["Tp(K)"],
        ls="--", color=PH, lw=1.2, dashes=(4, 2),
        label=r"$T_{\mathrm{p}}$ (2TM)", zorder=3
    )

    # 2. Plot Microscopic Dynamics
    styles = [
        ("-", 1.2, 1.0),
        ((0, (3, 1.2, 1, 1.2)), 1.0, 0.85),
        (":", 1.0, 0.85)
    ]

    for k, run in enumerate(a.micro):
        run_file = os.path.join(run, "observables_dynamics.txt")
        if not os.path.exists(run_file):
            print(f"Warning: file not found: {run_file}")
            continue

        o = pd.read_csv(run_file, sep=r"\s+")
        lab = a.labels[k] if a.labels and k < len(a.labels) else (
            "micro" if len(a.micro) == 1 else os.path.basename(run.rstrip("/"))
        )
        ls, lw, al = styles[min(k, len(styles) - 1)]
        micro_runs.append((o, ls, lw, al))

        ax.plot(
            o.Time_ps, o.T_mag_fit_K,
            ls=ls, color=MAG, lw=lw, alpha=al,
            label=rf"$T_{{\mathrm{{m}}}}$ ({lab})", zorder=4
        )
        ax.plot(
            o.Time_ps, o.T_phon_fit_K,
            ls=ls, color=PH, lw=lw, alpha=al,
            label=rf"$T_{{\mathrm{{p}}}}$ ({lab})", zorder=4
        )

        print(f"{lab}: t = {o.Time_ps.iloc[-1]:g} ps  T_mag {o.T_mag_fit_K.iloc[-1]:.1f} K  T_phon {o.T_phon_fit_K.iloc[-1]:.1f} K")

    print(f"2TM: t = {tm['Time(ps)'].iloc[-1]:g} ps  T_mag {tm['Tm(K)'].iloc[-1]:.1f} K  T_phon {tm['Tp(K)'].iloc[-1]:.1f} K")

    if not a.only_T:
        # (b) energy fractions; they add up to one, so the magnons use the left and the phonons the right axis
        axb, axp = axs[1], axs[1].twinx()
        etot = tm["magnonEnergy(J)"] + tm["phononEnergy(J)"]
        axb.plot(tm["Time(ps)"], tm["magnonEnergy(J)"] / etot, ls="--", color=MAG, lw=1.2, dashes=(4, 2), zorder=3)
        axp.plot(tm["Time(ps)"], tm["phononEnergy(J)"] / etot, ls="--", color=PH, lw=1.2, dashes=(4, 2), zorder=3)
        for o, ls, lw, al in micro_runs:
            axb.plot(o.Time_ps, o.E_mag_meV / o.E_tot_meV, ls=ls, color=MAG, lw=lw, alpha=al, zorder=4)
            axp.plot(o.Time_ps, o.E_phon_meV / o.E_tot_meV, ls=ls, color=PH, lw=lw, alpha=al, zorder=4)
        axb.set_ylabel(r"$E_{\mathrm{m}}/E_{\mathrm{tot}}$", color=MAG)
        axp.set_ylabel(r"$E_{\mathrm{p}}/E_{\mathrm{tot}}$", color=PH)
        axb.tick_params(axis="y", colors=MAG); axp.tick_params(axis="y", colors=PH)
        axp.yaxis.set_minor_locator(ticker.AutoMinorLocator())
        # (c) magnon chemical potential (microscopic dynamics only: the 2TM does not conserve the magnon number)
        for o, ls, lw, al in micro_runs:
            axs[2].plot(o.Time_ps, o.mu_mag_meV, ls=ls, color=MAG, lw=lw, alpha=al, zorder=4)
        axs[2].set_ylabel(r"$\mu_{\mathrm{m}}$ (meV)")
        for letter, t in zip("abc", axs):
            t.text(0.03, 0.93, f"({letter})", transform=t.transAxes, va="top", ha="left")

    # Axes configuration & typography
    axs[-1].set_xlabel(r"Time $t$ (ps)")
    ax.set_ylabel(r"Temperature $T$ (K)")

    for t in axs:
        if a.logt:
            t.set_xscale("log")
            t.set_xlim(0.5, None)
            t.xaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=6))
            t.xaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=6))
        else:
            t.set_xlim(0, None)

    # Compact borderless legend
    ax.legend(
        frameon=False,
        loc="upper right",
        handlelength=1.6,
        handletextpad=0.4,
        labelspacing=0.25,
        columnspacing=0.8,
        borderaxespad=0.35,
    )

    fig.tight_layout(pad=0.2)
    base = os.path.join(a.out, "temperature_2TM_vs_micro" + ("" if a.only_T else "_energy_mu") + ("_logt" if a.logt else ""))
    fig.savefig(base + ".pdf", format="pdf")
    fig.savefig(base + ".png", dpi=600)
    plt.close(fig)
    print(f"Successfully wrote {base}.pdf and {base}.png")


if __name__ == "__main__":
    main()