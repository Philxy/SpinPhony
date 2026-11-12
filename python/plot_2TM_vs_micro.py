"""
Two-temperature-model (2TM) relaxation versus microscopic BTE dynamics.
Formatted for Physical Review B (PRB single-column width: 8.0 cm).

Styling & physics conventions:
  - Framework differentiation: 2TM = dashed (--), BTE = solid (-) strictly across all curves.
  - Subsystem colors: Magnons = terracotta (#C85A32), Phonons = indigo (#1D4E89).
  - Dual centered legends with explicit headings and asterisk notation for global BTE fits:
      1. "Boltzmann dynamics": 2-column legend for T_{\\mathrm{m}}^* and T_{\\mathrm{p}}^*
      2. "Two-temperature model": 2-column legend for T_{\\mathrm{m}} and T_{\\mathrm{p}}
  - Magnetization deviation displayed in percent: \\Delta M / M_0 (%).
  - Triple plot height set to 7.4 cm.
"""
import argparse
import os
import re
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import pub_style  # noqa: F401
except ImportError:
    pass

# ---------------------------------------------------------
# PRB Typography & Layout Configuration (8.0 cm / 3.15 in)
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
    "font.size": 7.5,
    "axes.labelsize": 8.0,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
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
    "xtick.minor.size": 1.8,
    "xtick.major.width": 0.6,
    "xtick.major.width": 0.6,
    "xtick.minor.width": 0.45,
    "xtick.minor.width": 0.45,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

# Harmonious, color-blind safe palette matching PRB manuscript standards
MAG   = "#C85A32"  # Warm terracotta / deep vermilion (magnons)
PH    = "#1D4E89"  # Deep indigo slate (phonons)
NEUT  = "#2D3748"  # Dark neutral slate (magnetization / total energy)
DASH_2TM = (0, (3.8, 1.8))


def format_run_label(raw_path, idx, total_runs, custom_labels):
    """Translates run folders into physical BTE channel labels."""
    if custom_labels and idx < len(custom_labels):
        return custom_labels[idx]
    if total_runs == 1:
        return "BTE"
    folder = os.path.basename(raw_path.rstrip("/"))
    if folder.endswith("_on"):
        return "BTE (ph-ph on)"
    if folder.endswith("_off"):
        return "BTE (ph-ph off)"
    m = re.match(r"N(\d+)_s([\d.]+)", folder)
    if m:
        return rf"BTE ($N={m.group(1)}^3$)"
    return f"BTE ({folder})"


def add_dual_framework_legends(ax):
    """
    Adds two stacked legends centered relative to each other:
      1. 'Boltzmann dynamics': T_{m}^* and T_{p}^* (quasi-equilibrium global fit)
      2. 'Two-temperature model': T_{m} and T_{p}
    """
    col_spacing = 1.0
    handle_len = 1.4

    # Legend 1: Boltzmann dynamics (Quasi-equilibrium effective temperatures)
    bte_handles = [
        Line2D([0], [0], color=MAG, ls="-", lw=1.2, label=r"$T_{\mathrm{m}}^*$"),
        Line2D([0], [0], color=PH,  ls="-", lw=1.2, label=r"$T_{\mathrm{p}}^*$"),
    ]
    leg_bte = ax.legend(
        handles=bte_handles,
        title="Boltzmann dynamics",
        title_fontsize=6.8,
        ncol=2,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        handlelength=handle_len,
        handletextpad=0.35,
        columnspacing=col_spacing,
        borderaxespad=0.2,
    )
    leg_bte._legend_box.align = "center"
    ax.add_artist(leg_bte)

    # Legend 2: Two-temperature model (2TM)
    ttm_handles = [
        Line2D([0], [0], color=MAG, ls=DASH_2TM, lw=1.1, label=r"$T_{\mathrm{m}}$"),
        Line2D([0], [0], color=PH,  ls=DASH_2TM, lw=1.1, label=r"$T_{\mathrm{p}}$"),
    ]
    leg_ttm = ax.legend(
        handles=ttm_handles,
        title="Two-temperature model",
        title_fontsize=6.8,
        ncol=2,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.71),
        handlelength=handle_len,
        handletextpad=0.35,
        columnspacing=col_spacing,
        borderaxespad=0.2,
    )
    leg_ttm._legend_box.align = "center"


def main():
    ap = argparse.ArgumentParser(description="PRB-formatted 2TM vs microscopic BTE dynamics.")
    ap.add_argument("--twotm", default="Outputs/dynamics/dyn_20261112/temperature_evolution_bte_output.csv")
    ap.add_argument("--micro", nargs="+", default=["Outputs/dynamics/dyn_20261112/N40_s0.1_on"])
    ap.add_argument("--labels", nargs="+", default=None, help="Legend text for microscopic BTE runs")
    ap.add_argument("--logt", action="store_true", help="Logarithmic time axis")
    ap.add_argument("--only_T", action="store_true", help="Temperature panel only (single-panel figure)")
    ap.add_argument("--out", default="Outputs/dynamics/dyn_20261112/figures_2TM")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    width_in = 8.0 / 2.54  # 3.1496 in (8.0 cm PRB single column)

    # ------------------------------------------------------------------
    # Load and clean Data
    # ------------------------------------------------------------------
    tm = pd.read_csv(a.twotm).dropna(subset=["Time(ps)", "Tm(K)", "Tp(K)"])

    bte_markers = ["", "o", "s", "^"]
    micro_runs = []
    for k, run in enumerate(a.micro):
        run_file = os.path.join(run, "observables_dynamics.txt")
        if not os.path.exists(run_file):
            print(f"Warning: file not found: {run_file}")
            continue
        o = pd.read_csv(run_file, sep=r"\s+")
        lab = format_run_label(run, k, len(a.micro), a.labels)
        mk = bte_markers[k % len(bte_markers)]
        lw = 1.2 if k == 0 else 1.0
        al = 1.0 if k == 0 else 0.85
        micro_runs.append((o, mk, lw, al, lab, run))
        print(f"{lab}: t = {o.Time_ps.iloc[-1]:g} ps  T_m* = {o.T_mag_fit_K.iloc[-1]:.1f} K  T_p* = {o.T_phon_fit_K.iloc[-1]:.1f} K")

    t_end = max((o.Time_ps.iloc[-1] for o, *_ in micro_runs), default=0.0)
    if micro_runs and tm["Time(ps)"].iloc[-1] < t_end:          # 2TM ends before the Boltzmann run: its (saturated) last values are held constant up to the end of the run
        print(f"2TM ends at {tm['Time(ps)'].iloc[-1]:g} ps, continued with its last values to {t_end:g} ps")
        last = tm.iloc[[-1]].copy(); last["Time(ps)"] = t_end
        tm = pd.concat([tm, last], ignore_index=True)
    print(f"2TM: t = {tm['Time(ps)'].iloc[-1]:g} ps  T_m = {tm['Tm(K)'].iloc[-1]:.1f} K  T_p = {tm['Tp(K)'].iloc[-1]:.1f} K")

    # =========================================================================
    # FIGURE 1: Temperature relaxation (+ optional magnon chemical potential mu_m)
    # =========================================================================
    if a.only_T:
        fig, ax = plt.subplots(figsize=(width_in, 5.6 / 2.54))
        axs = [ax]
    else:
        fig, axs = plt.subplots(
            2, 1, figsize=(width_in, 7.8 / 2.54), sharex=True,
            gridspec_kw=dict(height_ratios=[2.4, 1.15], hspace=0.07)
        )
        ax = axs[0]

    # 1. Two-temperature model (2TM) -> STRICTLY DASHED (--)
    ax.plot(tm["Time(ps)"], tm["Tm(K)"], ls=DASH_2TM, color=MAG, lw=1.1, zorder=3)
    ax.plot(tm["Time(ps)"], tm["Tp(K)"], ls=DASH_2TM, color=PH,  lw=1.1, zorder=3)

    # 2. Microscopic BTE -> STRICTLY SOLID (-)
    for o, mk, lw, al, _, _ in micro_runs:
        markevery = max(1, len(o) // 12) if mk else None
        ax.plot(
            o.Time_ps, o.T_mag_fit_K, ls="-", marker=mk if mk else None,
            markevery=markevery, markersize=3.2, markerfacecolor=MAG, markeredgecolor="white", markeredgewidth=0.7,
            color=MAG, lw=lw, alpha=al, zorder=4
        )
        ax.plot(
            o.Time_ps, o.T_phon_fit_K, ls="-", marker=mk if mk else None,
            markevery=markevery, markersize=3.2, markerfacecolor=PH, markeredgecolor="white", markeredgewidth=0.7,
            color=PH, lw=lw, alpha=al, zorder=4
        )

    # Add the dual legends with headings
    add_dual_framework_legends(ax)

    # Panel (b): Magnon chemical potential mu_m
    if not a.only_T:
        axs[1].axhline(0, color=NEUT, ls=DASH_2TM, lw=0.7, zorder=2)  # 2TM assumes mu_m = 0
        for o, mk, lw, al, _, _ in micro_runs:
            markevery = max(1, len(o) // 12) if mk else None
            axs[1].plot(
                o.Time_ps, o.mu_mag_meV, ls="-", marker=mk if mk else None,
                markevery=markevery, markersize=3.2, markerfacecolor=MAG, markeredgecolor="white", markeredgewidth=0.7,
                color=MAG, lw=lw, alpha=al, zorder=4
            )
        axs[1].set_ylabel(r"$\mu_{\mathrm{m}}$ (meV)")
        for letter, t in zip("ab", axs):
            t.text(0.025, 0.92 if letter == "a" else 0.88, f"({letter})", transform=t.transAxes, va="top", ha="left")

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

    fig.subplots_adjust(top=0.98, bottom=0.12, left=0.15, right=0.98)
    base = os.path.join(a.out, "temperature_BTE_vs_2TM" + ("" if a.only_T else "_mu") + ("_logt" if a.logt else ""))
    fig.savefig(base + ".pdf", format="pdf")
    fig.savefig(base + ".png", dpi=600)
    plt.close(fig)
    print(f"Successfully wrote {base}.pdf and {base}.png")

    if a.only_T:
        return

    # =========================================================================
    # FIGURE 2: 3-Panel (T, Magnetization shift in %, and Chemical Potential)
    # Height set to exactly 7.4 cm
    # =========================================================================
    fig3, ax3 = plt.subplots(
        3, 1, figsize=(width_in, 6.2 / 2.54), sharex=True,
        gridspec_kw=dict(height_ratios=[2.2, 1.1, 1.1], hspace=0.07)
    )

    # (a) Temperatures
    ax3[0].plot(tm["Time(ps)"], tm["Tm(K)"], ls=DASH_2TM, color=MAG, lw=1.1, zorder=3)
    ax3[0].plot(tm["Time(ps)"], tm["Tp(K)"], ls=DASH_2TM, color=PH,  lw=1.1, zorder=3)
    add_dual_framework_legends(ax3[0])

    # (b) Magnetization relaxation in percent: Delta M / M_0 (%)
    if "M/M0" in tm.columns:
        ax3[1].plot(tm["Time(ps)"], tm["M/M0"] * 100.0, ls=DASH_2TM, color=NEUT, lw=1.1, zorder=3)
    ax3[1].axhline(0, color="0.80", lw=0.5, zorder=0)

    # (c) Magnon chemical potential
    ax3[2].axhline(0, color=NEUT, ls=DASH_2TM, lw=0.7, zorder=1)

    for o, mk, lw, al, lab, run in micro_runs:
        markevery = max(1, len(o) // 12) if mk else None
        nq = None
        pf = os.path.join(run, "params.txt")
        if os.path.exists(pf):
            with open(pf, "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("N="):
                        nq = int(line.strip().split("=")[1]) ** 3

        ax3[0].plot(
            o.Time_ps, o.T_mag_fit_K, ls="-", marker=mk if mk else None,
            markevery=markevery, markersize=3.2, markerfacecolor=MAG, markeredgecolor="white", markeredgewidth=0.7,
            color=MAG, lw=lw, alpha=al, zorder=4
        )
        ax3[0].plot(
            o.Time_ps, o.T_phon_fit_K, ls="-", marker=mk if mk else None,
            markevery=markevery, markersize=3.2, markerfacecolor=PH, markeredgecolor="white", markeredgewidth=0.7,
            color=PH, lw=lw, alpha=al, zorder=4
        )

        if nq:
            dm_pct = -100.0 * (o.N_mag - o.N_mag.iloc[0]) / nq
            ax3[1].plot(
                o.Time_ps, dm_pct, ls="-", marker=mk if mk else None,
                markevery=markevery, markersize=3.2, markerfacecolor=NEUT, markeredgecolor="white", markeredgewidth=0.7,
                color=NEUT, lw=lw, alpha=al, zorder=4
            )
            print(f"{lab}: max |dM/M0| = {np.abs(dm_pct).max():.2e} %")

        ax3[2].plot(
            o.Time_ps, o.mu_mag_meV, ls="-", marker=mk if mk else None,
            markevery=markevery, markersize=3.2, markerfacecolor=MAG, markeredgecolor="white", markeredgewidth=0.7,
            color=MAG, lw=lw, alpha=al, zorder=4
        )

    ax3[0].set_ylabel(r"Temperature $T$ (K)")
    ax3[1].set_ylabel(r"$\Delta M / M_0$ (%)")
    ax3[2].set_ylabel(r"$\mu_{\mathrm{m}}$ (meV)")
    ax3[2].set_xlabel(r"Time $t$ (ps)")

    for letter, t in zip("abc", ax3):
        t.text(0.025, 0.92 if letter == "a" else 0.88, f"({letter})", transform=t.transAxes, va="top", ha="left")
        if a.logt:
            t.set_xscale("log")
            t.set_xlim(0.5, None)
            t.xaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=6))
            t.xaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=6))
        else:
            t.set_xlim(0, None)

    fig3.subplots_adjust(top=0.98, bottom=0.12, left=0.15, right=0.98)
    base3 = os.path.join(a.out, "temperature_magnetization_mu_BTE_vs_2TM" + ("_logt" if a.logt else ""))
    fig3.savefig(base3 + ".pdf", format="pdf")
    fig3.savefig(base3 + ".png", dpi=600)
    plt.close(fig3)
    print(f"Successfully wrote {base3}.pdf and {base3}.png")

    # =========================================================================
    # FIGURE 3: Energy Partitioning & Total Energy Conservation
    # =========================================================================
    fig2, (axa, axt) = plt.subplots(
        2, 1, figsize=(width_in, 7.5 / 2.54), sharex=True,
        gridspec_kw=dict(height_ratios=[1.6, 1.0], hspace=0.07)
    )
    axp = axa.twinx()

    etot_tm = tm["magnonEnergy(J)"] + tm["phononEnergy(J)"]
    axa.plot(tm["Time(ps)"], tm["magnonEnergy(J)"] / etot_tm, ls=DASH_2TM, color=MAG,  lw=1.1, zorder=3)
    axp.plot(tm["Time(ps)"], tm["phononEnergy(J)"] / etot_tm, ls=DASH_2TM, color=PH,   lw=1.1, zorder=3)
    axt.plot(tm["Time(ps)"], etot_tm / etot_tm.iloc[0],       ls=DASH_2TM, color=NEUT, lw=1.1, zorder=3)

    for o, mk, lw, al, lab, _ in micro_runs:
        markevery = max(1, len(o) // 12) if mk else None
        axa.plot(
            o.Time_ps, o.E_mag_meV / o.E_tot_meV, ls="-", marker=mk if mk else None,
            markevery=markevery, markersize=3.2, markerfacecolor=MAG, markeredgecolor="white", markeredgewidth=0.7,
            color=MAG, lw=lw, alpha=al, zorder=4
        )
        axp.plot(
            o.Time_ps, o.E_phon_meV / o.E_tot_meV, ls="-", marker=mk if mk else None,
            markevery=markevery, markersize=3.2, markerfacecolor=PH, markeredgecolor="white", markeredgewidth=0.7,
            color=PH, lw=lw, alpha=al, zorder=4
        )
        axt.plot(
            o.Time_ps, o.E_tot_meV / o.E_tot_meV.iloc[0], ls="-", marker=mk if mk else None,
            markevery=markevery, markersize=3.2, markerfacecolor=NEUT, markeredgecolor="white", markeredgewidth=0.7,
            color=NEUT, lw=lw, alpha=al, zorder=4
        )
        print(f"{lab}: total energy drift = {100 * (o.E_tot_meV.iloc[-1] / o.E_tot_meV.iloc[0] - 1):+.4f} %")

    print(f"2TM: total energy drift = {100 * (etot_tm.iloc[-1] / etot_tm.iloc[0] - 1):+.4f} %")

    axa.set_ylabel(r"$E_{\mathrm{m}} / E_{\mathrm{tot}}$", color=MAG)
    axp.set_ylabel(r"$E_{\mathrm{p}} / E_{\mathrm{tot}}$", color=PH)
    axa.tick_params(axis="y", colors=MAG)
    axp.tick_params(axis="y", colors=PH)
    axa.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    col_spacing = 1.0
    handle_len = 1.4

    bte_energy_handles = [
        Line2D([0], [0], color=MAG, ls="-", lw=1.2, label=r"$E_{\mathrm{m}}/E_{\mathrm{tot}}$"),
        Line2D([0], [0], color=PH,  ls="-", lw=1.2, label=r"$E_{\mathrm{p}}/E_{\mathrm{tot}}$"),
    ]
    leg_e_bte = axa.legend(
        handles=bte_energy_handles,
        title="Boltzmann dynamics",
        title_fontsize=6.8,
        ncol=2,
        frameon=False,
        loc="center right",
        bbox_to_anchor=(0.99, 0.65),
        handlelength=handle_len,
        handletextpad=0.35,
        columnspacing=col_spacing,
    )
    leg_e_bte._legend_box.align = "center"
    axa.add_artist(leg_e_bte)

    ttm_energy_handles = [
        Line2D([0], [0], color=MAG, ls=DASH_2TM, lw=1.1, label=r"$E_{\mathrm{m}}/E_{\mathrm{tot}}$"),
        Line2D([0], [0], color=PH,  ls=DASH_2TM, lw=1.1, label=r"$E_{\mathrm{p}}/E_{\mathrm{tot}}$"),
    ]
    leg_e_ttm = axa.legend(
        handles=ttm_energy_handles,
        title="Two-temperature model",
        title_fontsize=6.8,
        ncol=2,
        frameon=False,
        loc="center right",
        bbox_to_anchor=(0.99, 0.35),
        handlelength=handle_len,
        handletextpad=0.35,
        columnspacing=col_spacing,
    )
    leg_e_ttm._legend_box.align = "center"

    axt.set_ylabel(r"$E_{\mathrm{tot}}(t) / E_{\mathrm{tot}}(0)$")
    axt.ticklabel_format(axis="y", useOffset=False)
    axt.set_ylim(0.99, 1.01)
    axt.set_xlabel(r"Time $t$ (ps)")

    framework_simple = [
        Line2D([0], [0], color=NEUT, ls="-", lw=1.2, label="BTE"),
        Line2D([0], [0], color=NEUT, ls=DASH_2TM, lw=1.1, label="2TM"),
    ]
    leg_simple = axt.legend(
        handles=framework_simple, frameon=False, loc="lower right",
        handlelength=1.4, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.35
    )
    leg_simple._legend_box.align = "center"

    for letter, t in zip("ab", (axa, axt)):
        t.text(0.025, 0.90 if letter == "a" else 0.86, f"({letter})", transform=t.transAxes, va="top", ha="left")
        if a.logt:
            t.set_xscale("log")
            t.set_xlim(0.5, None)
            t.xaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=6))
            t.xaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=6))
        else:
            t.set_xlim(0, None)

    fig2.subplots_adjust(top=0.98, bottom=0.12, left=0.15, right=0.88)
    base2 = os.path.join(a.out, "energy_BTE_vs_2TM" + ("_logt" if a.logt else ""))
    fig2.savefig(base2 + ".pdf", format="pdf")
    fig2.savefig(base2 + ".png", dpi=600)
    plt.close(fig2)
    print(f"Successfully wrote {base2}.pdf and {base2}.png")


if __name__ == "__main__":
    main()