"""
Triple figure of the bare relaxation dynamics of bcc Fe (T_mag 600 K -> T_phon 300 K), PRB style, one reproducible program.

    python python/plot_dynamics_triple.py [--run RUN_DIR] [--twotm CSV] [--out DIR] [--size W H]
        [--scatter_times 0 5 50 100 250] [--band_times 0 1 2 5 10 20 30 40 50 75 100 250] [--band_fraction 0.35] [--band_lw 2.0]

Left (a-c, common time axis):  temperatures of the two-temperature model (dashed) and of the Boltzmann dynamics (solid, T* from the thermal fit with mu), magnetization change in %, magnon chemical potential.
Middle (d):  magnon mode temperature vs energy at several times (stacked panels, dashed line = mean over the modes).
Right (e):   magnon band along Gamma-H-N-Gamma-P-H, stacked in time (offset, time labels at the left), colour = local mode temperature.
Mode temperature T = E/(k_B ln(1 + 1/n)) (mu = 0 effective temperature) from RUN_DIR/occupation_snapshots_bare.npz, interpolated to the requested times;
the band and its temperature are interpolated from the grid onto the exact path (python/modeT_lib.py).
Output: <out>/dynamics_triple[_combined|_side].{pdf,png}   (--mid: magnons | combined | side, see the options)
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
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modeT_lib as ml

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="Outputs/dynamics_1ns_rel/N40_s0.1_on")
ap.add_argument("--twotm", default="Outputs/twotemp/evolution_bccFe_exact.csv")
ap.add_argument("--out", default="Outputs/dynamics_1ns_rel/figures_triple")
ap.add_argument("--size", type=float, nargs=2, default=[16/2.54, 3.0], metavar=("W", "H"), help="figure size in inches (16 cm wide)")
ap.add_argument("--scatter_times", type=float, nargs="+", default=[0, 5, 50, 200, 1000])
ap.add_argument("--band_times", type=float, nargs="+", default=[0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
ap.add_argument("--band_fraction", type=float, default=0.35, help="fraction of the band-panel height taken by one curve (larger = closer curves)")
ap.add_argument("--band_lw", type=float, default=1.5)
ap.add_argument("--S", type=float, default=1.1, help="spin S per cell for the Boltzmann magnetization change dM/M0 = (N(0)-N)/(n_q S) (bcc Fe: 1.1)")
ap.add_argument("--lw_scale", type=float, default=0.75, help="factor applied to the line widths of the left column (a-d)")
ap.add_argument("--npath", type=int, default=160)
ap.add_argument("--smooth_T", type=float, default=0.07, help="Gaussian smoothing of the mode temperature along the path (units of 2 pi/a)")
ap.add_argument("--ecut", type=float, default=0.2)
ap.add_argument("--no_letters", action="store_true")
ap.add_argument("--mid", nargs="+", default=["combined", "side"], choices=["magnons", "combined", "side"],
                help="middle panel(s): magnons only (original), combined (magnon and phonon dots in the same panels, one mean line each) or side (magnons | phonons side by side, shared x and y); one figure per entry")
ap.add_argument("--share_x", action="store_true", help="side-by-side version: share the energy axis of magnons and phonons (default: own energy axis for the phonons, shared y)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

serif = [f for f in ("Times New Roman", "Nimbus Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif") if any(f == x.name for x in font_manager.fontManager.ttflist)]
plt.rcParams.update({                                                   # the styling of python/plot_2TM_vs_micro.py (PRB)
    "text.usetex": False, "font.family": "serif", "font.serif": serif or ["serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 8.0, "legend.fontsize": 6.5, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
    "axes.linewidth": 0.65, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True, "xtick.major.size": 3.2, "ytick.major.size": 3.2,
    "xtick.minor.size": 1.8, "ytick.minor.size": 1.8, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45, "ytick.minor.width": 0.45, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
MAG, PH, NEUT = "#C85A32", "#1D4E89", "#2D3748"          # magnons terracotta, phonons indigo, magnetization / total energy slate
DASH_2TM = (0, (3.8, 1.8))                               # two-temperature model: always dashed; Boltzmann (BTE) dynamics: always solid


def add_dual_framework_legends(ax):
    """two stacked, centred legends with headings: 'Boltzmann dynamics' (T_m^*, T_p^*: global thermal fits) and 'Two-temperature model' (T_m, T_p)"""
    bte = [Line2D([0], [0], color=MAG, ls="-", lw=1.2, label=r"$T_{\mathrm{m}}^*$"), Line2D([0], [0], color=PH, ls="-", lw=1.2, label=r"$T_{\mathrm{p}}^*$")]
    leg = ax.legend(handles=bte, title="Boltzmann dynamics", title_fontsize=6.8, ncol=2, frameon=False, loc="upper right", bbox_to_anchor=(0.99, 0.99),
                    handlelength=1.4, handletextpad=0.35, columnspacing=1.0, borderaxespad=0.2)
    leg._legend_box.align = "center"
    ax.add_artist(leg)
    ttm = [Line2D([0], [0], color=MAG, ls=DASH_2TM, lw=1.1, label=r"$T_{\mathrm{m}}$"), Line2D([0], [0], color=PH, ls=DASH_2TM, lw=1.1, label=r"$T_{\mathrm{p}}$")]
    leg2 = ax.legend(handles=ttm, title="Two-temperature model", title_fontsize=6.8, ncol=2, frameon=False, loc="upper right", bbox_to_anchor=(0.99, 0.71),
                     handlelength=1.4, handletextpad=0.35, columnspacing=1.0, borderaxespad=0.2)
    leg2._legend_box.align = "center"


# ------------------------------------------------------------------ data
tm = pd.read_csv(a.twotm).dropna()
if "t_ps" in tm.columns:                                     # output of python/twotemp_2TM.py (evolution_<material>_<model>.csv)
    tm = tm.rename(columns={"t_ps": "Time(ps)", "Tm_K": "Tm(K)", "Tp_K": "Tp(K)", "dM_over_M0": "M/M0"})
obs = pd.read_csv(os.path.join(a.run, "observables_dynamics.txt"), sep=r"\s+")
if tm["Time(ps)"].iloc[-1] < obs.Time_ps.iloc[-1]:           # 2TM ends before the Boltzmann run: its (saturated) last values are held constant up to the end of the run
    print(f"2TM ends at {tm['Time(ps)'].iloc[-1]:g} ps, continued with its last values to {obs.Time_ps.iloc[-1]:g} ps")
    last = tm.iloc[[-1]].copy(); last["Time(ps)"] = obs.Time_ps.iloc[-1]
    tm = pd.concat([tm, last], ignore_index=True)
n_q = None
pf = os.path.join(a.run, "params.txt")
if os.path.exists(pf):
    for line in open(pf):
        if line.startswith("N="):
            n_q = int(line.split()[0].split("=")[1]) ** 3              # "N=12" or "N=12 magmag=on ..."
raw = ml.load(a.run)
Zs, Zb = ml.resample(raw, a.scatter_times), ml.resample(raw, a.band_times)
sel_s, sel_b = ml.pick(Zs, a.scatter_times), ml.pick(Zb, a.band_times)
Em = raw["w_mag"][:, 0]
path = ml.BandPath(raw, npath=a.npath, ecut=a.ecut)
Edense = path.energy(Em)
Emax = float(np.nanmax(Edense))
Tm_s = {i: ml.magnon_T(Zs, i, a.ecut) for i in sel_s}
Tp_s = {i: ml.phonon_T(Zs, i, a.ecut) for i in sel_s}
Tm_b = {i: path.temperature(ml.magnon_T(Zb, i, a.ecut)[0], smooth=a.smooth_T) for i in sel_b}
tag = lambda z, i: f"{z['time_ps'][i]:g} ps"

def ref_state(i):
    """thermal reference state of snapshot i: (T*_m, mu_m, T*_p) of the global fit at that time (panels a, c)"""
    t = Zs["time_ps"][i]
    return tuple(float(np.interp(t, obs.Time_ps, obs[c])) for c in ("T_mag_fit_K", "mu_mag_meV", "T_phon_fit_K"))


def ref_mag(x, i):
    """mu = 0 mode temperature of a Bose distribution with (T*, mu*):  T_ref(E) = T* E / (E - mu*)"""
    Ts, mu, _ = ref_state(i); E = np.linspace(max(np.nanmin(x), mu * 1.002 + 1e-6), np.nanmax(x), 500)
    return E, Ts * E / (E - mu)


def build(mid):
    # ------------------------------------------------------------------ layout
    fig = plt.figure(figsize=tuple(a.size))
    wr = [1.0, 1.45, 1.25] if mid == "side" else [1.0, 0.9, 1.25]
    gs = fig.add_gridspec(1, 3, width_ratios=wr, wspace=0.46, left=0.07, right=0.925, top=0.975, bottom=0.115)
    gl = gs[0, 0].subgridspec(3, 1, height_ratios=[3.0, 1.5, 1.3], hspace=0.10)
    axT = fig.add_subplot(gl[0, 0])
    axM = fig.add_subplot(gl[1, 0], sharex=axT)
    axU = fig.add_subplot(gl[2, 0], sharex=axT)

    # (a) temperatures: 2TM dashed, Boltzmann dynamics solid (global thermal fits T*)
    axT.plot(tm["Time(ps)"], tm["Tm(K)"], ls=DASH_2TM, color=MAG, lw=1.1, zorder=3)
    axT.plot(tm["Time(ps)"], tm["Tp(K)"], ls=DASH_2TM, color=PH, lw=1.1, zorder=3)
    axT.plot(obs.Time_ps, obs.T_mag_fit_K, ls="-", color=MAG, lw=1.2, zorder=4)
    axT.plot(obs.Time_ps, obs.T_phon_fit_K, ls="-", color=PH, lw=1.2, zorder=4)
    axT.set_ylabel("Temperature (K)")
    add_dual_framework_legends(axT)
    # (b) magnetization change in percent
    if "M/M0" in tm.columns:
        axM.plot(tm["Time(ps)"], tm["M/M0"] * 100.0, ls=DASH_2TM, color=NEUT, lw=1.1, zorder=3)
    if n_q:
        axM.plot(obs.Time_ps, -100.0 * (obs.N_mag - obs.N_mag.iloc[0]) / (n_q * a.S), ls="-", color=NEUT, lw=1.2, zorder=4)
    axM.axhline(0, color="0.80", lw=0.5, zorder=0)
    axM.set_ylabel(r"$\Delta M / M_0$ (%)")
    # (c) chemical potential (the 2TM has none: mu_m = 0)
    axU.axhline(0, color=NEUT, ls=DASH_2TM, lw=0.7, zorder=1)
    axU.plot(obs.Time_ps, obs.mu_mag_meV, ls="-", color=MAG, lw=1.2, zorder=4)
    axU.set_ylabel(r"$\mu_{\mathrm{m}}$ (meV)")
    axU.set_xlabel(r"Time $t$ (ps)")
    for t in (axT, axM):
        plt.setp(t.get_xticklabels(), visible=False)
    for t in (axT, axM, axU):
        t.set_xlim(-0.05 * obs.Time_ps.max(), 1.05 * obs.Time_ps.max())      # room on both sides of the curves

    for t in (axT, axM, axU):
        for ln in t.lines:
            ln.set_linewidth(ln.get_linewidth() * a.lw_scale)

    # (d) energy vs mode temperature, stacked in time
    ns = len(sel_s)
    keep = Tm_s[sel_s[0]][1]
    xmax_m = float(Em[keep].max())
    xmax_p = float(max(Tp_s[i][0].max() for i in sel_s))
    allT = np.concatenate([Tm_s[i][0][Tm_s[i][1]] for i in sel_s] + ([np.concatenate([Tp_s[i][1] for i in sel_s])] if mid != "magnons" else []))
    lo, hi = np.nanpercentile(allT, [0.05, 99.95])
    pad = 0.06 * (hi - lo)
    ncol = 2 if mid == "side" else 1
    gm = gs[0, 1].subgridspec(ns, ncol, hspace=0.0, wspace=0.0)
    axE, axP = [], []
    for j in range(ns):
        axE.append(fig.add_subplot(gm[j, 0], sharex=axE[0] if axE else None, sharey=axE[0] if axE else None))
        if mid == "side":
            share_x = axE[0] if a.share_x else (axP[0] if axP else None)
            axP.append(fig.add_subplot(gm[j, 1], sharex=share_x, sharey=axE[0]))
    for j, i in enumerate(sel_s):
        x, y = Em[keep], Tm_s[i][0][keep]
        host = axE[j]
        pe, pT = Tp_s[i]
        if mid == "combined":
            host.scatter(x, y, s=0.6, alpha=(1.0 if j == ns - 1 else 0.16), color=MAG, linewidths=0, rasterized=True)
            host.scatter(pe, pT, s=0.6, alpha=0.16, color=PH, linewidths=0, rasterized=True)
            host.plot(*ref_mag(x, i), color=MAG, lw=0.7, ls=(0, (1, 1.6)), alpha=0.8, zorder=6)
        elif mid == "side":
            host.scatter(x, y, s=0.6, alpha=(1.0 if j == ns - 1 else 0.16), color=MAG, linewidths=0, rasterized=True)
            host.plot(*ref_mag(x, i), color=NEUT, lw=0.7, ls=(0, (1, 1.6)), alpha=0.8, zorder=6)
            axP[j].scatter(pe, pT, s=0.6, alpha=0.16, color=PH, linewidths=0, rasterized=True)
        else:
            host.scatter(x, y, s=0.6, alpha=(1.0 if j == ns - 1 else 0.16), color=MAG, linewidths=0, rasterized=True)
            host.plot(*ref_mag(x, i), color=NEUT, lw=0.7, ls=(0, (1, 1.6)), alpha=0.8, zorder=6)
        host.set_ylim(lo - pad, hi + pad)
        (axP[j] if mid == "side" else host).text(0.97, 0.5, tag(Zs, i), transform=(axP[j] if mid == "side" else host).transAxes, ha="right", va="center", fontsize=6.5)
        for ax_ in ([host] + ([axP[j]] if mid == "side" else [])):
            if j < ns - 1:
                ax_.tick_params(axis="x", which="both", bottom=False, top=False)
        if mid == "side":
            axP[j].tick_params(axis="y", labelleft=False, labelright=False, which="both", right=True)
    xm = xmax_m if mid != "magnons" or True else xmax_m
    axE[0].set_xlim(-0.05 * xm, 1.05 * xm)
    if mid == "side" and not a.share_x:
        axP[0].set_xlim(-0.05 * xmax_p, 1.05 * xmax_p)
    for ax_ in [axE[-1]] + ([axP[-1]] if mid == "side" else []):
        ax_.tick_params(axis="x", which="both", direction="out", top=False)
    axE[-1].set_xlabel("Magnon energy (meV)" if mid == "magnons" else ("Energy (meV)" if mid == "combined" else r"$E_{\mathrm{m}}$ (meV)"))
    if mid == "side":
        axP[-1].set_xlabel(r"$E_{\mathrm{p}}$ (meV)")
    axE[ns // 2].set_ylabel("Temperature (K)")
    if mid == "combined":
        axE[-1].legend(handles=[Line2D([0], [0], marker="o", ls="", ms=2.5, color=MAG, label="Magnons"), Line2D([0], [0], marker="o", ls="", ms=2.5, color=PH, label="Phonons")],
                      frameon=False, loc="center", bbox_to_anchor=(0.40, 0.80), ncol=2, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.2, labelspacing=0.2, fontsize=6.3)

    # (e) stacked magnon band, coloured by the mode temperature
    gr = gs[0, 2].subgridspec(1, 2, width_ratios=[1.0, 0.045], wspace=0.06)
    axB, cax = fig.add_subplot(gr[0, 0]), fig.add_subplot(gr[0, 1])
    Tall = np.concatenate([Tm_b[i] for i in sel_b])
    norm = Normalize(vmin=np.nanpercentile(Tall, 1), vmax=min(np.nanpercentile(Tall, 99.5), 1.08 * max(float(raw["T_mag_init"]), float(raw["T_phon_init"]))))
    nb = len(sel_b)
    step = (1.0 / a.band_fraction - 1.0) / max(1, nb - 1)
    lc_last = None
    for j in reversed(range(nb)):
        off = j * step
        pts = np.column_stack([path.xs, Edense / Emax + off])
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        Tseg = 0.5 * (Tm_b[sel_b[j]][:-1] + Tm_b[sel_b[j]][1:])
        ok = np.isfinite(Tseg)
        lc = LineCollection(segs[ok], cmap="coolwarm", norm=norm, linewidths=a.band_lw, zorder=3 + (nb - j))
        lc.set_array(Tseg[ok])
        axB.add_collection(lc); lc_last = lc
        axB.text(-0.012 * path.x0, off + float(Edense[0]) / Emax, tag(Zb, sel_b[j]), fontsize=6.0, va="center", ha="right", clip_on=False)
    axB.set_xlim(0, path.x0)
    axB.set_ylim(-0.03, 1.03 + (nb - 1) * step)
    axB.set_xticks([t for t, _ in path.ticks]); axB.set_xticklabels([n for _, n in path.ticks])
    for t, _ in path.ticks[1:-1]:
        axB.axvline(t, color="0.78", lw=0.5, zorder=0)
    axB.set_yticks([])
    cb = fig.colorbar(lc_last, cax=cax, orientation="vertical")
    cax.yaxis.set_ticks_position("right"); cax.yaxis.set_label_position("right")
    cb.set_label("Temperature (K)")

    if not a.no_letters:                                                   # panel letters, placed where the data leave room
        axT.text(0.08, 0.96, "(a)", transform=axT.transAxes, va="top", ha="left")
        axM.text(0.97, 0.55, "(b)", transform=axM.transAxes, va="top", ha="right")
        axU.text(0.97, 0.16, "(c)", transform=axU.transAxes, va="bottom", ha="right")
        axE[0].text(0.03, 0.4, "(d)", transform=axE[0].transAxes, va="center", ha="left")
        if mid == "side":
            axP[0].text(0.03, 0.4, "(e)", transform=axP[0].transAxes, va="center", ha="left")
        axB.text(0.03, 0.985, "(f)" if mid == "side" else "(e)", transform=axB.transAxes, va="top", ha="left")


    base = os.path.join(a.out, "dynamics_triple" + ("" if mid == "magnons" else "_" + mid))
    fig.savefig(base + ".pdf"); fig.savefig(base + ".png", dpi=600)
    plt.close(fig)
    print("wrote", base + ".png")


for mid in a.mid:
    build(mid)
