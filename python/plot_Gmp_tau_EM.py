"""
Single-column PRB figure: (a) G_mp(T) of bcc Fe and fcc Ni, (b) energy relaxation time tau_E = C_m C_p / [G_mp (C_m + C_p)] (Fe, Ni)
and magnetization relaxation time tau_M (Fe, Eq. tau_M, thermal-excess weight, relativistic rates only) on ONE time axis whose ticks
read in physical units (1 ps ... 1 us). Curves are labelled directly (colour = material, line style = quantity), no legend box.
Data, all from the same production runs (N = 40, sigma = 0.2 meV): Outputs/paper_JXC/Gmp_vs_T_FeNi.csv and remag_time_Fe.csv.
fcc Ni: no relativistic SLC in the SPR-KKR set -> tau_M infinite, not shown.
    python3 python/plot_Gmp_tau_EM.py --layout stack|side [--no_ref] [--out_dir Outputs/paper_JXC]
Writes Gmp_tau_EM_<layout>.{pdf,png}.
"""
import argparse, io, os, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P

ap = argparse.ArgumentParser()
ap.add_argument("--layout", choices=["stack", "side"], default="stack"); ap.add_argument("--no_ref", action="store_true")
ap.add_argument("--logx", action="store_true", help="log temperature axis (log-log figure)")
ap.add_argument("--lab", choices=["inline", "end", "legend"], default="inline", help="label style (side + logx)")
ap.add_argument("--markers", action="store_true", help="mark the computed temperatures (default: lines only)")
ap.add_argument("--out_dir", default="Outputs/paper_JXC")
a = ap.parse_args(); P.style()
FE, NI = "#1D4E89", "#C85A32"
G_BEAUREPAIRE = 0.31e17


def ladder(path="python/expGmp.py"):
    """spin-ladder G_mp digitized in python/expGmp.py (as in plot_Gmp_tau_stacked.py)"""
    raw = re.search(r'data_no_log\s*=\s*"""(.*?)"""', open(path).read(), re.S).group(1)
    Te, Ge = np.loadtxt(io.StringIO(raw.strip()), delimiter=",", unpack=True)
    x1, x2, y1, y2 = 50.0, 500.0, 0.02, 200.0
    return x1 * (x2 / x1) ** ((Te - x1) / (x2 - x1)), y1 * (y2 / y1) ** ((Ge - y1) / (y2 - y1)) * 1e15


tab = pd.read_csv("Outputs/paper_JXC/Gmp_vs_T_FeNi.csv")
fe, ni = (tab[tab.material == m].sort_values("T_K") for m in ("bccFe", "fccNi"))
tm = pd.read_csv("Outputs/paper_JXC/remag_time_Fe.csv").sort_values("T_K")
assert list(tm.T_K) == list(fe.T_K), "tau_M and G_mp temperature grids differ -> not the same runs"

side = a.layout == "side"
if side:
    fig, (axG, axT) = plt.subplots(1, 2, figsize=(3.375, 2.4), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, wspace=0.0)
    fs, ms = 6.3, 2.8
else:
    fig, (axG, axT) = plt.subplots(2, 1, sharex=True, figsize=(3.375, 3.6), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.02, hspace=0.0)
    fs, ms = 7.0, 3.5
pt = lambda c, mk, filled=True: dict(lw=1.2, color=c, zorder=4) if not a.markers else dict(marker=mk, ms=ms, color=c, mec=c if not filled else "w", mfc=c if filled else "w", mew=0.6 if filled else 0.8, lw=1.0, zorder=4)

# (a) G_mp
axG.plot(fe.T_K, fe.Gmp_W_m3K, "-", **pt(FE, "o")); axG.plot(ni.T_K, ni.Gmp_W_m3K, "-", **pt(NI, "s"))
if not a.no_ref:
    Tl, Gl = ladder()
    axG.plot(Tl, Gl, ls="none", marker="^", ms=ms, mfc="none", mec="0.45", mew=0.6, zorder=3)
    axG.axhline(G_BEAUREPAIRE, color="0.45", ls=":", lw=0.9, zorder=1)
axG.set_yscale("log"); axG.set_ylim(6e10, 3e17 if not side else 2e17)
axG.set_ylabel("Magnon-phonon coupling\n" + r"$G_\mathrm{mp}$ (W m$^{-3}$ K$^{-1}$)" if side else "Magnon-phonon coupling\n" + r"$G_\mathrm{mp}$ (W m$^{-3}$ K$^{-1}$)")
axG.yaxis.set_major_locator(mt.LogLocator(numticks=10, subs=(1.0,))); axG.yaxis.set_minor_formatter(mt.NullFormatter())
if side:
    axG.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"$10^{{{int(round(np.log10(v)))}}}$" if int(round(np.log10(v))) % 2 == 1 else ""))
L = dict(fontsize=fs, ha="center", va="center")
LX = {820: 550, 470: 330, 150: 80, 45: 28, 800: 550, 40: 28, 25: 28, 560: 200, 330: 260, 640: 300, 300: 170}
X = (lambda x: LX.get(x, x)) if a.logx else (lambda x: x)
# log-x: explicit (T, y) per label, all in free space
POS = {"bcc Fe": (820, 4e15), "fcc Ni": (200, 5e12), "Fe": (160, 9e13) if side else (800, 3e15), "Ni": (200, 5e12),
       r"Fe magnetization, $\tau_M$": (200, 2.6e-8), r"$\tau_M$ Fe": (150, 3e-8),
       r"Ni energy, $\tau_E$": (32, 5e-9), r"$\tau_E$ Ni": (32, 6e-9),
       r"Fe energy, $\tau_E$": (32, 4e-11), r"$\tau_E$ Fe": (32, 3e-11)}
_text = matplotlib.axes.Axes.text
def _t(self, x, y, txt, *args, **kw):
    if a.logx and side and a.lab != "inline" and txt in ("Fe", "Ni", "ladder", "Ni (Beaurepaire)", "Ni (Beaurepaire et al.)", r"Ca$_9$La$_5$Cu$_{24}$O$_{41}$", r"$\tau_M$ Fe", r"$\tau_E$ Ni", r"$\tau_E$ Fe"):
        return None
    if a.logx and txt in POS:
        x, y = POS[txt]
        if txt.startswith(("Fe m", r"$\tau_M")): kw["ha"] = "center"
    return _text(self, x, y, txt, *args, **kw)
matplotlib.axes.Axes.text = _t
if side or a.logx:
    axG.text(X(820), 6e15, "Fe", color=FE, **L); axG.text(X(470), 1.1e14, "Ni", color=NI, **L)
    if not a.no_ref:
        axG.text(31, 4.2e16, "Ni (Beaurepaire et al.)", color="0.4", **{**L, "fontsize": fs - 1.0, "va": "bottom", "ha": "left"})
        (axG.text(31, 1.0e16, r"Ca$_9$La$_5$Cu$_{24}$O$_{41}$", color="0.4", **{**L, "fontsize": fs - 1.0, "ha": "left"}) if side else axG.text(140, 2.2e15, r"Ca$_9$La$_5$Cu$_{24}$O$_{41}$", color="0.4", **{**L, "fontsize": fs - 1.0, "ha": "right"})) if a.logx else axG.text(X(45), 1.9e16, "ladder", color="0.4", **{**L, "fontsize": fs - 1.0, "ha": "left"})
else:
    axG.text(X(800), 8e15, "bcc Fe", color=FE, **L); axG.text(X(470), 1.2e14, "fcc Ni", color=NI, **L)
    if not a.no_ref:
        axG.text(X(40), G_BEAUREPAIRE * 1.3, "Ni, ultrafast expt. (Beaurepaire et al.)", color="0.4", **{**L, "fontsize": fs - 0.5, "ha": "left", "va": "bottom"})
        axG.text(X(25), 1.2e16, r"spin ladder", color="0.4", **{**L, "fontsize": fs - 0.5, "ha": "left"})

# (b) tau_E and tau_M on one physical time axis (seconds), ticks labelled in ps / ns / us
s = 1e-12
axT.plot(fe.T_K, fe.tau_ps * s, "-", **pt(FE, "o")); axT.plot(ni.T_K, ni.tau_ps * s, "-", **pt(NI, "s"))
axT.plot(tm.T_K, tm.tau_T_ps * s, "--", **pt(FE, "D", filled=False))
axT.set_yscale("log"); axT.set_ylim(3e-12, 2e-6)
names = {-12: "1 ps", -11: "10 ps", -10: "100 ps", -9: "1 ns", -8: "10 ns", -7: "100 ns", -6: "1 µs"}
axT.yaxis.set_major_locator(mt.FixedLocator([10.0 ** k for k in names]))
axT.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: names.get(int(round(np.log10(v))), "") if (not side or int(round(np.log10(v))) % 2 == 1) else ""))
axT.yaxis.set_minor_formatter(mt.NullFormatter())
if side:   # compact ticks: powers of ten in ns, unit in the axis label
    axT.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: (lambda k: f"$10^{{{k}}}$" if k % 2 == 0 else "")(int(round(np.log10(v * 1e9))))))
axT.set_ylabel("Relaxation time (ns)" if side else "Relaxation time")
if side or a.logx:
    axT.text(X(560), 1.6e-7, r"$\tau_M$ Fe", color=FE, **L)
    axT.text(X(330), 6e-10, r"$\tau_E$ Ni", color=NI, **{**L, "ha": "left"})
    axT.text(X(330), 1.4e-11, r"$\tau_E$ Fe", color=FE, **{**L, "ha": "left"})
else:
    axT.text(X(560), 1.7e-7, r"Fe magnetization, $\tau_M$", color=FE, **{**L, "ha": "left"})
    axT.text(X(300), 6e-10, r"Ni energy, $\tau_E$", color=NI, **{**L, "ha": "left"})
    axT.text(X(640), 3.6e-11, r"Fe energy, $\tau_E$", color=FE, **{**L, "ha": "left"})

for ax in (axG, axT):
    if a.logx:
        ax.set_xscale("log"); ax.set_xlim(25, 1150)
        ax.xaxis.set_major_locator(mt.FixedLocator([30, 100, 300, 1000])); ax.xaxis.set_major_formatter(mt.ScalarFormatter())
        ax.xaxis.set_minor_formatter(mt.NullFormatter())
    else:
        ax.set_xlim(0, 1050); ax.xaxis.set_major_locator(mt.MultipleLocator(500 if side else 200))
        ax.xaxis.set_minor_locator(mt.MultipleLocator(100))
if side:
    fig.supxlabel(r"Temperature $T$ (K)", fontsize=plt.rcParams["axes.labelsize"])
    for ax, l in ((axG, "(a)"), (axT, "(b)")):
        ax.set_title(l, loc="left", fontweight="bold", fontsize=8, pad=2)
else:
    axT.set_xlabel(r"Temperature $T$ (K)")
    axG.text(0.97, 0.04, "(a)", transform=axG.transAxes, fontweight="bold", ha="right")
    axT.text(0.03, 0.04, "(b)", transform=axT.transAxes, fontweight="bold")
    fig.align_ylabels((axG, axT))
if a.logx and side and a.lab == "end":
    for ax in (axG, axT): ax.set_xlim(25, 3400)
    E = dict(fontsize=fs, va="center", ha="left")
    _text(axG, 1080, fe.Gmp_W_m3K.iloc[-1], "Fe", color=FE, **E); _text(axG, 650, ni.Gmp_W_m3K.iloc[-1], "Ni", color=NI, **E)
    _text(axG, 30, 1.45e16, "ladder", color="0.4", **{**E, "fontsize": fs - 1})
    _text(axG, 30, G_BEAUREPAIRE * 1.35, "Ni (Beaurepaire)", color="0.4", **{**E, "fontsize": fs - 1, "va": "bottom"})
    _text(axT, 1080, tm.tau_T_ps.iloc[-1] * s, r"$\tau_M$ Fe", color=FE, **E)
    _text(axT, 650, ni.tau_ps.iloc[-1] * s * 1.6, r"$\tau_E$ Ni", color=NI, **E)
    _text(axT, 1080, fe.tau_ps.iloc[-1] * s, r"$\tau_E$ Fe", color=FE, **E)
if a.logx and side and a.lab == "legend":
    from matplotlib.lines import Line2D
    hG = [Line2D([], [], color=FE, lw=1.2), Line2D([], [], color=NI, lw=1.2), Line2D([], [], ls="none", marker="^", mfc="none", mec="0.45", ms=ms),
          Line2D([], [], color="0.45", ls=":", lw=0.9)]
    axG.legend(hG, ["Fe", "Ni", "spin ladder", "Ni (Beaurepaire)"], frameon=False, fontsize=fs - 1.3, loc="lower right", handlelength=1.1, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.1)
    hT = [Line2D([], [], color=FE, ls="--", lw=1.2), Line2D([], [], color=NI, lw=1.2), Line2D([], [], color=FE, lw=1.2)]
    axT.legend(hT, [r"$\tau_M$ Fe", r"$\tau_E$ Ni", r"$\tau_E$ Fe"], frameon=False, fontsize=fs - 0.5, loc="center left", bbox_to_anchor=(0.0, 0.62), handlelength=1.5)
P.save(fig, a.out_dir, f"Gmp_tau_EM_{a.layout}" + (f"_{a.lab}" if a.logx and side and a.lab != "inline" else "") + ("_markers" if a.markers else "") + ("_loglog" if a.logx else ""))
