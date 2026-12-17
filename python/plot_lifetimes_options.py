"""
Candidate publication layouts for the bare scattering rates of bcc Fe and fcc Ni (conserving magnon / phonon rates and the relativistic, magnon-number
non-conserving rates), to choose between. Every option is a separate PNG (+PDF) in --out_dir.

    python python/plot_lifetimes_options.py --conv Outputs/convergence_rel/conv_rel_sigma_20261117 --sigma 2 [--ymin 1e-9] [--out_dir Outputs/paper/lifetimes/options]

 A  baseline: all four sets as scatter, one axes per material (layout F of plot_lifetimes_rel.py)
 B  stacked: magnons (top) and phonons (bottom) separated, both channels in each panel
 C  medians: binned median curves with 16-84 % bands instead of point clouds
 D  ratio: distribution of gamma_rel / gamma_cons per mode (how much weaker is the non-conserving channel?)
 E  density: hexbin density of the conserving rates (no overplotting), relativistic points on top
 F  scatter + mean rates: Fe | Ni scatter and a third panel with the mean rate of every set (--no_bars: scatter panels only)
 G  medians + points: median curves (16-84 % bands) for the conserving rates, points for the sparse relativistic rates, median suppression factor in the panels
 H  like F, but magnons (top row) and phonons (bottom row) in separate panels, Fe | Ni columns, plus the bcc Fe four-magnon (magnon-magnon) RTA rates
    (--magmag csv from SpinPhony --magmag) in the Fe magnon panel and as an extra bar; the mm rates are plotted against their own run's magnon energies
"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors
import matplotlib.ticker as mt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_lifetimes_rel as L

CM = 1 / 2.54
MATS = ("bccFe", "fccNi")
SETS = [("magnon", "cons"), ("phonon", "cons"), ("magnon", "rel"), ("phonon", "rel")]
# palettes: (magnons conserving, phonons conserving, magnons relativistic, phonons relativistic, phonons three-phonon)
PALETTES = {
    "tab":     ("#d95f02", "#1f77b4", "#7b3294", "#1b9e55", "#8c564b"),      # the old colours
    "dusk":    ("#B8405E", "#2E4A7D", "#E3A72F", "#3E9C8F", "#8A5FA6"),      # raspberry / indigo / saffron / jade
    "earth":   ("#A2452F", "#3F6C8E", "#C9A227", "#6C8F5E", "#7E5F86"),      # brick / slate blue / mustard / sage
    "peacock": ("#7A2E5E", "#14778A", "#E58F4B", "#9BB23A", "#D6537A"),      # aubergine / peacock / apricot / olive
    "inkwash": ("#8C2F39", "#1B4965", "#D9A441", "#62B6CB", "#7B8C3E"),      # burgundy / petrol / ochre / sky
    # colour-vision-deficiency checked (6th entry: magnon-magnon). Within every panel set (magnons: mm / cons / rel, phonons: cons / phph / rel) the
    # smallest OKLab distance x100 under simulated protanopia / deuteranopia (Machado 2009) is >= 8 and >= 15 for normal vision:
    "brand":   ("#C85A32", "#1D4E89", "#E8B04A", "#56B4A9", "#B05FA0", "#2B2B2B"),   # the paper's magnon / phonon colours; min CVD dE 11.0
    "tol":     ("#EE6677", "#4477AA", "#CCBB44", "#228833", "#AA3377", "#444444"),   # Paul Tol 'bright'; min CVD dE 8.3
    "okabe":   ("#D55E00", "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#000000"),   # Okabe-Ito; min CVD dE 7.6 (needs 2nd encoding)
}
COL = {}


def set_palette(name):
    pm, pp, rm, rp = PALETTES[name][:4]
    COL.update({("magnon", "cons"): pm, ("phonon", "cons"): pp, ("magnon", "rel"): rm, ("phonon", "rel"): rp, ("phonon", "phph"): PALETTES[name][4],
                ("magnon", "mm"): PALETTES[name][5] if len(PALETTES[name]) > 5 else "#2B2B2B"})
    L.PCOL.update(magnon=pm, phonon=pp); L.RCOL.update(magnon=rm, phonon=rp)


set_palette("tab")
MARK = {"magnon": L.PART["magnon"][1], "phonon": L.PART["phonon"][1]}      # marker of every set; --dots: circles for all


def set_dots(on):
    MARK.update({"magnon": "o", "phonon": "o"} if on else {"magnon": L.PART["magnon"][1], "phonon": L.PART["phonon"][1]})

LAB = {("magnon", "mm"): "magnons, magnon-magnon", ("magnon", "cons"): "magnons, conserving", ("phonon", "cons"): "phonons, conserving", ("magnon", "rel"): "magnons, relativistic", ("phonon", "rel"): "phonons, relativistic", ("phonon", "phph"): "phonons, phonon-phonon"}

def logx(ax, minor=True):
    ax.set_xscale("log")
    if minor:
        ax.xaxis.set_minor_formatter(mt.FuncFormatter(lambda x, _: f"{x:g}" if (lambda m: abs(m - round(m)) < 1e-6 and round(m) in (2, 5))(x / 10 ** np.floor(np.log10(x))) else ""))
        ax.tick_params(axis="x", which="minor", labelsize=6)


def handles(sets=SETS, extra=()):
    return [plt.Line2D([], [], ls="", marker=MARK[p], color=COL[(p, c)], markersize=4.5, label=LAB[(p, c)]) for p, c in sets] + list(extra)


def top_legend(fig, hs, ncol):
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, frameon=False, fontsize=6.5, handletextpad=0.1, columnspacing=1.0)


def scatter_set(ax, df, p, c, a, s=None, alpha=None, z=2):
    """s: marker size (pt^2) of the conserving points (default --size); the relativistic points get --size_rel (default 2 x --size).
    Relativistic magnons: round dots (not triangles), --size_mrel (default 3 x --size) and --alpha_mrel, drawn on top."""
    k = L.keep(df, p, c)
    if k.any():
        al = alpha if alpha is not None else (a.alpha_rel if c == "rel" else a.alpha)
        s0 = a.size if s is None else s
        ss = s0 if c != "rel" else (a.size_rel if (a.size_rel is not None and s is None) else 2 * s0)
        mk = MARK[p]
        if p == "magnon" and c == "rel":
            mk = "o"; al = alpha if alpha is not None else a.alpha_mrel; ss = (a.size_mrel if (a.size_mrel is not None and s is None) else 3 * s0); z = max(z, 6)
        ax.scatter(df.E[k], df[c][k], marker=mk, s=ss, color=COL[(p, c)], alpha=al, linewidths=0, rasterized=True, zorder=z)
    return k


def save(fig, name, a):
    os.makedirs(a.out_dir, exist_ok=True)
    fig.savefig(os.path.join(a.out_dir, name + ".png"), bbox_inches="tight", dpi=300)
    fig.savefig(os.path.join(a.out_dir, name + ".pdf"), bbox_inches="tight")
    plt.close(fig); print(" ->", os.path.join(a.out_dir, name + ".png"))


def binned_stat(E, g, edges, min_n, stat):
    c, y, lo, hi = [], [], [], []
    for b0, b1 in zip(edges[:-1], edges[1:]):
        m = (E >= b0) & (E < b1)
        if m.sum() >= min_n:
            v = g[m]; c.append(np.sqrt(b0 * b1)); q = np.percentile(v, [16, 84]); lo.append(q[0]); hi.append(q[1])
            y.append(np.median(v) if stat == "median" else (v.mean() if stat == "mean" else float(np.exp(np.log(v).mean()))))
    return np.array(c), np.array(y), np.array(lo), np.array(hi)


CURVE_STYLES = ("outline", "dark", "black", "dashed", "dots", "casing")


def darken(col, f=0.55):
    r, g, b = matplotlib.colors.to_rgb(col)
    return (r * f, g * f, b * f)


def style_curve(ax, cc, y, col, ls, a, style=None):
    """--curve_style: how the curve is drawn so that it stays visible over (and does not cover) the points
       outline  set colour with a thin black casing (visible on white and on the clouds)
       dark     darkened set colour, thin, no casing
       black    thin black line
       dashed   thin black dashed line
       dots     small black-edged markers at the bin centres, hairline in between (covers almost nothing)
       casing   white core with a black casing (neutral colour, reads on every background)"""
    st = style or a.curve_style
    lw = a.curve_lw
    if st == "outline":
        ln, = ax.plot(cc, y, color=col, lw=lw, ls=ls, zorder=6); ln.set_path_effects([pe.Stroke(linewidth=lw + 1.0, foreground="black"), pe.Normal()])
    elif st == "dark":
        ax.plot(cc, y, color=darken(col), lw=lw, ls=ls, zorder=6)
    elif st == "black":
        ax.plot(cc, y, color="k", lw=lw, ls="-" if ls == "-" else (0, (1.2, 1.4)), zorder=6)
    elif st == "dashed":
        ax.plot(cc, y, color="k", lw=lw, ls=(0, (3.5, 2.0)) if ls == "-" else (0, (1.2, 1.6)), zorder=6)
    elif st == "dots":
        ax.plot(cc, y, color=darken(col, 0.7), lw=0.5, ls="-", zorder=5)
        ax.plot(cc, y, ls="", marker="o", ms=2.6 + 0.8 * lw, mfc=col, mec="k", mew=0.5, zorder=6)
    elif st == "casing":
        ln, = ax.plot(cc, y, color="white", lw=lw * 0.7, ls=ls, zorder=6); ln.set_path_effects([pe.Stroke(linewidth=lw * 0.7 + 1.4, foreground="k"), pe.Normal()])


def draw_curves(ax, df, a, style=None):
    """--curve median|mean|geomean: a curve through the points of every conserving set (--curve_rel: also the relativistic ones), drawn as --curve_style"""
    if a.curve == "none":
        return
    sets = [("phonon", "cons"), ("magnon", "cons")] + ([("phonon", "rel"), ("magnon", "rel")] if a.curve_rel else [])
    for p, c in sets:
        k = L.keep(df, p, c)
        if k.sum() < a.curve_min_n:
            continue
        E, g = df.E[k].to_numpy(), df[c][k].to_numpy()
        edges = np.geomspace(E.min(), E.max() * 1.001, a.curve_bins if c == "cons" else max(5, a.curve_bins // 3))
        cc, y, lo, hi = binned_stat(E, g, edges, a.curve_min_n if c == "cons" else max(3, a.curve_min_n // 2), a.curve)
        if len(cc) < 2:
            continue
        if a.curve_band:
            ax.fill_between(cc, lo, hi, color=COL[(p, c)], alpha=0.18, lw=0, zorder=4)
        style_curve(ax, cc, y, COL[(p, c)], "-" if c == "cons" else "--", a, style)


def curve_handle(a):
    if a.curve == "none":
        return []
    lab = {"median": "median", "mean": "mean", "geomean": "geom. mean"}[a.curve] + (", 16-84 %" if a.curve_band else "")
    if a.curve_style in ("dashed",):
        return [plt.Line2D([], [], color="k", lw=a.curve_lw, ls=(0, (3.5, 2.0)), label=lab)]
    if a.curve_style == "dots":
        return [plt.Line2D([], [], color="k", lw=0.5, marker="o", ms=3, mfc="0.7", mec="k", label=lab)]
    return [plt.Line2D([], [], color="k" if a.curve_style in ("black", "casing", "outline") else "0.3", lw=a.curve_lw, label=lab)]


def optA(data, a):
    fig, axs = plt.subplots(1, 2, figsize=(10 * CM, 6.4 * CM), sharex=True, sharey=True)
    for i, (ax, m) in enumerate(zip(axs, MATS)):
        for p, c in (("phonon", "cons"), ("magnon", "cons")) + (() if a.no_phph else (("phonon", "phph"),)) + (("phonon", "rel"), ("magnon", "rel")):      # drawing order: relativistic magnons last (on top)
            scatter_set(ax, data[m], p, c, a, z=2 + (c == "rel") + (p == "magnon" and c == "rel"))
        draw_curves(ax, data[m], a)
        ax.set_yscale("log"); logx(ax); ax.set_ylim(a.ymin, a.ymax); ax.set_xlim(L.E_MIN, 600)
        ax.text(0.04, 0.95, f"({'ab'[i]}) {L.NAME[m]}", transform=ax.transAxes, va="top"); ax.set_xlabel("Energy (meV)")
    axs[0].set_ylabel(r"Scattering rate $\gamma$ (ps$^{-1}$)"); top_legend(fig, handles(extra=curve_handle(a)), 2)
    fig.tight_layout(); save(fig, "optA_baseline", a)


def optB(data, a):
    fig, axs = plt.subplots(2, 2, figsize=(10 * CM, 8 * CM), sharex=True, sharey="row")
    for j, m in enumerate(MATS):
        for r, p in enumerate(("magnon", "phonon")):
            ax = axs[r, j]
            for c in ("cons", "rel"):
                scatter_set(ax, data[m], p, c, a, s=1.4, alpha=0.08 if c == "cons" else 0.5)
            ax.set_yscale("log"); ax.set_ylim(a.ymin, 5e2 if p == "magnon" else 1.0); logx(ax); ax.set_xlim(L.E_MIN, 600)
            ax.text(0.04, 0.95, f"({'abcd'[2 * r + j]}) {L.NAME[m]} {L.PART[p][0]}", transform=ax.transAxes, va="top", fontsize=7)
            ax.grid(True, which="major", ls=":", alpha=0.35)
    for ax in axs[1]:
        ax.set_xlabel("Energy (meV)")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$\gamma$ (ps$^{-1}$)")
    top_legend(fig, [plt.Line2D([], [], ls="", marker="o", color="0.35", markersize=4, label="conserving"),
                     plt.Line2D([], [], ls="", marker="o", color=L.RCOL["phonon"], markersize=4, label="relativistic (phonons)"),
                     plt.Line2D([], [], ls="", marker="^", color=L.RCOL["magnon"], markersize=4, label="relativistic (magnons)")], 3)
    fig.tight_layout(); save(fig, "optB_stacked", a)


def binned(E, g, edges, min_n):
    c, lo, md, hi = [], [], [], []
    for b0, b1 in zip(edges[:-1], edges[1:]):
        m = (E >= b0) & (E < b1)
        if m.sum() >= min_n:
            c.append(np.sqrt(b0 * b1)); q = np.percentile(g[m], [16, 50, 84]); lo.append(q[0]); md.append(q[1]); hi.append(q[2])
    return np.array(c), np.array(lo), np.array(md), np.array(hi)


def optC(data, a):
    fig, axs = plt.subplots(1, 2, figsize=(10 * CM, 6.4 * CM), sharex=True, sharey=True)
    for i, (ax, m) in enumerate(zip(axs, MATS)):
        df = data[m]
        for p, c in (("phonon", "cons"), ("magnon", "cons"), ("phonon", "rel"), ("magnon", "rel")):
            k = L.keep(df, p, c)
            if k.sum() < 8:
                continue
            E, g = df.E[k].to_numpy(), df[c][k].to_numpy()
            edges = np.geomspace(E.min(), E.max() * 1.001, 22 if c == "cons" else 9)
            cc, lo, md, hi = binned(E, g, edges, 8 if c == "cons" else 5)
            if len(cc) < 2:
                continue
            ax.fill_between(cc, lo, hi, color=COL[(p, c)], alpha=0.22, lw=0)
            ax.plot(cc, md, color=COL[(p, c)], lw=1.4, ls="-" if c == "cons" else "--", marker=None)
        ax.set_yscale("log"); logx(ax); ax.set_ylim(a.ymin, a.ymax); ax.set_xlim(L.E_MIN, 600)
        ax.text(0.04, 0.95, f"({'ab'[i]}) {L.NAME[m]}", transform=ax.transAxes, va="top"); ax.set_xlabel("Energy (meV)")
        ax.grid(True, which="major", ls=":", alpha=0.35)
    axs[0].set_ylabel(r"Scattering rate $\gamma$ (ps$^{-1}$)")
    hs = [plt.Line2D([], [], color=COL[(p, c)], lw=1.4, ls="-" if c == "cons" else "--", label=LAB[(p, c)]) for p, c in SETS]
    top_legend(fig, hs, 2)
    fig.text(0.5, -0.02, "curves: median in energy bins, bands: 16-84 % of the modes (relativistic: only modes with a non-zero rate)", ha="center", fontsize=6, color="0.3")
    fig.tight_layout(); save(fig, "optC_medians", a)


def optD(data, a):
    fig, ax = plt.subplots(figsize=(8.6 * CM, 6.2 * CM))
    bins = np.linspace(-14, 0, 57)
    for m, ls in zip(MATS, ("-", "--")):
        for p in ("phonon", "magnon"):
            df = data[m]; k = (df.particle == p) & (df.E > L.E_MIN) & (df["rel"] > 0) & (df["cons"] > 0)
            if k.sum() < 5:
                continue
            r = np.log10(df["rel"][k] / df["cons"][k])
            ax.hist(r, bins=bins, weights=np.ones(len(r)) / len(r), histtype="step", color=L.RCOL[p], ls=ls, lw=1.3)
            ax.axvline(np.median(r), color=L.RCOL[p], ls=ls, lw=0.6, alpha=0.7)
            print(f"   ratio {L.NAME[m]} {p}: median log10(rel/cons) = {np.median(r):.1f}  (n = {len(r)})")
    ax.set_xlabel(r"$\log_{10}\,(\gamma_{\mathrm{rel}} / \gamma_{\mathrm{cons}})$ per mode"); ax.set_ylabel("fraction of modes with $\\gamma_{\\mathrm{rel}} > 0$")
    hs = [plt.Line2D([], [], color=L.RCOL[p], ls=ls, lw=1.3, label=f"{L.NAME[m]}, {L.PART[p][0]}") for m, ls in zip(MATS, ("-", "--")) for p in ("phonon", "magnon")]
    ax.legend(handles=hs, frameon=False, fontsize=6.5, loc="upper left")
    ax.set_xlim(-14, 0); ax.grid(True, ls=":", alpha=0.35)
    fig.tight_layout(); save(fig, "optD_ratio", a)


def optE(data, a):
    fig, axs = plt.subplots(1, 2, figsize=(10 * CM, 6.4 * CM), sharex=True, sharey=True)
    for i, (ax, m) in enumerate(zip(axs, MATS)):
        df = data[m]
        for p, cmap in (("phonon", "Blues"), ("magnon", "Oranges")):
            k = L.keep(df, p, "cons")
            ax.hexbin(df.E[k], df["cons"][k], xscale="log", yscale="log", gridsize=70, bins="log", mincnt=1, cmap=cmap, linewidths=0, vmin=0.5, zorder=2, rasterized=True)
        for p in ("phonon", "magnon"):
            k = L.keep(df, p, "rel")
            ax.scatter(df.E[k], df["rel"][k], marker=MARK[p], s=2.2, color=L.RCOL[p], alpha=0.6, linewidths=0, zorder=3, rasterized=True)
        ax.set_yscale("log"); logx(ax); ax.set_ylim(a.ymin, a.ymax); ax.set_xlim(L.E_MIN, 600)
        ax.text(0.04, 0.95, f"({'ab'[i]}) {L.NAME[m]}", transform=ax.transAxes, va="top"); ax.set_xlabel("Energy (meV)")
    axs[0].set_ylabel(r"Scattering rate $\gamma$ (ps$^{-1}$)")
    hs = [plt.Line2D([], [], ls="", marker="h", color=L.PCOL["phonon"], markersize=5, label="phonons, conserving (density)"),
          plt.Line2D([], [], ls="", marker="h", color=L.PCOL["magnon"], markersize=5, label="magnons, conserving (density)"),
          plt.Line2D([], [], ls="", marker="o", color=L.RCOL["phonon"], markersize=3.5, label="phonons, relativistic"),
          plt.Line2D([], [], ls="", marker="^", color=L.RCOL["magnon"], markersize=3.5, label="magnons, relativistic")]
    top_legend(fig, hs, 2); fig.tight_layout(); save(fig, "optE_density", a)


def means(df):
    out = {}
    for p, c in SETS + [("phonon", "phph")]:
        allm = (df.particle == p) & (df.E > L.E_MIN)
        out[(p, c)] = float(df[c][allm].mean()) if (c != "phph" or (df[c][allm] > 0).any()) else float("nan")      # nan: run without phonon-phonon rates (phph = 0)
    return out


def optF(data, a):
    """F: Fe | Ni scatter (a, b) with the four-set legend inside panel (b), and bars of the mean rate of every set in (c), Fe solid / Ni hatched"""
    bars = not a.no_bars
    sets_F = SETS + ([("phonon", "phph")] if not a.no_phph else [])
    bfs = a.bar_fontsize if a.bar_fontsize is not None else a.fontsize
    fig = plt.figure(figsize=((a.fig_w or (17 if bars else 10.5)) * CM, a.fig_h * CM))
    below = bars and a.bars_below
    if below:
        gs = fig.add_gridspec(2, 2, height_ratios=[2.0, 1.15], wspace=0.08, hspace=0.38)
    else:
        gs = fig.add_gridspec(1, 3 if bars else 2, width_ratios=[1, 1, 0.95] if bars else [1, 1], wspace=0.08)
    axs = [fig.add_subplot(gs[0, 0] if below else gs[0])]; axs.append(fig.add_subplot(gs[0, 1] if below else gs[1], sharex=axs[0], sharey=axs[0]))
    axb = (fig.add_subplot(gs[1, :]) if below else fig.add_subplot(gs[2])) if bars else None
    for i, (ax, m) in enumerate(zip(axs, MATS)):
        for p, c in (("phonon", "cons"), ("magnon", "cons")) + (() if a.no_phph else (("phonon", "phph"),)) + (("phonon", "rel"), ("magnon", "rel")):      # drawing order: relativistic magnons last (on top)
            scatter_set(ax, data[m], p, c, a, z=2 + (c == "rel") + (p == "magnon" and c == "rel"))
        draw_curves(ax, data[m], a)
        ax.set_yscale("log"); ax.set_xscale("log"); ax.set_ylim(a.ymin, a.ymax); ax.set_xlim(L.E_MIN, 600)
        ax.text(0.04, 0.95, f"({'ab'[i]}) {L.NAME[m]}", transform=ax.transAxes, va="top"); ax.set_xlabel("Energy (meV)")
        if i:
            plt.setp(ax.get_yticklabels(), visible=False)
    axs[0].set_ylabel(r"Scattering rate $\gamma$ (ps$^{-1}$)")
    if not a.no_legend and not below:      # with the bars underneath, their labels already define the colours
        axs[1].legend(handles=handles(sets_F, extra=curve_handle(a)), loc="lower right", ncol=1, frameon=False, fontsize=a.fontsize - 1.5, handletextpad=0.2, labelspacing=0.3, borderaxespad=0.3)
    if bars:
        SF = sets_F; nS = len(SF)
        sp = 1.25 if below else 1.0; yy = np.arange(nS)[::-1] * sp; h = 0.58 if below else 0.36; base = 1e-13
        for m, dy, hatch in zip(MATS, (+h / 2, -h / 2), (None, "////")):
            mu = means(data[m])
            for y, st in zip(yy, SF):
                v = mu[st]
                if not np.isfinite(v):
                    continue
                if hatch is None:
                    axb.barh(y + dy, v - base, left=base, height=h, color=COL[st], edgecolor=COL[st], lw=0.6, zorder=3)
                else:
                    axb.barh(y + dy, v - base, left=base, height=h, facecolor="white", edgecolor=COL[st], hatch=hatch, lw=0.6, zorder=3)
        axb.set_xscale("log"); axb.set_xlim(base, 3e4 if below else 3e2)
        axb.set_xticks([1e-12, 1e-8, 1e-4, 1]); axb.xaxis.set_minor_locator(mt.LogLocator(base=10, subs=(1.0,), numticks=20)); axb.xaxis.set_minor_formatter(mt.NullFormatter())
        lm = a.bar_labels if below else "side"
        if lm == "side":
            axb.set_yticks(yy); axb.set_yticklabels([LAB[st].replace(", ", " " if below else "\n") for st in SF], fontsize=bfs); axb.set_ylim(-0.6, nS + 0.35)
        else:
            axb.set_yticks([]); axb.set_ylim(-0.6, (nS - 1) * sp + 0.65)
            mus = {m: means(data[m]) for m in MATS}
            for y, st in zip(yy, SF):
                txt = LAB[st].replace(", ", " "); vmax = max(mus[m][st] for m in MATS)
                if lm == "above":
                    axb.text(base * 3, y + 0.46, txt, ha="left", va="bottom", fontsize=bfs, color="k")
                elif lm == "end":
                    if vmax > 1e-1:
                        axb.text(vmax / 3, y + h / 2, txt, ha="right", va="center", fontsize=bfs, color="white", zorder=5)
                    else:
                        axb.text(vmax * 4, y, txt, ha="left", va="center", fontsize=bfs, color="k", zorder=5)
                elif lm == "bar":
                    axb.text(base * 1.5, y + h / 2, txt, ha="left", va="center", fontsize=bfs - 2.0, color="white", zorder=5)
                elif lm == "inside":
                    axb.text(base * 3, y, txt, ha="left", va="center", fontsize=bfs, color="k", bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.0), zorder=5)
            if lm == "above":
                axb.set_ylim(-0.6, nS + 0.1)
        axb.set_xlabel(r"Mean rate $\langle\gamma\rangle$ (ps$^{-1}$)"); axb.grid(True, axis="x", which="major", ls=":", alpha=0.35)
        axb.text(0.0, 1.02, "(c)", transform=axb.transAxes, va="bottom") if (lm in ("end", "bar") or below) else axb.text(0.04, 0.95, "(c)", transform=axb.transAxes, va="top")
        if not below:
            axb.yaxis.tick_right(); axb.yaxis.set_label_position("right")
        axb.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor="0.45", edgecolor="0.45", label="Fe"), plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="0.3", hatch="////", label="Ni")],
                   loc="lower right" if below else "upper right", ncol=2, frameon=False, fontsize=bfs, handlelength=1.2, handleheight=0.9, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.25)
    if below:
        fig.subplots_adjust(left=0.2 if a.bar_labels == 'side' else 0.1, right=0.98, top=0.97, bottom=0.09)
    elif bars:
        fig.subplots_adjust(left=0.07, right=0.88, top=0.97, bottom=0.2)
    else:
        fig.subplots_adjust(left=0.105, right=0.98, top=0.97, bottom=0.2)
    save(fig, ("optF_scatter_plus_means" if bars else "optF_scatter_only") + ("_below" + ("" if a.bar_labels == "side" else "_" + a.bar_labels) if below else "") + ("_nolegend" if a.no_legend else ""), a)


def load_magmag(path, a):
    """four-magnon RTA rates (SpinPhony --magmag): checks that T and mesh match the magnon-phonon runs; returns DataFrame particle, E, mm"""
    import re, pandas as pd
    head = open(path).readline()
    T = float(re.search(r"T = ([0-9.]+) K", head).group(1)); N = [int(x) for x in re.findall(r"int32\((\d+)\)", head)]
    Nm = a.mm_N or a.N      # --mm_N: four-magnon rates from another mesh than the magnon-phonon runs (deliberate mix)
    assert abs(T - a.T) < 1e-6 and N == [Nm] * 3, f"magmag file {path}: T = {T}, mesh {N} do not match --T {a.T}, --N {Nm}"
    d = pd.read_csv(path, comment="#")
    df = pd.DataFrame({"particle": "magnon", "E": d.energy_meV.to_numpy(float), "mm": d["gamma_mm_ps-1"].to_numpy(float)})
    print(f"magmag: {path} ({head.strip()[2:]}), {len(df)} modes, mean over E > {L.E_MIN} meV = {df.mm[df.E > L.E_MIN].mean():.4g} ps^-1")
    return df


H_RUNS = {"bccFe": "Outputs/convergence_rel/conv_rel_sigma_20261117/bccFe_N40_s2",               # Fe, sigma 2 meV (as the original figure: denser relativistic cloud), with phonon-phonon
          "fccNi": "Outputs/convergence_rel/Tscan_rel_JXC_20261207/fccNi_JXC_N40_s0.2_T300K"}      # new Ni: SPR-KKR Jij + SLC (iso + DMI), convention A


def load_H(a):
    """option H data: one run per material (--fe_run / --ni_run), all at the same T, N and smearing (checked)"""
    data, par = {}, {}
    for m, d in (("bccFe", a.fe_run), ("fccNi", a.ni_run)):
        p = L.read_params(os.path.join(d, "params.txt")); par[m] = p
        assert int(float(p["N"])) == a.N and abs(float(p.get("T", p.get("T_mag"))) - a.T) < 1e-6, f"{d}: N / T do not match --N {a.N} --T {a.T}"
        data[m], _ = L.load(d); data[m].attrs["mat"] = m
        if m == "bccFe" and a.fe_phph_run:      # three-phonon rates from another run (other mesh): appended as extra phonon modes with cons = rel = 0
            pp = L.read_params(os.path.join(a.fe_phph_run, "params.txt"))
            assert abs(float(pp.get("T", pp.get("T_mag"))) - a.T) < 1e-6, f"{a.fe_phph_run}: T does not match --T {a.T}"
            x, _ = L.load(a.fe_phph_run); x = x[(x.particle == "phonon") & (x.phph > 0)].assign(cons=0.0, rel=0.0)
            data[m] = pd.concat([data[m].assign(phph=0.0), x], ignore_index=True); data[m].attrs["mat"] = m
            print(f"H: bccFe three-phonon rates <- {a.fe_phph_run} (N {pp['N']}, smearing {pp['smearing']} meV, git {pp.get('git_commit')}), {len(x)} modes")
        print(f"H: {m} <- {d} (material {p['material']}, smearing {p['smearing']} meV, git {p.get('git_commit')})")
    if par["bccFe"]["smearing"] != par["fccNi"]["smearing"]:
        print(f"H: NOTE different smearing, Fe {par['bccFe']['smearing']} meV / Ni {par['fccNi']['smearing']} meV (each material from one run)")
    return data


def mm_rows(a, mm):
    mag = (([("magnon", "mm")] if mm is not None else []) + [("magnon", "cons"), ("magnon", "rel")])
    pho = [("phonon", "cons")] + ([] if a.no_phph else [("phonon", "phph")]) + [("phonon", "rel")]
    return {"magnon": mag, "phonon": pho}


# channel names of option H (--H_labels): channel = what scatters the mode; process = the interaction behind it
H_LAB = {"channel": {("magnon", "mm"): "four-magnon", ("magnon", "cons"): "conserving", ("magnon", "rel"): "relativistic",
                     ("phonon", "cons"): "conserving", ("phonon", "phph"): "three-phonon", ("phonon", "rel"): "relativistic"},
         "process": {("magnon", "mm"): "four-magnon", ("magnon", "cons"): "magnon-phonon, exchange", ("magnon", "rel"): "magnon-phonon, relativistic",
                     ("phonon", "cons"): "magnon-phonon, exchange", ("phonon", "phph"): "three-phonon", ("phonon", "rel"): "magnon-phonon, relativistic"},
         "number": {("magnon", "mm"): "four-magnon", ("magnon", "cons"): r"magnon-phonon, $\Delta N_\mathrm{m}=0$", ("magnon", "rel"): r"magnon-phonon, $\Delta N_\mathrm{m}\neq0$",
                    ("phonon", "cons"): r"magnon-phonon, $\Delta N_\mathrm{m}=0$", ("phonon", "phph"): "three-phonon", ("phonon", "rel"): r"magnon-phonon, $\Delta N_\mathrm{m}\neq0$"}}


def hlab(st, a, bar=False):
    t = H_LAB[a.H_labels][st]
    if not bar:
        return t
    return ("magnons: " if st[0] == "magnon" else "phonons: ") + t.replace("magnon-phonon", "mag-ph")   # short form in the bottom panel


HM = list(MATS)      # materials shown in option H (--H_only)


def sort_rows(data, mm, rows):
    """channels of each particle type ordered by their mean rate, largest first (larger of the Fe / Ni means)"""
    def key(st):
        p, c = st
        if c == "mm":
            return float(mm.mm[mm.E > L.E_MIN].mean()) if mm is not None else 0.0
        v = [means(data[m])[st] for m in HM]
        return max([x for x in v if np.isfinite(x)] or [0.0])
    return {p: sorted(rows[p], key=key, reverse=True) for p in rows}


def sort_all(data, mm, rows):
    """bottom-panel order: magnons then phonons, each sorted (two materials); one material: every channel sorted by its mean rate, largest first"""
    if len(HM) > 1:
        return rows["magnon"] + rows["phonon"]
    m = HM[0]; mu = means(data[m])
    if mm is not None:
        mu[("magnon", "mm")] = float(mm.mm[mm.E > L.E_MIN].mean())
    return sorted([st for st in rows["magnon"] + rows["phonon"] if np.isfinite(mu.get(st, np.nan))], key=lambda st: mu[st], reverse=True)


def H_mean_bars(axb, data, mm, rows, a):
    """mean rate of every set, Fe solid / Ni hatched; label in white inside the solid Fe bar, left aligned; Ni without any non-zero rate: '0' marker"""
    rows = sort_rows(data, mm, rows); SF = sort_all(data, mm, rows); nS = len(SF); labels = []
    sp = a.H_row_sp; yy = np.arange(nS)[::-1] * sp; h = 0.58; base = 1e-13
    fs = (a.bar_fontsize or a.fontsize) - 1.5
    for m, dy, hatch in zip(HM, (+h / 2, -h / 2) if len(HM) > 1 else (0.0,), (None, "////")):
        mu = means(data[m])
        mu[("magnon", "mm")] = float(mm.mm[mm.E > L.E_MIN].mean()) if (mm is not None and m == "bccFe") else float("nan")
        for y, st in zip(yy, SF):
            v = mu[st]
            if not np.isfinite(v):
                continue
            if v <= base:      # zero (e.g. Ni relativistic with the new SLC): no bar
                continue
            if hatch is None:
                axb.barh(y + dy, v - base, left=base, height=h, color=COL[st], edgecolor=COL[st], lw=0.6, zorder=3)
                lum = np.dot(matplotlib.colors.to_rgb(COL[st]), (0.2126, 0.7152, 0.0722))      # light bar (e.g. ochre, light teal): dark text for contrast
                t = axb.text(base * 1.6, y + dy, hlab(st, a, bar=True), ha="left", va="center", fontsize=fs, color="white" if lum < 0.55 else "0.1", zorder=5, fontweight="bold")
                labels.append((t, v))
            else:
                axb.barh(y + dy, v - base, left=base, height=h, facecolor="white", edgecolor=COL[st], hatch=hatch, lw=0.6, zorder=3)
    axb.set_xscale("log"); axb.set_xlim(base, 3e2)
    r = axb.figure.canvas.get_renderer()
    for t, v in labels:      # label longer than its bar: put it right after the bar end, in dark text (never half on the bar, half on white)
        if t.get_window_extent(r).x1 > axb.transData.transform((v, 0))[0] - 3:
            t.set_x(v * 2.0); t.set_color("0.1")
    axb.set_xticks([1e-12, 1e-8, 1e-4, 1]); axb.xaxis.set_minor_locator(mt.LogLocator(base=10, subs=(1.0,), numticks=20)); axb.xaxis.set_minor_formatter(mt.NullFormatter())
    axb.set_yticks([]); axb.set_ylim(-0.85, (nS - 1) * sp + 0.85)
    axb.set_xlabel(r"Mean rate $\langle\gamma\rangle$ (ps$^{-1}$)"); axb.grid(True, axis="x", which="major", ls=":", alpha=0.35, zorder=0)
    if len(HM) > 1:
        axb.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor="0.45", edgecolor="0.45", label="bcc Fe"), plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="0.3", hatch="////", label="fcc Ni")],
                   loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=(a.bar_fontsize or a.fontsize) - 1.5, handlelength=1.4, handleheight=0.8,
                   handletextpad=0.7, columnspacing=1.5, borderaxespad=0.1)


def H_dist(axb, data, mm, rows, a):
    """distribution of every set over the BZ: thick bar 16-84 %, thin line 2.5-97.5 %, white tick median, black dot mean; Fe filled, Ni open.
    Shows that the sets differ by orders of magnitude AND how wide each one is (the mean alone hides the spread)."""
    rows = sort_rows(data, mm, rows); SF = sort_all(data, mm, rows); nS = len(SF); sp = a.H_row_sp; yy = np.arange(nS)[::-1] * sp; d = 0.24
    fs = (a.bar_fontsize or a.fontsize) - 1.5; rng = {}
    for m, dy in zip(HM, (+d, -d) if len(HM) > 1 else (0.0,)):
        df = data[m]
        for y, st in zip(yy, SF):
            p, c = st
            if c == "mm":
                if mm is None or m != "bccFe":
                    continue
                g = mm.mm[(mm.E > L.E_MIN) & (mm.mm > 0)].to_numpy()
            else:
                g = df[c][(df.particle == p) & (df.E > L.E_MIN) & (df[c] > 0)].to_numpy()
            if len(g) < 5:
                continue
            col = COL[st]; filled = m == "bccFe"
            if a.dist_style == "simple":      # one range (5-95 % of modes) + the mean
                q = np.percentile(g, [5, 95]); lo, hi = rng.get(st, (np.inf, 0.0)); rng[st] = (min(lo, q[0]), max(hi, q[1]))
                axb.plot([q[0], q[1]], [y + dy] * 2, color=col if filled else "white", lw=4.0, solid_capstyle="butt", zorder=4,
                         path_effects=None if filled else [pe.Stroke(linewidth=5.4, foreground=col), pe.Normal()])
                axb.plot([g.mean()], [y + dy], marker="o", ms=4.2, mfc="k", mec="white", mew=0.7, zorder=6)
                continue
            q = np.percentile(g, [2.5, 16, 50, 84, 97.5])
            axb.plot([q[0], q[4]], [y + dy] * 2, color=col, lw=0.9, solid_capstyle="butt", zorder=3)
            axb.plot([q[1], q[3]], [y + dy] * 2, color=col if filled else "white", lw=5.0, solid_capstyle="butt", zorder=4,
                     path_effects=None if filled else [pe.Stroke(linewidth=6.4, foreground=col), pe.Normal()])
            axb.plot([q[2]], [y + dy], marker="|", ms=6, mew=1.4, color="white" if filled else col, zorder=5)
            axb.plot([g.mean()], [y + dy], marker="o", ms=2.6, color="k", zorder=6, mew=0)
        for y, st in zip(yy, SF):
            if m == HM[0] and a.dist_style == "full":
                axb.text(1.02, y, hlab(st, a, bar=len(HM) == 1), transform=axb.get_yaxis_transform(), ha="left", va="center", fontsize=fs, color="k")
    if a.dist_style == "simple":      # labels inside the panel, next to their strip; placed by place_strip_labels once the layout is final
        axb._strip_labels = [(y, *rng[st], hlab(st, a, bar=len(HM) == 1), fs) for y, st in zip(yy, SF) if st in rng]
    nm = len(rows["magnon"]); ysep = 0.5 * (yy[nm - 1] + yy[nm])
    if len(HM) > 1:      # grouped by particle type (one material: all channels sorted by rate, no groups)
        axb.axhline(ysep, color="0.8", lw=0.5, zorder=1)
        axb.text(-0.015, 0.5 * (yy[0] + yy[nm - 1]), "magnons", transform=axb.get_yaxis_transform(), rotation=90, ha="right", va="center", fontsize=fs + 0.5)
        axb.text(-0.015, 0.5 * (yy[nm] + yy[-1]), "phonons", transform=axb.get_yaxis_transform(), rotation=90, ha="right", va="center", fontsize=fs + 0.5)
    axb.set_xscale("log"); axb.set_xlim(1e-12, 3e2); axb.set_yticks([]); axb.set_ylim(yy[-1] - 0.7, yy[0] + 0.7)
    axb.set_xticks([1e-12, 1e-9, 1e-6, 1e-3, 1]); axb.xaxis.set_minor_locator(mt.LogLocator(base=10, subs=(1.0,), numticks=20)); axb.xaxis.set_minor_formatter(mt.NullFormatter())
    axb.set_xlabel(r"Scattering rate $\gamma$ (ps$^{-1}$)"); axb.grid(True, axis="x", which="major", ls=":", alpha=0.35, zorder=0)
    axb.legend(handles=[plt.Line2D([], [], color="0.35", lw=5, label="bcc Fe"), plt.Line2D([], [], color="0.35", lw=5, label="fcc Ni", path_effects=[pe.Stroke(linewidth=6.4, foreground="0.35"), pe.Normal()]),
                        plt.Line2D([], [], ls="", marker="o", ms=2.6, color="k", label="mean")],
               loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, frameon=False, fontsize=fs, handlelength=1.4, borderaxespad=0.1, columnspacing=1.2, handletextpad=0.6)
    axb.get_legend().legend_handles[1].set_color("white")
    if len(HM) == 1 and a.dist_style == "full":      # one material: only the mean marker needs a key
        axb.legend(handles=[plt.Line2D([], [], ls="", marker="o", ms=2.6, color="k", label="mean")], loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=fs, borderaxespad=0.1)
    if a.dist_style == "simple":       # key: range + mean (+ open = fcc Ni when both materials are shown)
        hs = [plt.Line2D([], [], color="0.35", lw=4, label="5–95 % of modes"), plt.Line2D([], [], ls="", marker="o", ms=4.2, mfc="k", mec="white", mew=0.7, label="mean")]
        if len(HM) > 1:
            hs = [plt.Line2D([], [], color="0.35", lw=4, label="bcc Fe"), plt.Line2D([], [], color="white", lw=4, label="fcc Ni", path_effects=[pe.Stroke(linewidth=5.4, foreground="0.35"), pe.Normal()]), hs[1]]   # range defined in the caption
        axb.legend(handles=hs, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(hs), frameon=False, fontsize=fs, handlelength=1.4, borderaxespad=0.1, columnspacing=1.2, handletextpad=0.6)


def place_strip_labels(axb):
    """strip labels inside the panel, all left-aligned right after their strip; the x axis is extended to the right until every label fits"""
    labs = getattr(axb, "_strip_labels", [])
    if not labs:
        return
    r = axb.figure.canvas.get_renderer(); gap = 10 ** 0.15
    ts = [axb.text(hi * gap, y, txt, ha="left", va="center", fontsize=fs, color="0.1", zorder=7) for y, lo, hi, txt, fs in labs]
    for _ in range(8):      # widening the log axis shrinks a decade, so iterate to the fixed point
        bb = axb.get_window_extent(r); x0, x1 = np.log10(axb.get_xlim()); over = max(t.get_window_extent(r).x1 for t in ts) - (bb.x1 - 4)
        if over <= 0:
            break
        dec = over / bb.width * (x1 - x0)
        axb.set_xlim(10 ** x0, 10 ** (x1 + dec * 1.05))


def shared_ylabel(fig, axes):
    """one 'Scattering rate' label for a column of log-rate panels: centred over their full height, left of the widest tick labels"""
    fig.canvas.draw()
    bb = [ax.get_position() for ax in axes]; xl = min(t.get_window_extent().x0 for ax in axes for t in ax.get_yticklabels() if t.get_visible())
    fig.text(fig.transFigure.inverted().transform((xl, 0))[0] - 0.012, 0.5 * (max(b.y1 for b in bb) + min(b.y0 for b in bb)), r"Scattering rate $\gamma$ (ps$^{-1}$)",
             rotation=90, ha="right", va="center", fontsize=plt.rcParams["axes.labelsize"])


def optH_split_bottom(fig, spec, axl, data, mm, rows, a, bottom, letters=("(e)", "(f)"), adjust=dict(left=0.13, right=0.94, top=0.95, bottom=0.08)):
    """vertical strips split into a magnon panel (e) under the magnon column and a phonon panel (f) under the phonon column, shared rate axis;
    legend boxed in the middle reaching into both panels (vdist2) or in one row above them (vdist2t)"""
    sub = spec.subgridspec(1, 2, wspace=0.06)
    axe = fig.add_subplot(sub[0, 0]); axf = fig.add_subplot(sub[0, 1], sharey=axe)
    q1, hs = H_vdist(axe, data, mm, rows, a, only="magnon", legend=False); q2, _ = H_vdist(axf, data, mm, rows, a, only="phonon", legend=False)
    lo = min(q1, q2) / 3
    for ax in (axe, axf):
        ax.set_yticks([t for t in (1e-12, 1e-9, 1e-6, 1e-3, 1) if t >= lo]); ax.set_ylim(lo, 3e3)
    plt.setp(axf.get_yticklabels(), visible=False)
    for ax, t in zip((axe, axf), letters):      # middle legend: letters above the panels, the box takes the top centre
        ax.text(0.0, 1.02, t, transform=ax.transAxes, va="bottom", ha="left") if bottom == "vdist2" else ax.text(0.03, 0.96, t, transform=ax.transAxes, va="top", ha="left")
    fig.subplots_adjust(**adjust)
    shared_ylabel(fig, list(axl) + [axe])
    fs = (a.bar_fontsize or a.fontsize) - 1.5; be, bf = axe.get_position(), axf.get_position(); xc = 0.5 * (be.x1 + bf.x0)
    if bottom == "vdist2":
        lg = fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(xc, be.y1 - 0.008), ncol=len(hs), frameon=True, fancybox=False, edgecolor="0.3",
                        framealpha=1.0, fontsize=fs, handlelength=1.4, handletextpad=0.6, columnspacing=1.2, borderpad=0.6)
        lg.get_frame().set_linewidth(0.6)
    else:
        fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(xc, be.y1 + 0.004), ncol=len(hs), frameon=False, fontsize=fs, handlelength=1.4,
                   handletextpad=0.6, columnspacing=1.2, borderaxespad=0.1)


HATCH = "//////"
MAT_SHORT = {"bccFe": "Fe", "fccNi": "Ni"}


def H_vdist(axb, data, mm, rows, a, group=False, only=None, legend=True):
    """vertical version of the simplified strips: one column per channel, rate on a log y axis, channel names as x tick labels.
    only = "magnon" / "phonon": the channels of one particle type (split bottom panels); returns the lowest drawn rate and the legend handles"""
    grouped = (len(HM) > 1 or group) and only is None; single = len(HM) == 1      # group: magnons left, phonons right (also for one material)
    rows = sort_rows(data, mm, rows); SF = rows[only] if only else (rows["magnon"] + rows["phonon"] if grouped else sort_all(data, mm, rows)); nS = len(SF); d = 0.17
    nm = len(rows["magnon"])
    xx = np.arange(nS, dtype=float) + (np.arange(nS) >= nm) * 0.5 * grouped      # extra gap between the magnon and phonon groups
    qmin = np.inf
    fs = (a.bar_fontsize or a.fontsize) - 1.5
    for m, dx in zip(HM, (-d, +d) if not single else (0.0,)):
        df = data[m]
        for x, st in zip(xx, SF):
            p, c = st
            if c == "mm":
                if mm is None or m != "bccFe":
                    continue
                g = mm.mm[(mm.E > L.E_MIN) & (mm.mm > 0)].to_numpy()
            else:
                g = df[c][(df.particle == p) & (df.E > L.E_MIN) & (df[c] > 0)].to_numpy()
            if len(g) < 5:
                continue
            col = COL[st]; filled = m == "bccFe"; bw = 0.30 if single else 0.24
            sty = dict(facecolor=col if filled else "white", edgecolor=col, hatch=None if filled else HATCH, lw=0.8, zorder=4)
            if a.H_stat == "box":      # box-and-whisker: box 25-75 %, median line, whiskers 5-95 %
                q = np.percentile(g, [5, 25, 50, 75, 95]); qmin = min(qmin, q[0])
                axb.plot([x + dx] * 2, [q[0], q[1]], color=col, lw=0.9, zorder=3); axb.plot([x + dx] * 2, [q[3], q[4]], color=col, lw=0.9, zorder=3)
                for qq in (q[0], q[4]):
                    axb.plot([x + dx - bw / 4, x + dx + bw / 4], [qq] * 2, color=col, lw=0.9, zorder=3)
                axb.bar(x + dx, q[3] - q[1], bottom=q[1], width=bw, **sty)
                axb.plot([x + dx - bw / 2, x + dx + bw / 2], [q[2]] * 2, color="white" if filled else "k", lw=1.2, zorder=5, solid_capstyle="butt")
            else:
                q = np.percentile(g, [5, 95]); qmin = min(qmin, q[0])
                axb.bar(x + dx, q[1] - q[0], bottom=q[0], width=bw, **sty)
            axb.plot([x + dx], [g.mean()], marker="o", ms=4.4, mfc="k", mec="white", mew=0.7, zorder=6)
    labs = [hlab(st, a, bar=not grouped and only is None).replace("magnon-phonon", "mag-ph").replace(": ", "\n").replace(", ", "\n").replace("four-", "four-\n").replace("three-", "three-\n") for st in SF]
    labs = [t.replace("magnons\n", "Magnons\n").replace("phonons\n", "Phonons\n") for t in labs]      # particle names capitalized (as the panel titles), channel names always lower case
    axb.set_xticks(xx); axb.set_xticklabels(labs, fontsize=fs, linespacing=1.1); axb.tick_params(axis="x", length=0, pad=4)
    axb.set_xlim(xx[0] - 0.6, xx[-1] + 0.6)
    if grouped:
        xs = 0.5 * (xx[nm - 1] + xx[nm]); axb.axvline(xs, color="0.8", lw=0.5, zorder=1)
        for t, x0, x1 in (("Magnons", xx[0], xx[nm - 1]), ("Phonons", xx[nm], xx[-1])):
            if True:      # group names as a second row under the channel names (the boxed legend keeps the top right)
                axb.annotate(t, (0.5 * (x0 + x1), 0), xycoords=axb.get_xaxis_transform(), xytext=(0, -27), textcoords="offset points",
                             ha="center", va="top", fontsize=fs + 0.5, fontweight="bold")
            else:
                axb.text(0.5 * (x0 + x1), 0.96, t, transform=axb.get_xaxis_transform(), ha="center", va="top", fontsize=fs + 0.5)
    ytop = 3e3 if (grouped or only) else 3e2
    axb.set_yscale("log"); axb.set_ylim(qmin / 3, ytop)      # little space below the lowest strip
    axb.set_yticks([t for t in (1e-12, 1e-9, 1e-6, 1e-3, 1) if t >= qmin / 3]); axb.set_ylim(qmin / 3, ytop); axb.yaxis.set_minor_locator(mt.LogLocator(base=10, subs=(1.0,), numticks=20)); axb.yaxis.set_minor_formatter(mt.NullFormatter())
    axb.grid(True, axis="y", which="major", ls=":", alpha=0.35, zorder=0)
    hs = [plt.Line2D([], [], color="0.35", lw=6, label="5–95 % of modes"), plt.Line2D([], [], ls="", marker="o", ms=4.4, mfc="k", mec="white", mew=0.7, label="mean")]
    if not single:
        hs = [mpatches.Patch(facecolor="0.35", edgecolor="0.35", lw=0.8, label="Fe"), mpatches.Patch(facecolor="white", edgecolor="0.35", hatch=HATCH, lw=0.8, label="Ni"), hs[1]]
    if not legend:
        return qmin, hs
    if True:      # boxed legend inside, top right (the strips descend to the right, so that corner is empty)
        axb.legend(handles=hs, loc="upper right", frameon=True, fancybox=False, edgecolor="0.3", framealpha=1.0, fontsize=fs, handlelength=1.4, borderaxespad=0.5, handletextpad=0.6, **({} if single else dict(borderpad=0.7)))
        axb.get_legend().get_frame().set_linewidth(0.6)
    else:
        axb.legend(handles=hs, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(hs), frameon=False, fontsize=fs, handlelength=1.4, borderaxespad=0.1, columnspacing=1.2, handletextpad=0.6)


def cvd_preview(png, a):
    """the rendered PNG as seen with protanopia / deuteranopia / tritanopia (Machado et al. 2009, severity 1), side by side with normal vision"""
    from PIL import Image
    Mx = {"protanopia": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
          "deuteranopia": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
          "tritanopia": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]}
    im = np.asarray(Image.open(png).convert("RGB")).astype(float) / 255
    lin = np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4)
    outs = [("normal vision", im)]
    for k, m in Mx.items():
        l2 = np.clip(lin @ np.array(m).T, 0, 1); outs.append((k, np.where(l2 <= 0.0031308, 12.92 * l2, 1.055 * l2 ** (1 / 2.4) - 0.055)))
    fig, axs = plt.subplots(1, 4, figsize=(4 * 6, 6.6))
    for ax, (t, x) in zip(axs, outs):
        ax.imshow(x); ax.set_title(t, fontsize=16); ax.axis("off")
    fig.tight_layout(); out = png.replace(".png", "_cvd.png"); fig.savefig(out, dpi=110); plt.close(fig); print(" ->", out)


def H_scatter(ax, df, sets, mm, a, median):
    """points of the sets (median: binned median + 16-84 % band for the dense sets, points only for the sparse relativistic ones)"""
    for pp, ch in sets:
        if ch == "mm":
            if mm is None:
                continue
            k = (mm.E > L.E_MIN) & (mm.mm > L.CUT["gmin"]); E, g = mm.E[k].to_numpy(), mm.mm[k].to_numpy()
        else:
            k = L.keep(df, pp, ch); E, g = df.E[k].to_numpy(), df[ch][k].to_numpy()
        if not len(E):
            continue
        col = COL[(pp, ch)]
        if median and (ch != "rel" or median == "all"):
            nb, mn = (a.curve_bins, a.curve_min_n) if ch != "rel" else (max(6, a.curve_bins // 2), 3)      # relativistic: sparse, fewer and wider bins
            edges = np.linspace(0, E.max() * 1.001, nb + 1) if a.linx_H else np.geomspace(E.min(), E.max() * 1.001, nb)
            cc, y, lo, hi = binned_stat(E, g, edges, mn, "median")
            if a.linx_H:
                cc = 0.5 * (edges[:-1] + edges[1:])[[i for i in range(len(edges) - 1) if ((E >= edges[i]) & (E < edges[i + 1])).sum() >= mn]]
            ax.fill_between(cc, lo, hi, color=col, alpha=0.28, lw=0, zorder=3); ax.plot(cc, y, color=col, lw=1.3, zorder=4)
        else:
            al = a.alpha_mm if ch == "mm" else (a.alpha_rel if ch == "rel" else a.alpha)
            sz = a.size_mm if ch == "mm" else (a.size_rel if (ch == "rel" and a.size_rel) else a.size)
            ax.scatter(E, g, marker="o", s=sz, color=col, alpha=al, linewidths=0, rasterized=True, zorder=4 if ch != "cons" else 2)


def optH(data, a):
    """H: magnons and phonons in separate panels with the bcc Fe magnon-magnon rates, mean-rate bars underneath (labels inside the bars).
    --H_variants: rows (rows magnons / phonons, columns Fe / Ni), cols (rows Fe / Ni, columns magnons / phonons), median (as rows, binned medians + 16-84 % bands)"""
    mm = load_magmag(a.magmag, a) if a.magmag else None
    if a.mm_color:
        COL[("magnon", "mm")] = a.mm_color
    data = load_H(a)
    gmin0 = L.CUT["gmin"]; L.CUT["gmin"] = a.gmin_H      # the default floor 1e-6 ps^-1 of the other options would hide half of the new Ni phonon rates
    rows = mm_rows(a, mm)
    HM[:] = [a.H_only] if a.H_only else list(MATS)
    if a.H_only:
        optH_single(a, data, mm, rows); L.CUT["gmin"] = gmin0; return
    for var, bottom in [(v, b) for v in a.H_variants for b in a.H_bottom]:
        fig = plt.figure(figsize=(a.fig_w_H * CM, a.fig_h_H * CM))
        go = fig.add_gridspec(2, 1, height_ratios=[2.0, 1.05], hspace=0.32)
        gs = go[0].subgridspec(2, 2, wspace=0.06, hspace=0.30 if var == "partrows" else 0.08)
        tr = var != "partrows"      # rows Fe / Ni, columns magnons / phonons (partrows: rows magnons / phonons, columns Fe / Ni)
        cells = [[(p, m) for m in MATS] for p in ("magnon", "phonon")] if not tr else [[(p, m) for p in ("magnon", "phonon")] for m in MATS]
        axs = np.empty((2, 2), dtype=object)
        for r in range(2):
            for c in range(2):
                p = cells[r][c][0]
                # log x: every panel shares x; linear x: magnons and phonons get their own energy range (shared along the particle row / column)
                shx = (axs[r, 0] if c else None) if not tr else (axs[0, c] if r else None)      # magnons and phonons each have their own energy range
                axs[r, c] = fig.add_subplot(gs[r, c], sharex=shx, sharey=axs[0, 0] if (r or c) else None)
        for r in range(2):
            for c in range(2):
                p, m = cells[r][c]; ax = axs[r, c]; n = 2 * r + c
                H_scatter(ax, data[m], rows[p] if m == "bccFe" else [st for st in rows[p] if st[1] != "mm"], mm if m == "bccFe" else None, a, {"median": True, "lines": "all"}.get(var, False))
                ax.set_yscale("log"); ax.set_ylim(a.ymin, a.ymax)
                emax = max(data[mm_]["E"][data[mm_].particle == p].max() for mm_ in MATS)
                if a.linx_H:
                    ax.set_xlim(0, emax * 1.03)
                else:
                    ax.set_xscale("log"); ax.set_xlim(L.E_MIN, emax * 1.12)
                    if p == "phonon":
                        ax.xaxis.set_major_locator(mt.FixedLocator([5, 10, 20, 30, 40])); ax.xaxis.set_major_formatter(mt.ScalarFormatter())
                        ax.xaxis.set_minor_formatter(mt.NullFormatter())
                ax.text(0.03, 0.96, f"({'abcd'[n]})", transform=ax.transAxes, va="top", ha="left")
                if c:
                    plt.setp(ax.get_yticklabels(), visible=False)
                if r == 0 and tr:      # columns share the energy axis: labels only on the bottom row
                    plt.setp(ax.get_xticklabels(), visible=False)
                else:
                    ax.set_xlabel("Energy (meV)")
        # table-like headers: column titles on top, row titles on the right
        col_t = [L.NAME[m] for m in MATS] if not tr else ["Magnons", "Phonons"]
        row_t = ["Magnons", "Phonons"] if not tr else [L.NAME[m] for m in MATS]
        for c in range(2):
            axs[0, c].set_title(col_t[c], fontsize=a.fontsize + 1, fontweight="bold", pad=4)
        for r in range(2):
            if tr and bottom.startswith("vdist2"):      # material written into each panel, bottom left
                for c in range(2):
                    axs[r, c].text(0.03, 0.04, MAT_SHORT[cells[r][c][1]], transform=axs[r, c].transAxes, va="bottom", ha="left", fontsize=a.fontsize + 1, fontweight="bold",
                                   bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0), zorder=10)
            else:
                axs[r, 1].text(1.04, 0.5, row_t[r], transform=axs[r, 1].transAxes, rotation=270, va="center", ha="left", fontsize=a.fontsize + 1, fontweight="bold")
        if not a.no_legend:
            for p in ("magnon", "phonon"):
                r, c = [(r, c) for r in range(2) for c in range(2) if cells[r][c] == (p, "fccNi")][0]
                hs = [(plt.Line2D([], [], color=COL[st], lw=1.3, label=hlab(st, a)) if ((var == "median" and st[1] != "rel") or var == "lines") else
                       plt.Line2D([], [], ls="", marker="o", color=COL[st], markersize=4.5, label=hlab(st, a))) for st in rows[p]]
                axs[r, c].legend(handles=hs, loc="upper right" if p == "phonon" else "lower right", frameon=False, fontsize=a.fontsize - 1.5, handletextpad=0.3 if var in ("median", "lines") else 0.1,
                                 handlelength=1.4 if var in ("median", "lines") else 1.0, labelspacing=0.12, borderaxespad=0.1)
        if bottom.startswith("vdist2"):      # bottom strips split like the columns above: (e) magnons, (f) phonons; one legend for both
            optH_split_bottom(fig, go[1], axs[:, 0], data, mm, rows, a, bottom, adjust=dict(left=0.13, right=0.97, top=0.95, bottom=0.08))
            name = f"optH_{var}_{bottom}" + ("_box" if a.H_stat == "box" else "") + ("" if a.palette == "dusk" else "_" + a.palette) + ("" if a.H_labels == "channel" else "_lab" + a.H_labels)
            save(fig, name + ("_nolegend" if a.no_legend else ""), a); continue
        axb = fig.add_subplot(go[1])
        {"dist": H_dist, "vdist": H_vdist, "vdistg": lambda *x: H_vdist(*x, group=True)}.get(bottom, H_mean_bars)(axb, data, mm, rows, a)
        axb.text(0.0, 1.02, "(e)", transform=axb.transAxes, va="bottom")
        fig.subplots_adjust(left=0.13, right=0.84 if (bottom == "dist" and a.dist_style == "full") else 0.94, top=0.95, bottom=0.125 if bottom.startswith("vdist") else 0.08)
        shared_ylabel(fig, list(axs[:, 0]) + ([axb] if bottom.startswith("vdist") else []))
        if bottom == "dist":
            place_strip_labels(axb)
        name = f"optH_{var}" + ("" if bottom == "bars" else "_" + bottom) + ("_linx" if a.linx_H else "") + ("" if a.palette == "dusk" else "_" + a.palette) + ("" if a.H_labels == "channel" else "_lab" + a.H_labels)
        save(fig, name + ("_nolegend" if a.no_legend else ""), a)
        if a.cvd_preview:
            cvd_preview(os.path.join(a.out_dir, name + ("_nolegend" if a.no_legend else "") + ".png"), a)
    L.CUT["gmin"] = gmin0


def optH_single(a, data, mm, rows):
    """option H for one material (--H_only): magnons | phonons in one row, the bottom panel below"""
    m = HM[0]
    for var, bottom in [(v, b) for v in a.H_variants if v != "partrows" for b in a.H_bottom]:
        fig = plt.figure(figsize=(a.fig_w_H * CM, a.fig_h_single * CM))
        go = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.5 if bottom == "vdist2t" else 0.42)      # room for the legend row
        gs = go[0].subgridspec(1, 2, wspace=0.06)
        axs = [fig.add_subplot(gs[0, 0])]; axs.append(fig.add_subplot(gs[0, 1], sharey=axs[0]))
        for n, (ax, p) in enumerate(zip(axs, ("magnon", "phonon"))):
            sets = rows[p] if m == "bccFe" else [st for st in rows[p] if st[1] != "mm"]
            H_scatter(ax, data[m], sets, mm if m == "bccFe" else None, a, {"median": True, "lines": "all"}.get(var, False))
            ax.set_yscale("log"); ax.set_ylim(a.ymin, a.ymax); ax.set_xscale("log")
            ax.set_xlim(L.E_MIN, data[m]["E"][data[m].particle == p].max() * 1.12)
            if p == "phonon":
                ax.xaxis.set_major_locator(mt.FixedLocator([5, 10, 20, 30, 40])); ax.xaxis.set_major_formatter(mt.ScalarFormatter()); ax.xaxis.set_minor_formatter(mt.NullFormatter())
            ax.text(0.03, 0.96, f"({'ab'[n]})", transform=ax.transAxes, va="top", ha="left")
            ax.set_title("Magnons" if p == "magnon" else "Phonons", fontsize=a.fontsize + 1, fontweight="bold", pad=4); ax.set_xlabel("Energy (meV)")
            if n:
                plt.setp(ax.get_yticklabels(), visible=False)
        if not bottom.startswith("vdist"):
            axs[0].set_ylabel(r"Scattering rate $\gamma$ (ps$^{-1}$)")
        if bottom.startswith("vdist2"):      # bottom strips split like the panels above: (c) magnons, (d) phonons
            optH_split_bottom(fig, go[1], [axs[0]], data, mm, rows, a, bottom, letters=("(c)", "(d)"), adjust=dict(left=0.13, right=0.94, top=0.93, bottom=0.1))
            save(fig, f"optH_{m}_{var}_{bottom}" + ("" if a.palette == "dusk" else "_" + a.palette) + ("" if a.H_labels == "channel" else "_lab" + a.H_labels), a); continue
        axb = fig.add_subplot(go[1])
        {"dist": H_dist, "vdist": H_vdist, "vdistg": lambda *x: H_vdist(*x, group=True)}.get(bottom, H_mean_bars)(axb, data, mm, rows, a)
        axb.text(0.0, 1.02, "(c)", transform=axb.transAxes, va="bottom")
        fig.subplots_adjust(left=0.13, right=0.84 if (bottom == "dist" and a.dist_style == "full") else 0.94, top=0.93, bottom={"vdist": 0.15, "vdistg": 0.17}.get(bottom, 0.1))
        if bottom.startswith("vdist"):      # the vertical strips share the rate axis label with the scatter panels
            shared_ylabel(fig, [axs[0], axb])
        if bottom == "dist":
            place_strip_labels(axb)
        name = f"optH_{m}_{var}" + ("" if bottom == "bars" else "_" + bottom) + ("" if a.palette == "dusk" else "_" + a.palette) + ("" if a.H_labels == "channel" else "_lab" + a.H_labels)
        save(fig, name, a)


def optG(data, a):
    """G: conserving rates as median curve + 16-84 % band over a faint point cloud, relativistic rates as points (they are sparse), and the measured
    median suppression factor gamma_rel / gamma_cons written into each panel"""
    fig, axs = plt.subplots(1, 2, figsize=(10 * CM, 6.4 * CM), sharex=True, sharey=True)
    for i, (ax, m) in enumerate(zip(axs, MATS)):
        df = data[m]
        for p in ("phonon", "magnon"):
            k = scatter_set(ax, df, p, "cons", a, s=0.8, alpha=0.03, z=1)
            E, g = df.E[k].to_numpy(), df["cons"][k].to_numpy()
            cc, lo, md, hi = binned(E, g, np.geomspace(E.min(), E.max() * 1.001, 24), 8)
            ax.fill_between(cc, lo, hi, color=COL[(p, "cons")], alpha=0.25, lw=0, zorder=3)
            ax.plot(cc, md, color=COL[(p, "cons")], lw=1.5, zorder=4)
        rat = []
        for p in ("phonon", "magnon"):
            scatter_set(ax, df, p, "rel", a, s=2.0, alpha=0.55, z=5)
            kk = (df.particle == p) & (df.E > L.E_MIN) & (df["rel"] > 0) & (df["cons"] > 0)
            if kk.sum():
                rat += list(np.log10(df["rel"][kk] / df["cons"][kk]))
        if rat:
            ax.text(0.97, 0.30, rf"$\gamma_{{\mathrm{{rel}}}}/\gamma_{{\mathrm{{cons}}}}\sim10^{{{np.median(rat):.0f}}}$" + "\n(median per mode)", transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color="0.2")
        ax.set_yscale("log"); logx(ax); ax.set_ylim(a.ymin, a.ymax); ax.set_xlim(L.E_MIN, 600)
        ax.text(0.04, 0.95, f"({'ab'[i]}) {L.NAME[m]}", transform=ax.transAxes, va="top"); ax.set_xlabel("Energy (meV)")
        ax.grid(True, which="major", ls=":", alpha=0.35)
    axs[0].set_ylabel(r"Scattering rate $\gamma$ (ps$^{-1}$)")
    hs = [plt.Line2D([], [], color=COL[(p, "cons")], lw=1.5, label=LAB[(p, "cons")] + " (median, 16-84 %)") for p in ("magnon", "phonon")] + \
         [plt.Line2D([], [], ls="", marker=MARK[p], color=COL[(p, "rel")], markersize=4, label=LAB[(p, "rel")]) for p in ("magnon", "phonon")]
    top_legend(fig, hs, 2)
    fig.tight_layout(); save(fig, "optG_medians_plus_rel_points", a)


def curve_sheet(data, a):
    fig, axs = plt.subplots(2, 3, figsize=(15 * CM, 9.5 * CM), sharex=True, sharey=True)
    for ax, st in zip(axs.flat, CURVE_STYLES):
        df = data["bccFe"]
        for p, c in (("phonon", "cons"), ("magnon", "cons")):
            scatter_set(ax, df, p, c, a)
        a.curve = a.curve if a.curve != "none" else "median"
        draw_curves(ax, df, a, st)
        ax.set_yscale("log"); ax.set_xscale("log"); ax.set_ylim(1e-6, a.ymax); ax.set_xlim(L.E_MIN, 600)
        ax.text(0.04, 0.95, st, transform=ax.transAxes, va="top", fontsize=7)
    for ax in axs[1]:
        ax.set_xlabel("Energy (meV)")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$\gamma$ (ps$^{-1}$)")
    fig.tight_layout(); save(fig, "curve_style_sheet", a)


def dot_sheet(data, a):
    """grid of marker size (rows) x opacity (columns) for one material; the relativistic points get 2 x size and 10 x opacity (at most 0.9)"""
    ns, na = len(a.sheet_sizes), len(a.sheet_alphas)
    fig, axs = plt.subplots(ns, na, figsize=(4.4 * na * CM, 3.6 * ns * CM), sharex=True, sharey=True)
    axs = np.atleast_2d(axs)
    df = data[a.sheet_mat]
    for r, sz in enumerate(a.sheet_sizes):
        for c, al in enumerate(a.sheet_alphas):
            ax = axs[r, c]
            for p, ch in (("phonon", "cons"), ("magnon", "cons"), ("phonon", "rel"), ("magnon", "rel")):
                scatter_set(ax, df, p, ch, a, s=sz, alpha=al if ch == "cons" else min(0.9, 10 * al), z=2 if ch == "cons" else 3)
            ax.set_yscale("log"); ax.set_xscale("log"); ax.set_ylim(a.ymin, a.ymax); ax.set_xlim(L.E_MIN, 600)
            ax.text(0.04, 0.95, f"size {sz:g}, alpha {al:g}", transform=ax.transAxes, va="top", fontsize=6)
            ax.tick_params(labelsize=6)
    for ax in axs[-1]:
        ax.set_xlabel("Energy (meV)", fontsize=7)
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$\gamma$ (ps$^{-1}$)", fontsize=7)
    fig.tight_layout(); save(fig, f"dot_sheet_{a.sheet_mat}", a)


def palette_sheet(data, a):
    names = list(PALETTES)
    n = len(names); nc = 3; nr = (n + nc - 1) // nc
    fig, axs = plt.subplots(nr, nc, figsize=(5.2 * nc * CM, 4.6 * nr * CM), sharex=True, sharey=True)
    for ax, nm in zip(axs.flat, names):
        set_palette(nm)
        for p, c in (("phonon", "cons"), ("magnon", "cons"), ("phonon", "rel"), ("magnon", "rel")):
            scatter_set(ax, data["bccFe"], p, c, a)
        ax.set_yscale("log"); ax.set_xscale("log"); ax.set_ylim(a.ymin, a.ymax); ax.set_xlim(L.E_MIN, 600)
        ax.text(0.04, 0.95, nm, transform=ax.transAxes, va="top", fontsize=7)
        ax.legend(handles=handles(), loc="lower right", frameon=False, fontsize=5, handletextpad=0.1, labelspacing=0.2, borderaxespad=0.2)
        ax.tick_params(labelsize=6)
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    for ax in axs[-1]:
        ax.set_xlabel("Energy (meV)", fontsize=7)
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$\gamma$ (ps$^{-1}$)", fontsize=7)
    fig.tight_layout(); save(fig, "palette_sheet", a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv", nargs="+", default=["Outputs/convergence_rel/conv_rel_sigma_20261117"])
    ap.add_argument("--N", type=int, default=40); ap.add_argument("--T", type=float, default=300.0); ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--ymin", type=float, default=1e-9, help="lower y limit (ps^-1) of the scatter panels")
    ap.add_argument("--ymax", type=float, default=3e2, help="upper y limit (ps^-1) of the scatter panels")
    ap.add_argument("--both", action="store_true", help="option F: write both versions, with the mean-rate bars (optF_scatter_plus_means) and scatter only (optF_scatter_only)")
    ap.add_argument("--palette", choices=tuple(PALETTES), default="dusk", help="colour set of the four series")
    ap.add_argument("--palette_sheet", action="store_true", help="write one sheet showing every palette on the Fe data and exit")
    ap.add_argument("--bar_fontsize", type=float, default=None, help="option F: font size of the bar labels and the Fe/Ni key (default: --fontsize)")
    ap.add_argument("--fig_w", type=float, default=None, help="option F: figure width in cm (default 17 with the bars, 10.5 without)")
    ap.add_argument("--fig_h", type=float, default=7.6, help="option F: figure height in cm (default 7.6; larger = less horizontal)")
    ap.add_argument("--fontsize", type=float, default=9.0, help="base font size in pt of all text (tick labels and panel labels; axis labels +1, legends and bar labels -1.5)")
    ap.add_argument("--dots", action="store_true", help="draw all four sets as circles (default: magnons as triangles)")
    ap.add_argument("--no_legend", action="store_true", help="option F: no legend in panel (b) (with the bars, panel (c) already defines the colours); file name gets _nolegend")
    ap.add_argument("--bars_below", action=argparse.BooleanOptionalAction, default=True, help="option F: panel (c) with the mean-rate bars spans the full width underneath (a) and (b) (default; --no-bars_below puts them to the right); file name gets _below")
    ap.add_argument("--bar_labels", choices=("side", "above", "end", "inside", "bar"), default="side", help="with --bars_below: where the bar labels go (left of the axis, above each bar pair, at the end of each bar pair, or over the left of the bars)")
    ap.add_argument("--no_phph", action="store_true", help="option F: leave out the phonon-phonon (three-phonon) rate (default: drawn as a fifth series and a fifth bar, own colour)")
    ap.add_argument("--no_bars", action="store_true", help="option F without the mean-rate bars: only the Fe | Ni scatter panels (file optF_scatter_only)")
    ap.add_argument("--curve", choices=("none", "median", "mean", "geomean"), default="none", help="curve through the scattered points of every set (options A and F): median, arithmetic mean or geometric mean per energy bin")
    ap.add_argument("--curve_band", action="store_true", help="shade the 16-84 %% range of the points of every energy bin around the curve")
    ap.add_argument("--curve_rel", action="store_true", help="also draw curves through the (sparse) relativistic points; default: conserving rates only")
    ap.add_argument("--curve_bins", type=int, default=22, help="number of logarithmic energy bins of the curves")
    ap.add_argument("--curve_min_n", type=int, default=8, help="minimum number of points of a bin for the curve")
    ap.add_argument("--curve_style", choices=CURVE_STYLES, default="dashed", help="how the curves are drawn: dashed (thin black dashes; relativistic curves dotted), outline (set colour + thin black casing), dark, black, dots, casing; see python/plot_lifetimes_options.py --curve_sheet")
    ap.add_argument("--curve_sheet", action="store_true", help="write one sheet comparing all curve styles (Fe, both channels) and exit")
    ap.add_argument("--curve_lw", type=float, default=1.1, help="line width of the curves")
    ap.add_argument("--alpha", type=float, default=0.04, help="opacity of the conserving points (0-1)")
    ap.add_argument("--alpha_rel", type=float, default=0.4, help="opacity of the relativistic points (0-1)")
    ap.add_argument("--alpha_mrel", type=float, default=0.9, help="opacity of the relativistic magnon dots (drawn on top)"); ap.add_argument("--size_mrel", type=float, default=None, help="marker size (pt^2) of the relativistic magnon dots (default: 3 x --size)")
    ap.add_argument("--size", type=float, default=1.0, help="marker size (pt^2) of the conserving points")
    ap.add_argument("--size_rel", type=float, default=None, help="marker size (pt^2) of the relativistic points (default: 2 x --size)")
    ap.add_argument("--dot_sheet", action="store_true", help="write one sheet with a grid of marker sizes x opacities (--sheet_sizes, --sheet_alphas, --sheet_mat) to choose from, and exit")
    ap.add_argument("--sheet_sizes", type=float, nargs="+", default=[0.3, 1.0, 3.0, 8.0])
    ap.add_argument("--sheet_alphas", type=float, nargs="+", default=[0.01, 0.03, 0.1, 0.3])
    ap.add_argument("--sheet_mat", choices=MATS, default="bccFe")
    ap.add_argument("--out_dir", default="Outputs/paper/lifetimes/options")
    ap.add_argument("--only", nargs="*", default=None, help="subset of A B C D E F G H")
    ap.add_argument("--magmag", default="Outputs/magmag_dev/verify/tscan40/magmag_rates_T300.csv", help="option H: bcc Fe four-magnon RTA rates (csv of SpinPhony --magmag; T and mesh must match --T, --N); '' = none")
    ap.add_argument("--mm_color", default=None, help="option H: colour of the magnon-magnon rates (default: from the palette)")
    ap.add_argument("--H_row_sp", type=float, default=1.7, help="option H: distance between the channels in the bottom panel (bar pair height 1.16; 1.25 = almost touching)")
    ap.add_argument("--H_labels", choices=tuple(["channel", "process", "number"]), default="channel", help="option H: channel names (see H_LAB)")
    ap.add_argument("--H_only", choices=MATS, default=None, help="option H: one material only (one row: magnons | phonons, bottom panel for that material)")
    ap.add_argument("--fig_h_single", type=float, default=10.0, help="option H with --H_only: figure height (cm)")
    ap.add_argument("--H_bottom", nargs="+", default=["bars"], choices=("bars", "dist", "vdist", "vdistg", "vdist2", "vdist2t"), help="option H: bottom panel (vdist: the simplified strips drawn vertically, channel names as x tick labels; vdistg: same, magnons left / phonons right also for one material; vdist2 / vdist2t: two material figure only, split into a magnon and a phonon panel, legend boxed in the middle / in a row on top), mean-rate bars and/or distribution strips (median, 16-84 %% and 2.5-97.5 %% of log gamma, mean marked)")
    ap.add_argument("--H_stat", choices=("range", "box"), default="range", help="option H vertical strips: range = 5-95 %% bar + mean; box = box-and-whisker (box 25-75 %%, median line, whiskers 5-95 %%) + mean; file name gets _box")
    ap.add_argument("--dist_style", choices=("simple", "full"), default="simple", help="option H strips: simple = 5-95 %% range + mean; full = 2.5-97.5 %% line, 16-84 %% bar, median tick, mean dot")
    ap.add_argument("--cvd_preview", action="store_true", help="option H: also write the figure as seen with protanopia / deuteranopia / tritanopia (simulated, Machado 2009)")
    ap.add_argument("--size_mm", type=float, default=None, help="option H: marker size of the magnon-magnon points (default --size)")
    ap.add_argument("--alpha_mm", type=float, default=None, help="option H: opacity of the magnon-magnon points (default --alpha)")
    ap.add_argument("--fe_phph_run", default=None, help="option H: take the Fe three-phonon rates from this run instead of --fe_run (may be another mesh)")
    ap.add_argument("--mm_N", type=int, default=None, help="option H: mesh N of the --magmag file if it differs from --N")
    ap.add_argument("--fe_run", default=H_RUNS["bccFe"], help="option H: bcc Fe run folder"); ap.add_argument("--ni_run", default=H_RUNS["fccNi"], help="option H: fcc Ni run folder (new SPR-KKR set)")
    ap.add_argument("--linx_H", action=argparse.BooleanOptionalAction, default=False, help="option H: linear energy axis (default: log); magnons and phonons always have their own energy range")
    ap.add_argument("--xmax_H", type=float, default=800.0, help="option H: upper energy limit (meV); new Ni magnons reach 634 meV")
    ap.add_argument("--gmin_H", type=float, default=1e-12, help="option H: lowest conserving / magnon-magnon rate (ps^-1) drawn (the other options cut at 1e-6)")
    ap.add_argument("--H_variants", nargs="+", default=["scatter", "median"], choices=("scatter", "median", "lines", "partrows"),
                    help="option H: scatter / median (binned medians + bands): rows = material, columns = magnons / phonons; partrows: rows = magnons / phonons")
    ap.add_argument("--fig_w_H", type=float, default=13.0, help="option H: figure width (cm)"); ap.add_argument("--fig_h_H", type=float, default=13.0, help="option H: figure height (cm)")
    a = ap.parse_args(); L.style(); set_palette(a.palette); set_dots(a.dots)
    fs = a.fontsize; plt.rcParams.update({"font.size": fs, "axes.labelsize": fs + 1, "xtick.labelsize": fs, "ytick.labelsize": fs, "legend.fontsize": fs - 1.5})
    data = {}
    if not (a.only and set(a.only) <= {"H"}):           # option H loads its own runs (--fe_run / --ni_run)
        runs = L.find_runs(a.conv, a.N, a.T)
        for m in MATS:
            data[m], _ = L.load(runs[(m, a.sigma)]); data[m].attrs["mat"] = m
    if a.palette_sheet:
        palette_sheet(data, a); return
    if a.dot_sheet:
        dot_sheet(data, a); return
    if a.curve_sheet:
        curve_sheet(data, a); return
    a.size_mm = a.size if a.size_mm is None else a.size_mm; a.alpha_mm = a.alpha if a.alpha_mm is None else a.alpha_mm
    for k, f in zip("ABCDEFGH", (optA, optB, optC, optD, optE, optF, optG, optH)):
        if a.only is None or k in a.only:
            if k == "F" and a.both:
                a.no_bars = False; f(data, a); a.no_bars = True; f(data, a)
            else:
                f(data, a)


if __name__ == "__main__":
    main()
