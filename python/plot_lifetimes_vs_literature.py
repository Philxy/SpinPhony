"""
bcc Fe: conserving magnon (left) and phonon (right) scattering rates of a production run against the literature reference data
(the two point sets embedded in python/plot-hybrid-lifetimesbccFe.py; there is no literature data for fcc Ni / CrI3).

    python python/plot_lifetimes_vs_literature.py [--run DIR] [--out_dir Outputs/paper/lifetimes] [--linear]

Ours: gamma_exch of path_lifetimes.csv (magnon-number conserving magnon-phonon channel), every point one mode of the full BZ (cut as in
plot_lifetimes_rel.py: E > E_MIN, rate > 1e-6 ps^-1). Literature: open diamonds. Log-log by default, --linear for a linear energy axis.
"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_lifetimes_rel as L
import conv_common as cc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Outputs/convergence_rel/conv_rel_20261112/bccFe_N40_s1")
    ap.add_argument("--out_dir", default="Outputs/paper/lifetimes")
    ap.add_argument("--linear", action="store_true")
    ap.add_argument("--size", type=float, default=1.0); ap.add_argument("--alpha", type=float, default=0.12)
    a = ap.parse_args(); L.style(); os.makedirs(a.out_dir, exist_ok=True)
    df, _ = L.load(a.run); lit = cc.literature("bccFe")
    fig, axs = plt.subplots(1, 2, figsize=(11 / 2.52, 7.5 / 2.52))
    for ax, part, i in zip(axs, ("magnon", "phonon"), range(2)):
        k = L.keep(df, part, "cons")
        ax.scatter(df.E[k], df["cons"][k], marker=L.PART[part][1], s=a.size, color=L.PCOL[part], alpha=a.alpha, linewidths=0, rasterized=True, zorder=2)
        Ld = lit[part]
        ax.scatter(Ld.E, Ld.g, marker="D", s=16, facecolor="none", edgecolor="k", linewidth=0.9, zorder=4)
        ax.set_xscale("linear" if a.linear else "log"); ax.set_yscale("log")
        lo = min(df["cons"][k].min(), Ld.g.min()); hi = max(df["cons"][k].max(), Ld.g.max())
        ax.set_ylim(lo / 2, hi * 3)
        ax.set_xlim(left=2.0 if not a.linear else 0)
        if not a.linear:
            import matplotlib.ticker as mt
            ax.xaxis.set_minor_formatter(mt.FuncFormatter(lambda x, _: f"{x:g}" if round(x / 10 ** np.floor(np.log10(x))) in (2, 5) and abs(x / 10 ** np.floor(np.log10(x)) - round(x / 10 ** np.floor(np.log10(x)))) < 1e-6 else "")); ax.tick_params(axis="x", which="minor", labelsize=6)
        ax.grid(True, which="major", ls=":", alpha=0.4)
        ax.set_title(f"({'ab'[i]}) bcc Fe {L.PART[part][0]}", fontsize=8, loc="left", pad=3)
        ax.set_xlabel("Energy (meV)")
    axs[0].set_ylabel(r"Scattering rate $\gamma$ (ps$^{-1}$)")
    hs = [plt.Line2D([], [], ls="", marker=L.PART[p][1], color=L.PCOL[p], markersize=4, label=f"SpinPhony {L.PART[p][0]} (conserving)") for p in ("magnon", "phonon")] + \
         [plt.Line2D([], [], ls="", marker="D", mfc="none", mec="k", markersize=5, label="literature")]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=6.5, handletextpad=0.2, columnspacing=1.0)
    L.finish(fig, os.path.join(a.out_dir, "lifetimes_vs_literature_bccFe_" + os.path.basename(a.run.rstrip("/")) + ("_linear" if a.linear else "_loglog")), True)
    for part in ("magnon", "phonon"):   # numbers: median of ours in the energy range of the literature
        Ld = lit[part]; k = L.keep(df, part, "cons") & (df.E >= Ld.E.min()) & (df.E <= Ld.E.max())
        print(f"{part}: literature {len(Ld)} points, E {Ld.E.min():.1f}-{Ld.E.max():.1f} meV, median rate {Ld.g.median():.3g} ps^-1; ours in that range: {int(k.sum())} modes, median {df['cons'][k].median():.3g} ps^-1")
if __name__ == "__main__": main()
