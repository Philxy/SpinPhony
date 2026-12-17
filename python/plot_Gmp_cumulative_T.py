"""
Temperature dependence of the cumulative magnon-energy decomposition of G_mp (bcc Fe, fcc Ni):  F(eps_c, T) = G_mp(eps_c, T) / G_mp(T).

    python python/plot_Gmp_cumulative_T.py [--ni Outputs/partner_diag/partner_Tscan_Ni_20261124] [--fe Outputs/partner_diag/partner_Tscan_Fe_20261124]
                                           [--stoner 150 250] [--cuts 150 200 250] [--channel mp|exch|rel] [--out_dir Outputs/paper]

Input: magnon_Gmp_contrib.csv of the --partner_diag runs (N = 40, sigma = 0.2 meV, T < T_C). Every scattering event delivers its share of G_mp to the
two magnons taking part; the hi columns give the whole share to the HIGHER-energy magnon of the event, so
    F(eps_c) = sum_{magnons with energy <= eps_c} c_hi / G_mp
is the strict fraction of G_mp from events in which BOTH magnons lie below eps_c (a lower bound on the contribution of magnons below eps_c, no convention
involved). The lo columns (whole share to the lower magnon) give the matching upper bound; both are drawn (band) and the cuts table lists both.
Panels: (a) Fe and (b) Ni: F(eps_c) for every temperature, the Stoner band (--stoner) shaded;  (c) F at the cuts (--cuts) against T/T_C.
Writes gmp_cumulative_T_<channel>.png/pdf and .csv (F_strict, F_upper at the cuts, G_mp) to --out_dir.
"""
import argparse, glob, os, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P

CH = {"mp": ["exch", "rel"], "exch": ["exch"], "rel": ["rel"]}


def runs(root, m):
    out = []      # run folders <m>_N40_s0.2_T*K or <m>_<set>_N40_s0.2_T*K (e.g. fccNi_JXC_...); one parameter set per root, never mixed
    for d in glob.glob(os.path.join(root, f"{m}_N40_s0.2_T*K")) + glob.glob(os.path.join(root, f"{m}_*_N40_s0.2_T*K")):
        if os.path.exists(os.path.join(d, "magnon_Gmp_contrib.csv")):
            out.append((float(re.search(r"_T(\d+(?:\.\d+)?)K", d).group(1)), d))
    sets = {re.sub(r"_T\d+(?:\.\d+)?K$", "", os.path.basename(d)) for _, d in out}
    assert len(sets) <= 1, f"{root}: runs of different parameter sets {sets}"
    return sorted(out)


def shares(d, m, chan):
    c = pd.read_csv(os.path.join(d, "magnon_Gmp_contrib.csv")); k = P.MEV_PER_PS_TO_W / (P.VOL[m] * P.ANG3)
    S = lambda tag: sum(c[f"G_{x}{tag}_meV_ps-1_K-1_per_cell"] for x in CH[chan]).to_numpy(float) * k
    return c.energy_meV.to_numpy(float), S(""), S("_hi"), S("_lo")


def cum(E, c, grid):
    o = np.argsort(E); cs = np.cumsum(c[o]) / c.sum()
    idx = np.searchsorted(E[o], grid, side="right") - 1
    return np.where(idx >= 0, cs[np.clip(idx, 0, None)], 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ni", default="Outputs/partner_diag/partner_Tscan_Ni_20261124"); ap.add_argument("--fe", default="Outputs/partner_diag/partner_Tscan_Fe_20261124")
    ap.add_argument("--stoner", type=float, nargs=2, default=[150, 250]); ap.add_argument("--cuts", type=float, nargs="+", default=[150, 200, 250])
    ap.add_argument("--no_band", action="store_true", help="omit the coloured band up to the lower-magnon attribution"); ap.add_argument("--gray", action="store_true", help="draw the gray Stoner-range background (--stoner)"); ap.add_argument("--width_cm", type=float, default=8.0); ap.add_argument("--height_cm", type=float, default=9.0, help="--ab layout: two panels stacked, this size"); ap.add_argument("--ab", action="store_true", help="only panels (a) and (b) -> gmp_cumulative_T_ab_<channel>"); ap.add_argument("--channel", choices=CH, default="mp"); ap.add_argument("--out_dir", default="Outputs/paper")
    ap.add_argument("--cmap", default="inferno", help="sequential, colour-blind safe colormap for the temperature (inferno, plasma, magma, cividis, viridis)")
    ap.add_argument("--cmap_lo", type=float, default=0.12); ap.add_argument("--cmap_hi", type=float, default=0.82, help="upper end of the colormap used (inferno > 0.85 is too pale on white)")
    ap.add_argument("--T_range", type=float, nargs=2, default=[100.0, 1000.0], help="temperatures mapped (on a log scale) to the two ends of the colormap (common to both panels)")
    ap.add_argument("--color_by", choices=("TTc", "T"), default="TTc", help="colour by T/T_C (same reduced temperature = same colour) or by T")
    ap.add_argument("--TTc_range", type=float, nargs=2, default=[0.09, 0.96], help="T/T_C mapped (log scale) to the two ends of the colormap")
    a = ap.parse_args(); P.style(); os.makedirs(a.out_dir, exist_ok=True)
    emax = max(shares(d, m, 'mp')[0].max() for m, r in (('bccFe', a.fe), ('fccNi', a.ni)) for _, d in runs(r, m)); grid = np.linspace(0, emax, 2401); roots = {"bccFe": a.fe, "fccNi": a.ni}; rows = []
    fig, axs = plt.subplots(2, 1, sharex=True, figsize=(a.width_cm / 2.54, a.height_cm / 2.54)) if a.ab else plt.subplots(1, 3, figsize=(7.4, 2.7))
    for ax, m in zip(axs[:2], ("bccFe", "fccNi")):
        rs = runs(roots[m], m)
        if not rs: print("no runs for", m); continue
        # colour follows the temperature itself (same T = same colour in both panels); inferno truncated so the hot end stays visible on white
        Tv = np.array([T for T, _ in rs]) / (P.TC[m] if a.color_by == "TTc" else 1.0); lo, hi = a.TTc_range if a.color_by == "TTc" else a.T_range
        x = np.log(Tv / lo) / np.log(hi / lo)      # log scale: spreads the low temperatures; T/T_C: both panels end at the hot end near T_C
        cols = plt.get_cmap(a.cmap)(a.cmap_lo + (a.cmap_hi - a.cmap_lo) * np.clip(x, 0, 1))
        for col, (T, d) in zip(cols, rs):
            E, c, ch, cl = shares(d, m, a.channel)
            Fs, Fu = cum(E, ch, grid), cum(E, cl, grid)
            (ax.fill_between(grid, Fs, Fu, color=col, alpha=0.25, lw=0) if not a.no_band else None); ax.plot(grid, Fs, color=col, lw=1.0, label=f"{T:g} K")
            for ec in a.cuts:
                i = np.searchsorted(grid, ec); rows.append(dict(material=m, T=T, T_over_Tc=T / P.TC[m], eps_c_meV=ec, F_strict=Fs[i], F_upper=Fu[i], G_mp_SI=c.sum()))
        (ax.axvspan(*a.stoner, color="0.85", zorder=0, lw=0) if a.gray else None)
        (ax.set_xlabel(r"Cutoff $\varepsilon_c$ (meV)") if (not a.ab or ax is axs[1]) else None); ax.set_ylabel(r"$G_{mp}(\varepsilon_c)/G_{mp}$"); ax.set_ylim(0, 1.02); ax.set_xlim(0, emax)
        ax.legend(frameon=False, fontsize=5.5, ncol=2, loc="lower right", title=P.NAME[m], title_fontsize=6.5)
    df = pd.DataFrame(rows); ax = axs[2] if not a.ab else None
    mk = {150: "o", 200: "s", 250: "^"}
    for m, col in (() if a.ab else (("bccFe", "#2E4A7D"), ("fccNi", "#B8405E"))):
        for ec in a.cuts:
            g = df[(df.material == m) & (df.eps_c_meV == ec)].sort_values("T")
            if len(g): ax.plot(g.T_over_Tc, g.F_strict, mk.get(int(ec), "d") + "-", color=col, ms=3.5, lw=1.0, mfc=col if ec == a.cuts[0] else "none", label=f"{P.NAME[m]}, {ec:g} meV")
    if not a.ab: ax.set_xlabel(r"$T/T_C$"); ax.set_ylabel(r"$F(\varepsilon_c)$ at fixed cutoff"); ax.set_ylim(0, 1.02); ax.legend(frameon=False, fontsize=5.5, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.0), columnspacing=0.8, handlelength=1.4)
    for x, l in zip(axs, "abc"):      # --ab: letters top right, just below the F = 1 plateau that every curve reaches there
        x.text(0.97 if a.ab else 0.03, 0.93 if a.ab else 0.95, f"({l})", transform=x.transAxes, fontweight="bold", va="top", ha="right" if a.ab else "left", bbox=dict(fc="w", ec="none", pad=1.0, alpha=0.8))
    fig.tight_layout(); P.save(fig, a.out_dir, f"gmp_cumulative_T_{'ab_' if a.ab else ''}{a.channel}")
    df.to_csv(os.path.join(a.out_dir, f"gmp_cumulative_T_{a.channel}.csv"), index=False)
    for ec in a.cuts:
        print(f"\nF_strict (lower bound) / F_upper at eps_c = {ec:g} meV")
        print(df[df.eps_c_meV == ec].pivot_table(index="T", columns="material", values=["F_strict", "F_upper"]).to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
