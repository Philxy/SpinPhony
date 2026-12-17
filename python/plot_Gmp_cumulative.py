"""
Cumulative decomposition of G_mp by magnon energy:  F(eps_c) = G_mp(eps_c) / G_mp,  and the spectral density g_mp(eps) = dG_mp/d eps  (bcc Fe, fcc Ni).

    python python/plot_Gmp_cumulative.py [--run_dir Outputs/partner_diag/partner_sig1_20261117] [--N 40] [--channel mp|exch|rel]
                                         [--bin 10] [--eph_max 40] [--stoner 150 250] [--out_dir Outputs/paper]

Input: magnon_Gmp_contrib.csv of a --partner_diag run (every scattering event delivers  rate * E_ph dn/dT / N_q  to the phonon and is split between its two magnons,
so the sum over magnons is G_mp exactly).
F(eps_c) of the strict definition (both magnons of every event below eps_c, i.e. the HIGHER magnon energy of the event <= eps_c) is used when the hi columns exist
(runs made with the current partner_diag.py). Older runs only carry the equal split (each magnon gets half of the event); then F(eps_c) is bracketed exactly:
    F_half(eps_c - eps_ph,max/2)  <=  F_strict(eps_c)  <=  F_half(eps_c),
because the half-split energy of an event is (E_hi + E_lo)/2 = E_hi - eps_ph/2. The band between the two curves is shaded. --eph_max is the highest phonon energy (meV).
Units: SI via the primitive cell volume. Writes gmp_cumulative_<channel>.png/pdf and .csv (F at selected cutoffs) to --out_dir.
"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P

CH = {"mp": ["G_exch_{}meV_ps-1_K-1_per_cell", "G_rel_{}meV_ps-1_K-1_per_cell"], "exch": ["G_exch_{}meV_ps-1_K-1_per_cell"], "rel": ["G_rel_{}meV_ps-1_K-1_per_cell"]}
COL = {"bccFe": "#2E4A7D", "fccNi": "#B8405E"}


def load(run_dir, m, N, chan, tag):
    """tag '' (equal split), 'hi_' or 'lo_' ; returns (energy, share in SI) or None."""
    f = f"{run_dir}/{m}_N{N}_s1/magnon_Gmp_contrib.csv"
    if not os.path.exists(f): return None
    d = pd.read_csv(f)
    cols = [k.format(tag.replace("_", "") + "_" if tag else "") for k in CH[chan]]
    cols = [k.replace("G_exch_hi_meV", "G_exch_hi_meV") for k in cols]
    if any(k not in d for k in cols): return None
    return d.energy_meV.to_numpy(float), sum(d[k] for k in cols).to_numpy(float) * P.MEV_PER_PS_TO_W / (P.VOL[m] * P.ANG3)


def cum(E, c, grid):
    o = np.argsort(E); cs = np.cumsum(c[o]) / c.sum()
    idx = np.searchsorted(E[o], grid, side="right") - 1
    return np.where(idx >= 0, cs[np.clip(idx, 0, None)], 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="Outputs/partner_diag/partner_sig1_20261117"); ap.add_argument("--N", type=int, default=40)
    ap.add_argument("--channel", choices=CH, default="mp"); ap.add_argument("--bin", type=float, default=10.0)
    ap.add_argument("--eph_max", type=float, default=40.0); ap.add_argument("--stoner", type=float, nargs=2, default=[150, 250])
    ap.add_argument("--out_dir", default="Outputs/paper")
    a = ap.parse_args(); P.style(); os.makedirs(a.out_dir, exist_ok=True)
    grid = np.linspace(0, 400, 2001)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0)); rows = []
    for m in ("bccFe", "fccNi"):
        h = load(a.run_dir, m, a.N, a.channel, "hi_"); s = load(a.run_dir, m, a.N, a.channel, "")
        if s is None: print("missing", m); continue
        E, c = s; G = c.sum(); name = P.NAME[m]
        edges = np.arange(0, E.max() + a.bin, a.bin)
        hist, _ = np.histogram(E, bins=edges, weights=c)
        axs[0].stairs(hist / a.bin, edges, color=COL[m], lw=1.1, label=f"{name} ($G_{{mp}}$ = {G:.2g} W m$^{{-3}}$ K$^{{-1}}$)")
        Fh = cum(E, c, grid)
        if h is not None:
            Fs = cum(h[0], h[1], grid); axs[1].plot(grid, Fs, color=COL[m], label=name); lo = hi = Fs
            note = "strict (hi attribution)"
        else:
            hi = Fh; lo = cum(E, c, grid - a.eph_max / 2)
            axs[1].fill_between(grid, lo, hi, color=COL[m], alpha=0.25, lw=0); axs[1].plot(grid, hi, color=COL[m], lw=0.8, label=name); axs[1].plot(grid, lo, color=COL[m], lw=0.8)
            note = f"bracket [F_half(e-{a.eph_max/2:g}), F_half(e)]"
        for ec in (20, 40, 100, 150, 200, 250, 300):
            i = np.searchsorted(grid, ec); rows.append(dict(material=m, N=a.N, eps_c_meV=ec, F_low=lo[i], F_high=hi[i], G_SI=G, convention=note))
        for q in (0.5, 0.9):
            print(f"{name}: {int(q*100)}% of G_mp collected below {grid[np.searchsorted(Fh, q)]:.0f} meV (equal split)")
    for x in axs: x.axvspan(*a.stoner, color="0.85", zorder=0, lw=0)
    axs[0].set_xlabel(r"magnon energy $\varepsilon$ (meV)"); axs[0].set_ylabel(r"$g_{mp}(\varepsilon)$ (W m$^{-3}$ K$^{-1}$ meV$^{-1}$)"); axs[0].set_yscale("log")
    axs[0].legend(frameon=False, fontsize=6, loc="lower left")
    axs[1].set_xlabel(r"Cutoff $\varepsilon_c$ (meV)"); axs[1].set_ylabel(r"$F(\varepsilon_c)=G_{mp}(\varepsilon_c)/G_{mp}$"); axs[1].set_ylim(0, 1.02); axs[1].set_xlim(0, 400)
    axs[1].legend(frameon=False, loc="lower right")
    axs[1].axhline(1, color="0.6", lw=0.5)
    for x, l, xp in zip(axs, "ab", (0.97, 0.03)): x.text(xp, 0.95, f"({l})", transform=x.transAxes, fontweight="bold", va="top", ha="right" if xp > 0.5 else "left")
    axs[0].set_xlim(0, 400)
    fig.tight_layout(); P.save(fig, a.out_dir, f"gmp_cumulative_{a.channel}")
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out_dir, f"gmp_cumulative_{a.channel}.csv"), index=False)
    print(df.pivot_table(index="eps_c_meV", columns="material", values=["F_low", "F_high"]).to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
