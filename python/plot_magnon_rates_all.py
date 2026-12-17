"""
All magnon scattering channels of bcc Fe vs magnon energy in one figure (every k-point of the full BZ grid as a dot):
magnon-phonon, magnon-number conserving (exchange, gamma_exch), magnon-phonon relativistic (gamma_rel), four-magnon (gamma_mm, RTA)
and the total (Matthiessen sum).

    python python/plot_magnon_rates_all.py --mp Outputs/magmag_dev/snap40_on --mm Outputs/magmag_dev/test40/magmag_rates.csv \
        --label "bcc Fe, 40^3, 300 K" --out Outputs/magmag_dev/plots

--mp: run directory of SpinPhony --full_bz (path_lifetimes.csv with gamma_exch_ps-1 / gamma_rel_ps-1);
--mm: magmag_rates.csv (SpinPhony --magmag or python/test_magmag.py). Both must be on the same grid, temperature and dispersion
(bond snapping on in both); the k-points are matched by their grid coordinates and the energies are checked.
Output: <out>/magnon_rates_all.{pdf,png}   (PRB column width, style of python/plot_Gmp_rel_paper.py)
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_Gmp_rel_paper import save, style

COL = 3.375


def grid_key(d, n):
    f = d[["qx", "qy", "qz"]].to_numpy(float)
    return [tuple(v) for v in (np.round((f - np.floor(f + 1e-9)) * n).astype(int) % n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mp", required=True)
    ap.add_argument("--mm", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="Outputs/magmag_dev/plots")
    ap.add_argument("--ymin", type=float, default=None)
    a = ap.parse_args()
    style()
    mp = pd.read_csv(os.path.join(a.mp, "path_lifetimes.csv"), comment="#")
    mp = mp[mp.particle == "magnon"].copy()
    mm = pd.read_csv(a.mm, comment="#")
    n = round(len(mp) ** (1 / 3))
    mp["k"], mm["k"] = grid_key(mp, n), grid_key(mm, n)
    d = mp.merge(mm[["k", "energy_meV", "gamma_mm_ps-1"]], on="k", suffixes=("", "_mm"))
    dE = np.abs(d.energy_meV - d.energy_meV_mm).max()
    print(f"{len(d)} magnon modes matched (grid {n}^3); max |dE| between the two files {dE:.2e} meV")
    assert dE < 1e-3, "different dispersions (bond snapping / J file / lattice constant must agree)"
    E = d.energy_meV.to_numpy()
    ch = [("gamma_exch_ps-1", "magnon-phonon, conserving", "#0072B2", "o"),
          ("gamma_rel_ps-1", "magnon-phonon, relativistic", "#009E73", "^"),
          ("gamma_mm_ps-1", "four-magnon", "#D55E00", "s")]
    tot = sum(d[c].to_numpy() for c, *_ in ch)

    fig, ax = plt.subplots(figsize=(COL, 2.8))
    for c, lab, col, mk in ch:
        g = d[c].to_numpy()
        m = (g > 0) & (E > 0.2)
        ax.loglog(E[m], g[m], mk, color=col, ms=1.0, alpha=0.35, mew=0, label=lab, rasterized=True)
        print(f"{lab:30s} mean {g.mean():.3e}  median {np.median(g[m]):.3e}  max {g.max():.3e} ps^-1")
    m = (tot > 0) & (E > 0.2)
    o = np.argsort(E[m])
    # total: running median in log-energy bins (the dots of the total lie on top of the dominant channel)
    lb = np.logspace(np.log10(E[m].min()), np.log10(E[m].max()), 40)
    ib = np.digitize(E[m], lb)
    xc = [np.exp(np.mean(np.log(E[m][ib == i]))) for i in range(1, len(lb)) if np.any(ib == i)]
    yc = [np.median(tot[m][ib == i]) for i in range(1, len(lb)) if np.any(ib == i)]
    ax.loglog(xc, yc, "-", color="k", lw=0.9, label="total (bin median)")
    ax.set_xlabel(r"magnon energy $\epsilon_{\mathbf{k}}$ (meV)")
    ax.set_ylabel(r"scattering rate $\gamma_{\mathbf{k}}$ (ps$^{-1}$)")
    if a.ymin:
        ax.set_ylim(bottom=a.ymin)
    leg = ax.legend(frameon=False, fontsize=6, markerscale=4, loc="lower right")
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    if a.label:
        ax.set_title(a.label, fontsize=7)
    fig.tight_layout()
    save(fig, a.out, "magnon_rates_all")
    share = d["gamma_mm_ps-1"].to_numpy()[m] / tot[m]
    for lo, hi in [(0, 20), (20, 50), (50, 100), (100, 200), (200, 350), (350, 600)]:
        s = (E[m] >= lo) & (E[m] < hi)
        if s.any():
            print(f"  {lo:3d}-{hi:3d} meV: four-magnon share of the total rate: median {np.median(share[s]):.3%}")


if __name__ == "__main__":
    main()
