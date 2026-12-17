"""
Four-magnon (magnon-magnon) RTA rates of bcc Fe across the Brillouin zone (magmag_rates.csv of SpinPhony --magmag or of
python/test_magmag.py).

  python python/plot_magmag_rates.py --csv Outputs/magmag_dev/test40/magmag_rates.csv --label "40^3" \
         --cmp Outputs/magmag_dev/test12/magmag_rates.csv:12^3 Outputs/magmag_dev/test20/magmag_rates.csv:20^3 --out Outputs/magmag_dev/plots

Figures (PRB column width, PDF + PNG, style of python/plot_Gmp_rel_paper.py):
  magmag_rates_bz      (a) magnon dispersion along G-H-N-G-P-H (grid points on the lines), (b) gamma_mm along the same path for every
                       grid in --csv/--cmp, (c) gamma_mm vs magnon energy over the whole BZ
  magmag_rates_plane   gamma_mm in the k_z = 0 plane (log colour scale), main grid
"""
import argparse
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from plot_Gmp_rel_paper import save, style

COL = 3.375


def load(csv):
    d = np.genfromtxt(csv, delimiter=",", names=True, skip_header=1)
    with open(csv) as fh:
        head = fh.readline().strip()
    return d, head


def ws_fold(f, Bm):
    """cartesian k of the fractional points f folded into the Wigner-Seitz cell (minimal |k| among the 27 nearest images)"""
    f = f - np.round(f)
    best = None
    for n in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij")).reshape(3, -1).T:
        k = (f + n) @ Bm
        if best is None:
            best = k
        else:
            m = np.linalg.norm(k, axis=1) < np.linalg.norm(best, axis=1) - 1e-12
            best[m] = k[m]
    return best


def path_points(d, Bm, a_cart, tol=1e-6):
    """grid points of the csv on the straight segments G-H-N-G-P-H (cartesian, units 2 pi / a), in path order (WS-folded points and
    all their lattice images within one reciprocal-lattice shell)"""
    labels = ["$\\Gamma$", "H", "N", "$\\Gamma$", "P", "H"]
    K = np.array([[0, 0, 0], [0, 0, 1], [0.5, 0.5, 0], [0, 0, 0], [0.5, 0.5, 0.5], [0, 0, 1]], float) * (2 * np.pi / a_cart)
    f_all = np.vstack([d["qx"], d["qy"], d["qz"]]).T
    k0 = ws_fold(f_all, Bm)
    imgs = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij")).reshape(3, -1).T @ Bm
    xs, idx, ticks = [], [], [0.0]
    x0 = 0.0
    for s in range(len(K) - 1):
        A, B = K[s], K[s + 1]
        L = np.linalg.norm(B - A)
        u = (B - A) / L
        found = {}
        for G in imgs:
            k = k0 + G
            t = (k - A) @ u
            perp = np.linalg.norm(k - A - np.outer(t, u), axis=1)
            m = (perp < tol * L) & (t > -tol * L) & (t < L * (1 + tol))
            for j, tt in zip(np.nonzero(m)[0], t[m]):
                found[round(float(tt), 9)] = j
        for tt in sorted(found):
            xs.append(x0 + tt)
            idx.append(found[tt])
        x0 += L
        ticks.append(x0)
    return np.array(xs), np.array(idx), ticks, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--cmp", nargs="*", default=[], help="csv:label of coarser grids")
    ap.add_argument("--h5", default="Inputs/bccFe/grid_12x12x12.h5", help="mesh file for the reciprocal lattice")
    ap.add_argument("--out", default="Outputs/magmag_dev/plots")
    a = ap.parse_args()
    style()
    with h5py.File(a.h5) as f:
        rec = f["reciprocal_lattice"][:]
    Bm = rec * 2 * np.pi
    a_cart = 1.0 / rec[0, 0] if abs(rec[0, 0]) > 0 else 1.0                 # bcc: rows (1,1,0)/a, ...
    sets = [(a.csv, a.label)] + [tuple(c.split(":", 1)) for c in a.cmp]
    data = [(load(c)[0], lab, load(c)[1]) for c, lab in sets]
    print(data[0][2])

    fig, axs = plt.subplots(3, 1, figsize=(COL, 6.4), gridspec_kw=dict(height_ratios=[1, 1.2, 1.2]))
    cols = ["k", "tab:blue", "tab:orange", "tab:green"]
    for n, (d, lab, _) in enumerate(data):
        xs, idx, ticks, labels = path_points(d, Bm, a_cart)
        if n == 0:
            axs[0].plot(xs, d["energy_meV"][idx], "-", color="k", lw=1.0)
            axs[0].set_ylabel(r"$\epsilon_{\mathbf{k}}$ (meV)")
        g = d["gamma_mm_ps1"][idx]
        m = g > 0
        axs[1].semilogy(xs[m], g[m], ["-", "o-", "s--", "^:"][n % 4], color=cols[n % 4], ms=[0, 2.4, 1.6, 1.6][n % 4],
                        lw=1.0 if n == 0 else 0.7, mfc="none" if n > 1 else None, label=lab)
        for ax in axs[:2]:
            for t in ticks:
                ax.axvline(t, color="0.75", lw=0.5, zorder=0)
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels)
            ax.set_xlim(ticks[0], ticks[-1])
        gm = d["gamma_mm_ps1"]
        mm = gm > 0
        axs[2].loglog(d["energy_meV"][mm], gm[mm], [".", "o", "s", "^"][n % 4], color=cols[n % 4], ms=1.0 if n == 0 else 1.8,
                      alpha=0.5 if n == 0 else 0.8, mfc="none" if n > 0 else None, mew=0.4, label=lab, rasterized=True)
    axs[1].set_ylabel(r"$\gamma^{\mathrm{mm}}_{\mathbf{k}}$ (ps$^{-1}$)")
    axs[1].legend(frameon=False, fontsize=6, loc="lower right")
    axs[2].set_xlabel(r"magnon energy $\epsilon_{\mathbf{k}}$ (meV)")
    axs[2].set_ylabel(r"$\gamma^{\mathrm{mm}}_{\mathbf{k}}$ (ps$^{-1}$)")
    leg = axs[2].legend(frameon=False, fontsize=6, markerscale=5, loc="lower right")
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    for ax, l in zip(axs, "abc"):
        ax.text(0.02, 0.9, f"({l})", transform=ax.transAxes, fontsize=8)
    fig.tight_layout(h_pad=0.4)
    save(fig, a.out, "magmag_rates_bz")

    # ---- k_z = 0 plane of the main grid
    d = data[0][0]
    f = np.vstack([d["qx"], d["qy"], d["qz"]]).T
    k = ws_fold(f, Bm)
    sel = np.abs(k[:, 2]) < 1e-8
    fig, ax = plt.subplots(figsize=(COL, 2.9))
    kx, ky, g = k[sel, 0] * a_cart / (2 * np.pi), k[sel, 1] * a_cart / (2 * np.pi), d["gamma_mm_ps1"][sel]
    pos = g > 0
    # the bcc mesh fills the k_z = 0 plane on a checkerboard: triangulate the occupied sites (Gamma, gamma = 0, left out)
    sc = ax.tripcolor(kx[pos], ky[pos], g[pos], shading="gouraud", cmap="viridis", norm=LogNorm(), rasterized=True)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$k_x$ ($2\pi/a$)")
    ax.set_ylabel(r"$k_y$ ($2\pi/a$)")
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label(r"$\gamma^{\mathrm{mm}}_{\mathbf{k}}$ (ps$^{-1}$)")
    # BZ boundary of bcc in the k_z = 0 plane: square |kx| + |ky| = 1
    ax.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], "-", color="0.4", lw=0.6)
    ax.set_title(data[0][1], fontsize=7)
    fig.tight_layout()
    save(fig, a.out, "magmag_rates_plane")


if __name__ == "__main__":
    main()
