"""
Spectral decomposition of G_mp (analogue of the Eliashberg function): which phonon energies carry the magnon-phonon energy transfer.

    python python/pub_Gmp_spectral.py [RUN_Fe RUN_Ni] [--T 300] [--bin 1.0] [--out Outputs/rates_pub/Gmp_spectral] [--size 8.6 8.0]

G_mp = (1/N_q) sum_modes E gamma_mp dn_BE/dT (conv_common.compute_Gmp). Every phonon mode contributes c_i = E_i gamma_i dn/dT(E_i, T) / N_q (scaled to W m^-3 K^-1);
the figure shows the density of these contributions in phonon energy, g(E) = sum_i c_i delta(E - E_i) in bins of --bin meV (linear y, units 1e16 W m^-3 K^-1 per meV),
so that the integral over E is G_mp(T), and (right axis) the cumulative fraction G_mp(<E)/G_mp. Default runs: N = 40, broadening 0.4, magnon-phonon channel.
"""
import argparse
import os
import re
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conv_common as cc
import phph

serif = [f for f in ("Times New Roman", "Nimbus Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif") if any(f == x.name for x in font_manager.fontManager.ttflist)]
plt.rcParams.update({
    "text.usetex": False, "font.family": "serif", "font.serif": serif or ["serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 8.0, "legend.fontsize": 6.5, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
    "axes.linewidth": 0.65, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True, "xtick.major.size": 3.2, "ytick.major.size": 3.2,
    "xtick.minor.size": 1.8, "ytick.minor.size": 1.8, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45, "ytick.minor.width": 0.45, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
CM = 2.54
NAME = {"bccFe": "bcc Fe", "fccNi": "fcc Ni"}
COL = {"bccFe": "#1D4E89", "fccNi": "#C85A32"}
_C = "Outputs/convergence/conv_20261110"
MESH = {"bccFe": "Inputs/bccFe/grid_40x40x40.h5", "fccNi": "Inputs/fccNi/combined_40x40x40_fccNi.h5"}
C_T, C_L = "#1D4E89", "#D9A400"


def longitudinal(mesh, q_idx, branch):
    """True where |e.q^|^2 > 0.5 (NaN-safe: Gamma -> False, flagged by the second return value)"""
    h = phph.harmonic_from_h5(mesh)
    fold = h.q_int / h.mesh
    fold = fold - np.round(fold)
    Q = (2 * np.pi * fold @ h.B)[q_idx]
    qn = np.linalg.norm(Q, axis=1)
    e = h.eig[q_idx, branch].real
    fl = np.where(qn > 1e-9, (e * Q).sum(1) ** 2 / np.maximum(qn, 1e-12) ** 2, np.nan)
    return fl > 0.5, np.isfinite(fl)

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="*", default=[f"{_C}/bccFe_N40_s0.4", f"{_C}/fccNi_N40_s0.4"])
ap.add_argument("--T", type=float, default=300.0)
ap.add_argument("--bin", type=float, default=1.0, help="energy bin width in meV")
ap.add_argument("--out", default="Outputs/rates_pub/Gmp_spectral")
ap.add_argument("--size", type=float, nargs=2, default=[8.6, 8.0], metavar=("W_CM", "H_CM"))
ap.add_argument("--pol", action="store_true", help="split the contribution into transverse / longitudinal phonons (|e.q^|^2 > 0.5 = longitudinal, eigenvectors from the mesh file; needs Inputs/<material mesh>)")
ap.add_argument("--no_cumulative", action="store_true")
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

fig, axs = plt.subplots(len(a.runs), 1, figsize=(a.size[0] / CM, a.size[1] / CM), sharex=True, squeeze=False)
emax = 0.0
rows = []
for i, r in enumerate(a.runs):
    mat = re.match(r"^(bccFe|fccNi)", os.path.basename(r.rstrip("/"))).group(1)
    d = cc.load_run(r)
    N = d.q_idx.nunique()
    p = d[(d.particle == "phonon") & (d.energy_meV > 0)]
    E, gam = p.energy_meV.to_numpy(float), p.gamma_mp.to_numpy(float)
    G_cell, G = cc.compute_Gmp(E, gam, np.ones_like(E), a.T, N, cc.CELL_VOLUME[mat])
    c = np.where(np.isfinite(gam), gam, 0.0) * E * cc.dn_dT(E, a.T) / N                 # meV/(ps K)/cell per mode
    c = c * (G / G_cell)                                                                  # -> W m^-3 K^-1 per mode
    edges = np.arange(0.0, E.max() + a.bin, a.bin)
    h, _ = np.histogram(E, bins=edges, weights=c)
    ctr = 0.5 * (edges[1:] + edges[:-1])
    ax = axs[i, 0]
    have_pol = a.pol and os.path.exists(MESH[mat])
    if a.pol and not have_pol:
        print(f"{mat}: mesh file {MESH[mat]} not found -> no polarisation split for this panel")
    if have_pol:
        isL, okq = longitudinal(MESH[mat], p.q_idx.to_numpy(int), p.branch.to_numpy(int))
        hL, _ = np.histogram(E[isL & okq], bins=edges, weights=c[isL & okq])
        hT, _ = np.histogram(E[~isL & okq], bins=edges, weights=c[~isL & okq])
        ax.bar(ctr, hT / a.bin / 1e16, width=a.bin, color=C_T, lw=0, zorder=2, label="Transverse")
        ax.bar(ctr, hL / a.bin / 1e16, width=a.bin, bottom=hT / a.bin / 1e16, color=C_L, lw=0, zorder=2, label="Longitudinal")
        print(f"{mat}: share of G_mp: transverse {hT.sum() / h.sum():.3f}, longitudinal {hL.sum() / h.sum():.3f}")
        ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.88, 0.99), handlelength=1.2, borderaxespad=0.2, labelspacing=0.25)
    else:
        ax.bar(ctr, h / a.bin / 1e16, width=a.bin, color=COL[mat], alpha=0.85, lw=0, zorder=2)
    ax.set_ylabel(r"$g(E)$ ($10^{16}$ W m$^{-3}$ K$^{-1}$ meV$^{-1}$)", fontsize=7.2)
    ax.set_ylim(0, 1.32 * (h / a.bin / 1e16).max())          # headroom for the labels
    ax.text(0.04, 0.95, f"({'ab'[i]}) {NAME[mat]}, {a.T:g} K", transform=ax.transAxes, va="top", ha="left")
    ax.text(0.04, 0.80, rf"$G_{{\mathrm{{mp}}}}={G / 1e16:.3f}\times10^{{16}}$ W m$^{{-3}}$ K$^{{-1}}$", transform=ax.transAxes, va="top", ha="left", fontsize=6.5)
    if not a.no_cumulative:
        ax2 = ax.twinx()
        ax2.plot(edges[1:], np.cumsum(h) / h.sum(), color="#2D3748", lw=0.9, ls="--", zorder=3)
        ax2.set_ylim(0, 1.32)
        ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax2.set_ylabel(r"$G_{\mathrm{mp}}(<E)/G_{\mathrm{mp}}$", fontsize=7.2)
        ax2.minorticks_on()
    emax = max(emax, E.max())
    top = edges[np.argmax(h)]
    half = edges[1:][np.searchsorted(np.cumsum(h) / h.sum(), 0.5)]
    rows.append((mat, G, ctr[np.argmax(h)], half))
for ax in axs[:, 0]:
    ax.set_xlim(0, emax * 1.01)
axs[-1, 0].set_xlabel("Phonon energy $E$ (meV)")
fig.tight_layout(pad=0.3, h_pad=0.6)
fig.savefig(a.out + ".pdf"); fig.savefig(a.out + ".png", dpi=300)
for mat, G, pk, half in rows:
    print(f"{mat}: G_mp = {G:.3e} W/m3/K, spectral peak at {pk:.1f} meV, half of G_mp below {half:.1f} meV")
print("wrote", a.out)
