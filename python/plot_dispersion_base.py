"""Base dispersion graph for a schematic figure: bcc Fe magnon (red) and phonon (blue) dispersion along one high-symmetry
segment starting at Gamma (Gamma-H of Inputs/bccFe/band.h5), with no path labels and no tick values.
Magnons: LSWT eps(q) = S sum_j J_ij (1 - cos q.r_ij), S = 1.1, Inputs/bccFe/Fe_Jij_scaled.csv (matches the production 40^3 run to 0.01 meV).
Phonons: band.h5 frequencies (THz -> meV).
Versions: true scale, and magnons scaled so that their maximum is SCALE x the phonon maximum.
Output: Outputs/paper_JXC/schematic/dispersion_base_{true,scaled}.{pdf,png,svg}
"""
import numpy as np, pandas as pd, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, SCALE = "Outputs/paper_JXC/schematic", 1.6
LW = {"true": 0.8, "half": 1.5, "half_narrow": 1.5, "half_narrow_shaded": 1.5, "scaled": 2.0}
MAG, PHON = "#C85A32", "#1D4E89"          # the paper's magnon / phonon colours (plot_dynamics_triple.py)
f = h5py.File("Inputs/bccFe/band.h5"); n = int(f["segment_nqpoint"][0])
qf = f["q_positions"][:n]; B = f["reciprocal_lattice"][:] * 2 * np.pi; q = qf @ B
k = np.linalg.norm(q - q[0], axis=1)
ph = np.sort(f["frequencies"][:n] * 4.135667696, axis=1)
J = pd.read_csv("Inputs/bccFe/Fe_Jij_scaled.csv"); r = J[["x", "y", "z"]].to_numpy() * 2.8665
mg = 1.1 * (J.J.to_numpy() * (1 - np.cos(q @ r.T))).sum(1)
print(f"phonon max {ph.max():.1f} meV, magnon max on segment {mg.max():.1f} meV")

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 9})
for tag, fac, w in (("true", 1.0, 3.0), ("half", 0.5, 3.0), ("half_narrow", 0.5, 2.0), ("half_narrow_shaded", 0.5, 2.0), ("scaled", SCALE * ph.max() / mg.max(), 3.0)):
    fig, ax = plt.subplots(figsize=(w, 2.4), layout="constrained")
    if tag.endswith("shaded"):
        ax.axhspan(0, ph.max(), color="#E8B04A", alpha=0.18, lw=0, zorder=0)   # same window colour as schematic_b
    ax.plot(k, mg * fac, color=MAG, lw=LW[tag], zorder=3)
    for b in range(3):
        ax.plot(k, ph[:, b], color=PHON, lw=LW[tag])
    ax.set_xlim(0, k[-1]); ax.set_ylim(0, 1.05 * max((mg * fac).max(), ph.max()))
    ax.set_xticks([0]); ax.set_xticklabels([r"$\Gamma$"]); ax.set_yticks([])
    ax.set_xlabel(r"Wave vector $k$"); ax.set_ylabel("Energy")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{OUT}/dispersion_base_{tag}.{ext}", dpi=300, transparent=(ext != "png"))
    plt.close(fig); print(tag, "magnon factor", round(fac, 4))
