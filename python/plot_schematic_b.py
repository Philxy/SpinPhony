"""Schematic panel (b), 'microscopic Boltzmann picture', drawing elements only (text is added later by hand).
Base: bcc Fe dispersion along Gamma-H (as python/plot_dispersion_base.py, magnons x MAG_SCALE).
Elements:
  1. exchange-striction cascade: arcs down the magnon branch, each energy step ~ a phonon energy (magnon number conserved),
     each step with a short wavy phonon-colored line for the emitted phonon
  2. low-k bottleneck: glow on the magnon branch near Gamma
  3. relativistic window: shaded strip 0 < E < max phonon energy, two magnons -> one phonon (dots + arrows)
  4. three-phonon loop on the phonon branch
Output: Outputs/paper_JXC/schematic/schematic_b.{pdf,png,svg}
"""
import numpy as np, pandas as pd, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Arc

OUT, MAG_SCALE, LW = "Outputs/paper_JXC/schematic", 0.3, 1.0
STEP = 0.8          # cascade energy step in units of the phonon cutoff (exaggerated: physically each step <= cutoff)
MAG, PH, REL = "#C85A32", "#1D4E89", "#E8B04A"
f = h5py.File("Inputs/bccFe/band.h5"); n = int(f["segment_nqpoint"][0])
q = f["q_positions"][:n] @ (f["reciprocal_lattice"][:] * 2 * np.pi)
k = np.linalg.norm(q - q[0], axis=1); k /= k[-1]
ph = np.sort(f["frequencies"][:n] * 4.135667696, axis=1)
J = pd.read_csv("Inputs/bccFe/Fe_Jij_scaled.csv"); r = J[["x", "y", "z"]].to_numpy() * 2.8665
mg = MAG_SCALE * 1.1 * (J.J.to_numpy() * (1 - np.cos(q @ r.T))).sum(1)
PMAX = ph.max(); E = lambda x: np.interp(x, k, mg)                    # magnon energy at normalized k
imax = int(np.argmax(mg))

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 8})
fig, ax = plt.subplots(figsize=(2.25, 1.8), layout="constrained")
ymax = 1.08 * mg.max()

# 3. relativistic window (behind everything)
ax.axhspan(0, PMAX, color=REL, alpha=0.18, lw=0, zorder=0)

ax.plot(k, mg, color=MAG, lw=LW, zorder=2)
for b in range(3):
    ax.plot(k, ph[:, b], color=PH, lw=LW, zorder=2)

# 1. cascade: start high on the branch, step down by ~0.8 PMAX per emission until the bottleneck region
x, steps = k[imax] * 0.93, []
while E(x) - STEP * PMAX > 1.15 * PMAX:
    target = E(x) - STEP * PMAX
    xn = np.interp(target, mg[:imax], k[:imax]); steps.append((x, xn)); x = xn
for x0, x1 in steps:
    ax.add_patch(FancyArrowPatch((x0, E(x0)), (x1, E(x1)), connectionstyle="arc3,rad=0.5", arrowstyle="-|>",
                                 mutation_scale=5, lw=0.7, color=MAG, zorder=4))
    xm, ym = 0.5 * (x0 + x1), 0.5 * (E(x0) + E(x1))                    # emitted phonon: short wavy line to the right
    t = np.linspace(0, 1, 60); ax.plot(xm + 0.012 + 0.07 * t, ym - 0.07 * ymax * t + 0.012 * ymax * np.sin(2 * np.pi * 3 * t),
                                       color=PH, lw=0.6, zorder=4)
    ax.plot(x0, E(x0), "o", ms=2.2, color=MAG, zorder=5)

# 2. bottleneck glow near Gamma along the branch
xs = np.linspace(0.0, steps[-1][1] * 1.05, 40); xd = np.linspace(0.02, steps[-1][1], 9)
for w, a in ((6, 0.06), (4, 0.10), (2.4, 0.18)):
    ax.plot(xs, E(xs), color=MAG, lw=w, alpha=a, solid_capstyle="round", zorder=1)

# 3b. two low-k magnons -> one phonon inside the window
xa, xb = np.interp([0.1 * PMAX, 0.55 * PMAX], mg[:imax], k[:imax])
ilo = int(np.argmax(ph[:, 0]))                                        # lowest phonon branch, rising part
xp = np.interp(E(xa) + E(xb), ph[:ilo + 1, 0], k[:ilo + 1])
for xx, rad in ((xa, 0.15), (xb, -0.55)):
    ax.plot(xx, E(xx), "o", ms=2.8, mfc=REL, mec=MAG, mew=0.6, zorder=6)
    ax.add_patch(FancyArrowPatch((xx, E(xx)), (xp, E(xa) + E(xb)), connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                 mutation_scale=5, lw=0.6, color="#8A6D1F", zorder=6))
ax.plot(xp, E(xa) + E(xb), "o", ms=2.8, color=PH, zorder=6)

# 4. three-phonon scattering: open circular arrow above the phonon plateau (drawn in axes-fraction coordinates so it is round)
cx, cy, rr = 0.78, 0.45 * PMAX / ymax, 0.045
asp = fig.get_size_inches()[0] / fig.get_size_inches()[1]
th = np.deg2rad(np.linspace(80, 330, 120))
from matplotlib.path import Path
pts = np.column_stack([cx + rr * np.cos(th), cy + rr * asp * np.sin(th)])
ax.add_patch(FancyArrowPatch(path=Path(pts), arrowstyle="-", color=PH, lw=0.9,
                             shrinkA=0, shrinkB=0, transform=ax.transAxes, zorder=4))

# phonon cutoff
ax.axhline(PMAX, color="0.25", lw=0.6, ls=(0, (1, 1.5)), zorder=3)

ax.set_xlim(0, 1); ax.set_ylim(0, ymax)
ax.set_xticks([]); ax.set_yticks([])
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for ext in ("pdf", "png", "svg"):
    fig.savefig(f"{OUT}/schematic_b.{ext}", dpi=300, transparent=(ext != "png"))
print(len(steps), "cascade steps")
