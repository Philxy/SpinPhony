"""
PRB figure: magnon (left) and phonon (right) band structures of bcc Fe (top) and fcc Ni (bottom) along high-symmetry paths, coloured by the lifetime
gamma (default; --tau: lifetime 1/gamma) of the magnon-phonon channel, red = high scattering rate (number-conserving, no ph-ph, no relativistic channel).

    python python/pub_bands_rates.py [RUN_Fe RUN_Ni] [--out Outputs/rates_pub/bands_tau] [--size 17 9.5]

Default runs: N = 40, broadening 0.4 of Outputs/convergence/conv_20261110. The grid values (energy per branch, log10 gamma per branch) are interpolated onto the path
(cubic for magnon E, linear for phonon E and log10 gamma; branches are the energy-sorted modes of the files, so crossings are not resolved).
q of path_lifetimes.csv are the grid coordinates i/N of the primitive reciprocal basis (index i fastest). bcc Fe: path Gamma-H-N-Gamma-P-H (primitive basis
from Inputs/bccFe/grid_40x40x40.h5). fcc Ni: Gamma-X-W-K-Gamma-L in the standard primitive basis a1=(0,1,1)a/2, a2=(1,0,1)a/2, a3=(1,1,0)a/2; the mesh file of Ni is
not needed but the basis is checked by the equivalence of the three X points and of the L points in the data (printed).
"""
import argparse
import os
import re
import sys
import numpy as np
import h5py
import matplotlib.pyplot as plt
from matplotlib import font_manager, colors as mcolors
from matplotlib.collections import LineCollection
from scipy.ndimage import map_coordinates
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conv_common as cc

serif = [f for f in ("Times New Roman", "Nimbus Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif") if any(f == x.name for x in font_manager.fontManager.ttflist)]
plt.rcParams.update({
    "text.usetex": False, "font.family": "serif", "font.serif": serif or ["serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 8.0, "legend.fontsize": 6.5, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
    "axes.linewidth": 0.65, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": False, "ytick.minor.visible": True, "xtick.major.size": 3.2, "ytick.major.size": 3.2,
    "ytick.minor.size": 1.8, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "ytick.minor.width": 0.45,
    "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
CM = 2.54
NAME = {"bccFe": "bcc Fe", "fccNi": "fcc Ni"}
_C = "Outputs/convergence/conv_20261110"

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="*", default=[f"{_C}/bccFe_N40_s0.4", f"{_C}/fccNi_N40_s0.4"])
ap.add_argument("--out", default=None)
ap.add_argument("--size", type=float, nargs=2, default=[17.0, 9.5], metavar=("W_CM", "H_CM"))
ap.add_argument("--npath", type=int, default=200, help="points per path segment")
ap.add_argument("--cmap", default="rainbow")
ap.add_argument("--tau", action="store_true", help="colour by the lifetime tau = 1/gamma instead of the scattering rate gamma")
a = ap.parse_args()
a.out = a.out or ("Outputs/rates_pub/bands_tau" if a.tau else "Outputs/rates_pub/bands_gamma")
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

B_FE = None
B_NI = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], float)   # reciprocal vectors of the standard fcc primitive basis (2 pi / a)
SPECIAL_NI = {"$\\Gamma$": (0, 0, 0), "X": (0.5, 0, 0.5), "W": (0.5, 0.25, 0.75), "K": (0.375, 0.375, 0.75), "L": (0.5, 0.5, 0.5)}
PATH_NI = ["$\\Gamma$", "X", "W", "$\\Gamma$", "L"]


def fe_special(h5):
    """bcc special points as fractional coordinates of the primitive basis of the mesh file"""
    with h5py.File(h5) as f:
        B = np.array(f["reciprocal_lattice"])
    V = abs(np.linalg.det(np.linalg.inv(B).T))
    alen = (2.0 * V) ** (1.0 / 3.0)
    frac = lambda c: (np.array(c, float) / alen) @ np.linalg.inv(B)
    global B_FE
    B_FE = B
    return {"$\\Gamma$": frac((0, 0, 0)), "H": frac((1, 0, 0)), "N": frac((.5, .5, 0)), "P": frac((.5, .5, .5))}


def build_path(mat):
    if mat == "bccFe":
        sp = fe_special("Inputs/bccFe/grid_40x40x40.h5")
        names = ["$\\Gamma$", "H", "P", "$\\Gamma$", "N"]
    else:
        sp = {k: np.array(v, float) for k, v in SPECIAL_NI.items()}
        names = PATH_NI
    return sp, names


class Grid:
    def __init__(self, d, N):
        self.N = N
        self.E, self.lg = {}, {}
        for particle, nb in (("magnon", 1), ("phonon", 3)):
            p = d[d.particle == particle]
            self.E[particle], self.lg[particle] = [], []
            for b in range(nb):
                q = p[p.branch == b].sort_values("q_idx")
                cubeE = np.zeros((N, N, N)); cubeG = np.zeros((N, N, N))
                idx = q.q_idx.to_numpy(int)
                i, j, k = idx % N, (idx // N) % N, idx // (N * N)
                g = np.log10(np.maximum(q.gamma_mp.to_numpy(float), 1e-9))
                cubeE[i, j, k] = q.energy_meV.to_numpy(float)
                cubeG[i, j, k] = g
                # Gamma: gamma = 0 there -> mean of the six neighbours
                nbr = [cubeG[(1) % N, 0, 0], cubeG[N - 1, 0, 0], cubeG[0, 1, 0], cubeG[0, N - 1, 0], cubeG[0, 0, 1], cubeG[0, 0, N - 1]]
                cubeG[0, 0, 0] = np.mean(nbr)
                self.E[particle].append(cubeE); self.lg[particle].append(cubeG)

    def at(self, particle, frac):
        c = (np.asarray(frac) * self.N).T
        E = [map_coordinates(cb, c, order=3 if particle == "magnon" else 1, mode="grid-wrap") for cb in self.E[particle]]   # linear for phonons: no overshoot at crossings
        G = [map_coordinates(cb, c, order=1, mode="grid-wrap") for cb in self.lg[particle]]
        return E, G

    def check_points(self, sp, mat):
        """equivalence of symmetry-equivalent points (basis check): printed energies of the highest phonon branch / magnon"""
        pts = ({"X": [(.5, 0, .5), (0, .5, .5), (.5, .5, 0)], "L": [(.5, .5, .5)], "(.5,0,0) (control)": [(.5, 0, 0)]} if mat == "fccNi" else {})
        for nm, lst in pts.items():
            vals = []
            for f in lst:
                Em, _ = self.at("magnon", np.array([f]))
                Ep, _ = self.at("phonon", np.array([f]))
                vals.append((float(Em[0][0]), [float(e[0]) for e in Ep]))
            print(f"  {mat} {nm}: magnon E / phonon E:", "; ".join(f"{m:.2f} / {[round(x, 2) for x in p]}" for m, p in vals))


def grid_steps(A, Bp, N, nmax=400):
    """number of grid points along A->B that lie exactly on the N grid (all fractional coordinates multiples of 1/N)"""
    d = np.rint((np.array(Bp) - np.array(A)) * N * 8) / 8.0                     # tolerate coordinates like 1/4, 3/8 on N = 40
    di = np.rint(d).astype(int)
    if not np.allclose(d, di, atol=1e-6):
        return None
    g = int(np.gcd.reduce(np.abs(di[di != 0]))) if (di != 0).any() else 1
    return g


def path_frac(sp, names, npt, Bm):
    segs, xs, ticks, x0 = [], [], [(0.0, names[0])], 0.0
    for na, nb in zip(names[:-1], names[1:]):
        A, B = np.array(sp[na], float), np.array(sp[nb], float)
        t = np.linspace(0, 1, npt)
        segs.append(A[None] + t[:, None] * (B - A)[None])
        L = np.linalg.norm((B - A) @ Bm)                 # cartesian length of the segment
        xs.append(x0 + t * L)
        x0 += L
        ticks.append((x0, nb))
    return segs, xs, ticks, x0


data = []
for r in a.runs:
    mat = re.match(r"^(bccFe|fccNi)", os.path.basename(r.rstrip("/"))).group(1)
    d = cc.load_run(r)
    data.append((mat, d, int(round(d.q_idx.nunique() ** (1 / 3)))))

fig, axs = plt.subplots(len(data), 2, figsize=(a.size[0] / CM, a.size[1] / CM), squeeze=False)
for i, (mat, d, N) in enumerate(data):
    sp, names = build_path(mat)
    G = Grid(d, N)
    G.check_points(sp, mat)
    Bm = B_FE if mat == "bccFe" else B_NI
    segs, xs, ticks, xend = path_frac(sp, names, a.npath, Bm)
    # phonons: no interpolation, only the grid points that lie exactly on the path (interpolating energy-sorted branches rings at crossings)
    segs_g, xs_g, x0g = [], [], 0.0
    for na, nb in zip(names[:-1], names[1:]):
        A_, B_ = np.array(sp[na], float), np.array(sp[nb], float)
        g = grid_steps(A_, B_, N)
        n_pt = (g + 1) if g and g >= 4 else a.npath
        t = np.linspace(0, 1, n_pt)
        segs_g.append(A_[None] + t[:, None] * (B_ - A_)[None])
        L = np.linalg.norm((B_ - A_) @ Bm)
        xs_g.append(x0g + t * L); x0g += L
    print(f"  {mat}: points per segment (phonons): {[len(x) for x in xs_g]}")
    for j, particle in enumerate(("magnon", "phonon")):
        ax = axs[i, j]
        lines, vals = [], []
        for seg, x in zip(*((segs, xs) if particle == "magnon" else (segs_g, xs_g))):
            E, Lg = G.at(particle, seg)
            if particle == "phonon":      # shape-preserving curve through the exact grid values (no overshoot at crossings)
                xd = np.linspace(x[0], x[-1], a.npath)
                E = [PchipInterpolator(x, e)(xd) for e in E]
                Lg = [PchipInterpolator(x, g_)(xd) for g_ in Lg]
                x = xd
            for e, lg in zip(E, Lg):
                pts = np.column_stack([x, e])
                lines.append(np.stack([pts[:-1], pts[1:]], axis=1))
                vals.append((-0.5 if a.tau else 0.5) * (lg[:-1] + lg[1:]))      # log10 tau[ps] = -log10 gamma, else log10 gamma[1/ps]
        lc = LineCollection(np.concatenate(lines), array=np.concatenate(vals), cmap=a.cmap, linewidths=1.5, capstyle="butt")
        ax.add_collection(lc)
        ax.autoscale()
        ax.set_xlim(0, xend)
        ax.set_ylim(0, None)
        for xt, _ in ticks[1:-1]:
            ax.axvline(xt, color="0.75", lw=0.5, zorder=0)
        ax.set_xticks([t[0] for t in ticks]); ax.set_xticklabels([t[1] for t in ticks])
        ax.set_ylabel(f"{'Magnon' if j == 0 else 'Phonon'} energy (meV)")
        cb = fig.colorbar(lc, ax=ax, pad=0.015, fraction=0.06)
        lo_, hi_ = np.ceil(lc.get_array().min()), np.floor(lc.get_array().max())
        ticks_ = np.arange(lo_, hi_ + 1)
        cb.set_ticks(ticks_)
        cb.set_ticklabels([rf"$10^{{{int(t)}}}$" for t in ticks_])
        cb.set_label(r"Lifetime $\tau$ (ps)" if a.tau else r"Scattering rate $\gamma$ (ps$^{-1}$)", fontsize=7.0)
        cb.ax.tick_params(labelsize=6.5, length=2.5)
        ax.text(0.04, 0.95, f"({'abcd'[2 * i + j]}) {NAME[mat]}", transform=ax.transAxes, va="top", ha="left", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
fig.tight_layout(pad=0.3, w_pad=0.8, h_pad=0.6)
fig.savefig(a.out + ".pdf"); fig.savefig(a.out + ".png", dpi=300)
print("wrote", a.out)
