"""
fcc Ni magnon dispersion along Gamma-X-W-K-Gamma-L from the SpinPhony Jij files, evaluated with the code's formula
    eps(q) = S_code * sum_j J_code [1 - cos(q . R_j)],   S_code = 0.3 (cluster Ni meshes: moment 0.6 mu_B), no anisotropy.
Compares the new SPR-KKR input (Inputs/fccNi/Ni_JXC_Jij.csv, python/convert_Ni_JXC.py) with the old one
(Inputs/fccNi/old_from_cluster/Ni_Jij_scaled_doubled.csv) and the experimental points of python/plot_bandstructure_Ni_Fe.py
(x in units of 2pi/a along Gamma-X and Gamma-L).
    python3 python/plot_Ni_JXC_dispersion.py
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from plot_bandstructure_Ni_Fe import GammaX, GammaL, parse_xy

A = 3.524
S_CODE = 0.3
OUT = "Outputs/paper/Ni_magnon_dispersion_JXC"
FILES = {"SPR-KKR (new)": ("Inputs/fccNi/Ni_JXC_Jij.csv", "#C85A32", "-"),
         "old input": ("Inputs/fccNi/old_from_cluster/Ni_Jij_scaled_doubled.csv", "0.55", "--")}
# high-symmetry points in units of 2pi/a (cartesian)
PTS = {"G": (0, 0, 0), "X": (0, 1, 0), "W": (0.5, 1, 0), "K": (0.75, 0.75, 0), "L": (0.5, 0.5, 0.5)}
PATH = ["G", "X", "W", "K", "G", "L"]
LAB = {"G": r"$\Gamma$"}


def path(npts=200):
    qs, xs, ticks, x0 = [], [], [0.0], 0.0
    for a, b in zip(PATH[:-1], PATH[1:]):
        pa, pb = np.array(PTS[a], float), np.array(PTS[b], float)
        L = np.linalg.norm(pb - pa)
        t = np.linspace(0, 1, npts)
        qs.append(pa + t[:, None] * (pb - pa)); xs.append(x0 + t * L)
        x0 += L; ticks.append(x0)
    return np.vstack(qs) * 2 * np.pi / A, np.concatenate(xs), ticks


def eps(qc, f):
    d = np.loadtxt(f, delimiter=",", skiprows=1)
    R, J = d[:, :3] * A, d[:, 3]
    return S_CODE * ((1 - np.cos(qc @ R.T)) * J).sum(1), R, J


def main():
    qc, x, ticks = path()
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.375, 2.4))
    rows = []
    for lab, (f, c, ls) in FILES.items():
        e, R, J = eps(qc, f)
        ax.plot(x, e, color=c, ls=ls, lw=1.3, label=lab)
        # spin-wave stiffness from small q along Gamma-X: D = S_code/2 * sum J R_x^2 (cubic)
        D = S_CODE * 0.5 * (J * R[:, 0] ** 2).sum()
        rows.append((lab, D, *[eps(np.array(PTS[p], float)[None] * 2 * np.pi / A, f)[0][0] for p in "XWKL"]))
        np.savetxt(f"{OUT}_{'new' if 'new' in lab else 'old'}.csv", np.c_[x, e], delimiter=",", header="x_2pi_over_a,E_meV",
                   comments="")
    gx, gl = parse_xy(GammaX), parse_xy(GammaL)
    xL0 = ticks[4]
    ax.scatter(gx[:, 0], gx[:, 1], s=9, facecolor="none", edgecolor="k", lw=0.6, label="exp.", zorder=3)
    ax.scatter(xL0 - gl[:, 0], gl[:, 1], s=9, facecolor="none", edgecolor="k", lw=0.6, zorder=3)
    for t in ticks[1:-1]:
        ax.axvline(t, color="k", lw=0.4, zorder=0)
    ax.set_xticks(ticks); ax.set_xticklabels([LAB.get(p, p) for p in PATH])
    ax.set_xlim(0, ticks[-1]); ax.set_ylim(0, None)
    ax.set_ylabel("Magnon energy (meV)")
    ax.legend(frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.13), handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(pad=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}.{ext}", dpi=300)
    for r in rows:
        print(f"{r[0]:15s} D = {r[1]:6.1f} meV A^2   E_X {r[2]:6.1f}  E_W {r[3]:6.1f}  E_K {r[4]:6.1f}  E_L {r[5]:6.1f} meV")


if __name__ == "__main__":
    main()
