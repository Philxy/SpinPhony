"""
Paper figures (single column, two-column PRB) for bcc Fe and fcc Ni, all from the SAME production N = 40, sigma = 0.2 meV runs as the 2TM
(cache Outputs/twotemp/inputs/<mat>_N40_s0.2_modes.npz, made by python/twotemp_2TM.py; provenance there):
  (1) heat_capacities: C_m(T), C_p(T) = (1/N Omega) sum E dN_BE/dT over the 40^3 magnon / phonon modes (E > 0.2 meV, as in the 2TM).
  (2) gmp_TmTp: G_mp(T_m, T_p) = (1/N Omega) sum_ql E gamma_ql(T_m) [N_BE(T_m) - N_BE(T_p)] / (T_m - T_p)   (Eq. Gmp_TmTp_main),
      gamma_ql(T_m) = exchange + relativistic phonon rate. NO interpolation: T_m, T_p only at the scan temperatures (flat cells);
      the diagonal T_m = T_p is the exact limit, the linear-response G_mp(T).
    python3 python/plot_C_and_Gmp_TmTp.py [--out_dir Outputs/paper]
Output: heat_capacities_FeNi.{pdf,png,csv}, gmp_TmTp_FeNi.{pdf,png} + gmp_TmTp_<mat>.csv (matrix, rows T_m, columns T_p).
"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P
from twotemp_2TM import Mat, load_inputs, nbe, NAME

ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default="Outputs/paper")
ap.add_argument("--cache", default="Outputs/twotemp/inputs"); a = ap.parse_args(); P.style()
M = {m: Mat(m, load_inputs(m, "Outputs/convergence_rel", a.cache)) for m in ("bccFe", "fccNi")}
W = 3.375   # PRB column width (in)

# ---------------- (1) heat capacities: Fe (left) and Ni (right), shared log y axis, magnons / phonons by colour, T up to T_C.
# Dashed: Dulong-Petit 3 k_B/Omega. Dotted: schematic T^{3/2} guide to the eye (Bloch law), anchored to C_m at T_ANCHOR (no fit).
KB_J = 1.380649e-23; T_ANCHOR = 30.0
fig, axs = plt.subplots(1, 2, figsize=(W, 1.9), sharey=True, gridspec_kw=dict(wspace=0.08)); rows = []
CM, CP = "#C85A32", "#1D4E89"
for ax, m in zip(axs, ("bccFe", "fccNi")):
    T = np.linspace(2, P.TC[m], 400)
    cm = np.array([M[m].Cm(t) for t in T]) * M[m].kC; cp = np.array([M[m].Cp(t) for t in T]) * M[m].kC
    Om = P.VOL[m] * P.ANG3
    bloch = M[m].Cm(T_ANCHOR) * M[m].kC * (T / T_ANCHOR) ** 1.5
    ax.axhline(3 * KB_J / Om, color=CP, lw=0.8, ls="--"); ax.plot(T, bloch, color=CM, lw=0.8, ls=":")
    ax.plot(T, cp, color=CP, label="phonons"); ax.plot(T, cm, color=CM, label="magnons")
    print(f"{m}: 3kB/Omega = {3*KB_J/Om:.3e} J/m^3K")
    rows += [dict(material=m, T_K=t, Cm_J_m3K=x, Cp_J_m3K=y, Cm_T32_guide_J_m3K=b) for t, x, y, b in zip(T, cm, cp, bloch)]
    ax.set_xlim(0, P.TC[m]); ax.set_xlabel(r"$T$ (K)"); ax.text(0.95, 0.05, NAME[m], transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
    ax.set_xticks([0, 500, 1000] if m == "bccFe" else [200, 400, 600]); ax.tick_params(labelsize=7)
axs[0].set_yscale("log"); axs[0].set_ylim(1e3, 1e7); axs[0].set_ylabel(r"$C$ (J m$^{-3}$ K$^{-1}$)")
from matplotlib.lines import Line2D
h = [Line2D([], [], color=CM, label="magnons"), Line2D([], [], color=CP, label="phonons"),
     Line2D([], [], color=CP, lw=0.8, ls="--", label="Dulong-Petit"), Line2D([], [], color=CM, lw=0.8, ls=":", label=r"$\propto T^{3/2}$")]
fig.legend(handles=h, frameon=False, ncol=4, fontsize=7, handlelength=1.6, columnspacing=1.0, loc="lower center", bbox_to_anchor=(0.5, 0.88))
P.save(fig, a.out_dir, "heat_capacities_FeNi"); pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "heat_capacities_FeNi.csv"), index=False)

# ---------------- (2) G_mp(T_m, T_p), no interpolation: T_m and T_p only at the scan temperatures, gamma(T_m) exactly as computed there,
# flat cells around each scan point (shading="nearest"), no contours. Diagonal: exact limit, the linear-response G_mp(T).
fig, axs = plt.subplots(1, 2, figsize=(W, 1.75), gridspec_kw=dict(wspace=0.45)); R = {}
for m, Mm in M.items():
    d = load_inputs(m, "Outputs/convergence_rel", a.cache); T = d["T"]; ep = d["Ep"]; kp = ep > P.E_MIN; E = ep[kp]; gam = d["gamma"][:, kp]
    assert np.allclose(E, Mm.Ep)
    nb = np.array([nbe(E, t) for t in T]); g = np.empty((len(T), len(T)))
    for i, tm in enumerate(T):
        w = E * gam[i] / Mm.nq
        for j, tp in enumerate(T): g[i, j] = (w * P.dn_dT(E, tm)).sum() if i == j else (w * (nb[i] - nb[j])).sum() / (tm - tp)
    R[m] = (T, g * Mm.kP)
    pd.DataFrame(R[m][1], index=pd.Index(T, name="Tm_K"), columns=[f"{t:g}" for t in T]).to_csv(os.path.join(a.out_dir, f"gmp_TmTp_{m}.csv"))
    print(f"{m}: {len(T)} scan T, G {R[m][1].min():.3e}..{R[m][1].max():.3e}; diag 300 K {R[m][1][list(T).index(300.0)][list(T).index(300.0)]:.4e}")
norm = LogNorm(min(g.min() for _, g in R.values()), max(g.max() for _, g in R.values()))
for ax, m in zip(axs, M):
    T, g = R[m]; im = ax.pcolormesh(T, T, g, norm=norm, cmap="viridis", shading="nearest", rasterized=True)
    lim = ax.get_xlim(); ax.plot(lim, lim, color="w", lw=1.2, ls=":"); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")   # axes = extent of the cells, no empty margins
    ax.set_xlabel(r"$T_\mathrm{p}$ (K)"); ax.set_ylabel(r"$T_\mathrm{m}$ (K)", labelpad=1)
    ax.text(0.05, 0.93, NAME[m], transform=ax.transAxes, color="k", va="top", fontsize=7)
    tk = [300, 600, 900] if m == "bccFe" else [200, 400, 600]; ax.set_xticks(tk); ax.set_yticks(tk); ax.tick_params(labelsize=7)
cb = fig.colorbar(im, ax=axs, fraction=0.04, pad=0.07, ticks=10.0 ** np.arange(10, 18, 2)); cb.ax.tick_params(labelsize=7); cb.set_label(r"$G_\mathrm{mp}$ (W m$^{-3}$ K$^{-1}$)")
P.save(fig, a.out_dir, "gmp_TmTp_FeNi")

# ---------------- (3) linear-response 2TM relaxation time tau(T) = C_m C_p / [G_mp (C_m + C_p)], at the scan temperatures only
# (gamma exactly as computed there, no interpolation); lines only connect the points.
fig, ax = plt.subplots(figsize=(W, 2.2)); rows = []
GCOL = {"bccFe": "#1D4E89", "fccNi": "#C85A32"}     # same colours as the G_mp(T) figure (python/pub_Gmp_T.py)
for m, mk, ls in (("bccFe", "o", "-"), ("fccNi", "s", "-")):
    d = load_inputs(m, "Outputs/convergence_rel", a.cache); Mm = M[m]; ep = d["Ep"]; kp = ep > P.E_MIN
    T = d["T"]; tau = []
    for i, t in enumerate(T):
        g = (Mm.Ep * d["gamma"][i, kp] * P.dn_dT(Mm.Ep, t)).sum() / Mm.nq; cm, cp = Mm.Cm(t), Mm.Cp(t)
        tau.append(cm * cp / (g * (cm + cp))); rows.append(dict(material=m, T_K=t, Cm_J_m3K=cm * Mm.kC, Cp_J_m3K=cp * Mm.kC, Gmp_W_m3K=g * Mm.kP, tau_ps=tau[-1]))
    ax.plot(T, tau, ls=ls, marker=mk, ms=3.5, color=GCOL[m], mec="w", mew=0.6, lw=1.0, label=NAME[m])
    print(f"{m}: tau(300 K) = {tau[list(T).index(300.0)]:.1f} ps, range {min(tau):.1f}..{max(tau):.3g} ps")
ax.set_yscale("log"); ax.set_xlabel(r"$T$ (K)"); ax.set_ylabel(r"$\tau$ (ps)"); ax.set_xlim(0, 1050); ax.legend(frameon=False, loc="upper right")
fig.tight_layout(pad=0.3); P.save(fig, a.out_dir, "tau_2TM_FeNi"); pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "tau_2TM_FeNi.csv"), index=False)

# ---------------- (4) linear-response G_mp(T) at the scan temperatures, same style as the tau figure (no interpolation).
# References: Beaurepaire et al. (Ni, 3TM fit) 3.1e16 W/m^3K; Ca9La5Cu24O41 spin-ladder experiment (digitized, python/expGmp.py).
import io, re
G_BEAUREPAIRE = 0.31e17


def ladder(path="python/expGmp.py"):
    raw = re.search(r'data_no_log\s*=\s*"""(.*?)"""', open(path).read(), re.S).group(1)
    Te, Ge = np.loadtxt(io.StringIO(raw.strip()), delimiter=",", unpack=True)
    x1, x2, y1, y2 = 50.0, 500.0, 0.02, 200.0
    return x1 * (x2 / x1) ** ((Te - x1) / (x2 - x1)), y1 * (y2 / y1) ** ((Ge - y1) / (y2 - y1)) * 1e15


tab = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(W, 2.2))
for m, mk in (("bccFe", "o"), ("fccNi", "s")):
    g = tab[tab.material == m]
    ax.plot(g.T_K, g.Gmp_W_m3K, ls="-", marker=mk, ms=3.5, color=GCOL[m], mec="w", mew=0.6, lw=1.0, label=NAME[m], zorder=4)
Tl, Gl = ladder()
ax.plot(Tl, Gl, ls="none", marker="^", ms=3.5, mfc="none", mec="0.35", mew=0.7, zorder=3, label=r"Ca$_9$La$_5$Cu$_{24}$O$_{41}$ (expt.)")
ax.axhline(G_BEAUREPAIRE, color="0.35", ls="--", lw=0.8, zorder=1)
ax.text(30, G_BEAUREPAIRE * 1.25, "Beaurepaire et al. (Ni)", color="0.35", fontsize=6.5, ha="left", va="bottom")
ax.set_yscale("log"); ax.set_ylim(5e9, 3e17); ax.set_xlim(0, 1050)
ax.set_xlabel(r"$T$ (K)"); ax.set_ylabel(r"$G_\mathrm{mp}$ (W m$^{-3}$ K$^{-1}$)"); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(pad=0.3); P.save(fig, a.out_dir, "Gmp_vs_T_FeNi"); tab.to_csv(os.path.join(a.out_dir, "Gmp_vs_T_FeNi.csv"), index=False)
