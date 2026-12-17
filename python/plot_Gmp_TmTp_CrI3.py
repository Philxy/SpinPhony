"""
CrI3 bare magnon-phonon coupling parameter for different magnon and phonon temperatures (Eq. F9):

    G_mp(Tm,Tp) = 1/(N_q V) sum_{q,l} E_ql gamma_ql(Tm) [N_BE(E_ql;Tm) - N_BE(E_ql;Tp)] / (Tm - Tp)

gamma_ql(Tm) = magnon-phonon rate of the phonon rows (conserving + relativistic), which depends on the magnon temperature only. It is taken from the
temperature-scan runs (T_mag = T_phon = T; the rate of a phonon row contains magnon occupations only) and interpolated in T mode by mode (PCHIP).
Tm is limited to the range of the scan; Tp is analytic (any value). Diagonal Tm = Tp: the linear-response G_mp(T) (Eq. F10).

    python python/plot_Gmp_TmTp_CrI3.py [--tscan DIR] [--N 12] [--sigma 0.2 1] [--nT 51] [--out_dir Outputs/paper]
Output: gmp_{m}_TmTp_s<sigma>.png/pdf/.csv (heat map and the matrix) and a printed diagonal check.
"""
import argparse, glob, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np, pandas as pd
from scipy.interpolate import PchipInterpolator
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P
V = 281.794


def load(roots, mat, N, s, Tmax=1e9):
    T, G, E, seen = [], [], None, set()
    for d in sorted(sum([glob.glob(os.path.join(r, f"{mat}_N{N}_s{s:g}_T*K")) for r in roots], [])):
        f = os.path.join(d, "path_lifetimes.csv")
        if not os.path.exists(f): continue
        p = P.read_params(os.path.join(d, "params.txt"))
        df = pd.read_csv(f, comment="#"); ph = df[df.particle == "phonon"].sort_values(["q_idx", "branch"])
        e = ph.energy_meV.to_numpy(float)
        if E is None: E, nq = e, df.q_idx.nunique()
        elif np.abs(e - E).max() > 1e-3: print(f"warning: phonon energies differ in {d} (max {np.abs(e-E).max():.3g} meV)")
        if float(p["T"]) in seen or float(p["T"]) > Tmax: continue
        seen.add(float(p["T"])); T.append(float(p["T"])); G.append(np.nan_to_num(P.rate(ph, "mp")))
    o = np.argsort(T)
    return np.array(T)[o], np.array(G)[o], E, nq


def nbe(E, T):
    x = E / (P.KB * T)
    return np.where(x < 700, 1.0 / np.expm1(np.minimum(x, 700)), 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--material", default="CrI3", choices=["CrI3", "bccFe", "fccNi"]); ap.add_argument("--tscan", nargs="+", default=None, help="scan folders (earlier ones win for duplicate T)"); ap.add_argument("--N", type=int, default=None); ap.add_argument("--Tmax", type=float, default=None, help="highest Tm (default: T_C)")
    ap.add_argument("--sigma", type=float, nargs="+", default=[0.2]); ap.add_argument("--nT", type=int, default=0, help="0: Tm, Tp on the simulated temperatures only; >0: regular grid with gamma interpolated in T")
    ap.add_argument("--out_dir", default="Outputs/paper")
    a = ap.parse_args(); P.style(); os.makedirs(a.out_dir, exist_ok=True)
    m = a.material; V = {"CrI3": 281.794, **P.VOL}[m]; Tc = {"CrI3": 61.0, **P.TC}[m]
    N = a.N or (12 if m == "CrI3" else 40); Tmax = a.Tmax or Tc
    roots = a.tscan or (["Outputs/convergence_rel/Tscan_rel_CrI3_20261117"] if m == "CrI3" else ["Outputs/convergence_rel/Tscan_rel_NEW", "Outputs/convergence_rel/Tscan_rel_low"] if m == "fccNi" else ["Outputs/convergence_rel/Tscan_rel_20261112", "Outputs/convergence_rel/Tscan_rel_low"])
    nm = {"CrI3": r"CrI$_3$", "bccFe": "bcc Fe", "fccNi": "fcc Ni"}[m]
    fac = P.MEV_PER_PS_TO_W / (V * P.ANG3)
    for s in a.sigma:
        T, G, E, nq = load(roots, m, N, s, Tmax)
        print(f"sigma={s:g}: scan T = {T.tolist()}, {E.size} phonon modes, N_q = {nq}")
        k = E > P.E_MIN; E, G = E[k], G[:, k]
        gi = PchipInterpolator(T, G, axis=0)                       # gamma_ql(Tm)
        grid = T.copy() if a.nT == 0 else np.linspace(T.min(), T.max(), a.nT)   # nT=0 (default): only the simulated temperatures, no interpolation of gamma
        n_ = grid.size
        M = np.zeros((n_, n_))                                 # M[ip, im]
        for im, Tm in enumerate(grid):
            g = np.clip(gi(Tm), 0, None); Nm = nbe(E, Tm)
            for ip, Tp in enumerate(grid):
                if abs(Tm - Tp) < 1e-9:
                    sec = P.dn_dT(E, Tm)                                   # limit: dN/dT
                else:
                    sec = (Nm - nbe(E, Tp)) / (Tm - Tp)
                M[ip, im] = (E * g * sec).sum() / nq * fac
        pd.DataFrame(M, index=[f"Tp={x:.2f}" for x in grid], columns=[f"Tm={x:.2f}" for x in grid]).to_csv(os.path.join(a.out_dir, f"gmp_{m}_TmTp_s{s:g}.csv"))
        # check: diagonal against G_mp(T) of the scan runs at the scan temperatures
        print("  diagonal check  T: G_mp(T,T) | direct sum E gamma dn/dT")
        for t, g in zip(T, G):
            print(f"   {t:5.1f}  {M[np.argmin(abs(grid-t)), np.argmin(abs(grid-t))]:.4g} | {(E*g*P.dn_dT(E,t)).sum()/nq*fac:.4g}")
        def edges(x):
            m = 0.5 * (x[1:] + x[:-1]); return np.concatenate([[x[0] - (m[0] - x[0])], m, [x[-1] + (x[-1] - m[-1])]])
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
        ax = axs[0]
        im_ = ax.pcolormesh(edges(grid), edges(grid), M, norm=LogNorm(vmin=M[M > 0].min(), vmax=M.max()), cmap="viridis", shading="flat")
        ax.plot(grid, grid, "w--", lw=0.6)
        ax.set_xlabel(r"magnon temperature $T_m$ (K)"); ax.set_ylabel(r"phonon temperature $T_p$ (K)")
        fig.colorbar(im_, ax=ax, label=r"$G_{mp}(T_m,T_p)$ (W m$^{-3}$ K$^{-1}$)")
        ax = axs[1]; R = M / np.array([[M[np.argmin(abs(grid-(tm+tp)/2)), np.argmin(abs(grid-(tm+tp)/2))] for tm in grid] for tp in grid])
        r_ = ax.pcolormesh(edges(grid), edges(grid), R, cmap="RdBu_r", norm=LogNorm(vmin=0.1, vmax=10), shading="flat"); ax.plot(grid, grid, "k--", lw=0.6)
        ax.set_xlabel(r"magnon temperature $T_m$ (K)"); ax.set_ylabel(r"phonon temperature $T_p$ (K)")
        fig.colorbar(r_, ax=ax, label=r"$G_{mp}(T_m,T_p)\,/\,G_{mp}(\bar T)$")
        for x, l in zip(axs, "ab"): x.text(0.03, 0.95, f"({l})", transform=x.transAxes, fontweight="bold", va="top", color="w" if l == "a" else "k")
        fig.suptitle(rf"{nm}, $N={N}$, $\sigma={s:g}$ meV", fontsize=8)
        fig.tight_layout(); P.save(fig, a.out_dir, f"gmp_{m}_TmTp_s{s:g}")
        i = lambda x: np.argmin(abs(grid - x))
        print(f"  G(Tmax,Tmin) = {M[0,-1]:.4g}, G(Tmin,Tmax) = {M[-1,0]:.4g}, G(mid,mid) = {M[n_//2,n_//2]:.4g}")


if __name__ == "__main__":
    main()
