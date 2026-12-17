"""
CrI3 bare G_mp from the convergence (grid N x broadening, 15 K) and temperature scans (Outputs/convergence_rel/{conv,Tscan}_rel_CrI3_*): table, figure, power-law fits.

    python python/analyze_CrI3_scans.py [--conv DIR] [--tscan DIR] [--out_dir Outputs/paper]

G_mp = (1/N_q) sum_{phonon modes} E gamma dn_BE/dT, gamma = gamma_exch + gamma_rel of the phonon rows; SI via V = 281.794 A^3. Writes gmp_CrI3_conv.csv, gmp_CrI3_Tscan.csv,
gmp_CrI3_conv_T.png/pdf.
"""
import argparse, glob, os, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P
V = 281.794; TC = 61.0

def gmp(d, T):
    df = pd.read_csv(os.path.join(d, "path_lifetimes.csv"), comment="#")
    nq = df.q_idx.nunique(); ph = df[df.particle == "phonon"]
    g = np.nan_to_num(P.rate(ph, "mp")); E = ph.energy_meV.to_numpy(float)
    c = np.where(E > P.E_MIN, E * g * P.dn_dT(E, T) / nq, 0.0)
    return c.sum() * P.MEV_PER_PS_TO_W / (V * P.ANG3), nq

def scan(root):
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "CrI3_N*"))):
        p = dict(l.strip().split("=", 1) for l in open(os.path.join(d, "params.txt")) if "=" in l)
        if not os.path.exists(os.path.join(d, "path_lifetimes.csv")): continue
        T = float(p["T"]); G, nq = gmp(d, T)
        rows.append(dict(N=int(p["N"]), sigma=float(p["smearing"]), T=T, G_mp=G, nq=nq))
    return pd.DataFrame(rows).sort_values(["N", "sigma", "T"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv", default="Outputs/convergence_rel/conv_rel_CrI3_20261117"); ap.add_argument("--tscan", default="Outputs/convergence_rel/Tscan_rel_CrI3_20261117")
    ap.add_argument("--out_dir", default="Outputs/paper")
    ap.add_argument("--exclude_N", type=int, nargs="*", default=[20], help="grids to leave out: N=20 uses combined_band_20x20x20.h5, a different cell setting than grid_12/25/32 (inconsistent with the Jij / spin-lattice tensor), so its runs are not valid")
    a = ap.parse_args(); P.style()
    c, t = scan(a.conv), scan(a.tscan)
    c, t = c[~c.N.isin(a.exclude_N)], t[~t.N.isin(a.exclude_N)]
    c.to_csv(os.path.join(a.out_dir, "gmp_CrI3_conv.csv"), index=False); t.to_csv(os.path.join(a.out_dir, "gmp_CrI3_Tscan.csv"), index=False)
    print("convergence (15 K):\n", c.pivot(index="sigma", columns="N", values="G_mp").to_string(float_format=lambda x: f"{x:.4g}"))
    print("\ntemperature scan:\n", t.pivot_table(index="T", columns=["N", "sigma"], values="G_mp").to_string(float_format=lambda x: f"{x:.4g}"))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9)); cols = {12: "#4c78a8", 20: "#e15759", 25: "#59a14f", 32: "#f28e2b"}
    for N, d in c.groupby("N"): axs[0].plot(d.sigma, d.G_mp, "o-", color=cols[N], label=f"$N={N}$")
    axs[0].set_xscale("log"); axs[0].set_yscale("log"); axs[0].set_xlabel(r"broadening $\sigma$ (meV)"); axs[0].set_ylabel(r"$G_{mp}$ (W m$^{-3}$ K$^{-1}$)")
    axs[0].set_title(r"CrI$_3$ bare, 15 K", fontsize=8); axs[0].legend(frameon=False, fontsize=7)
    mk = {0.2: "o", 1.0: "s"}
    for (N, s), d in t.groupby(["N", "sigma"]):
        axs[1].plot(d["T"] / TC, d.G_mp, mk[s] + "-", color=cols[N], mfc="none" if s == 1 else cols[N], label=rf"$N={N}$, $\sigma={s:g}$")
        # local power law between neighbouring temperatures
    axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_xlabel(r"$T/T_C$"); axs[1].set_ylabel(r"$G_{mp}$ (W m$^{-3}$ K$^{-1}$)")
    axs[1].set_title(rf"temperature sweep, $T_C={TC:g}$ K", fontsize=8); axs[1].legend(frameon=False, fontsize=6)
    for ax, l in zip(axs, "ab"): ax.text(0.03, 0.95, f"({l})", transform=ax.transAxes, fontweight="bold", va="top")
    fig.tight_layout(); P.save(fig, a.out_dir, "gmp_CrI3_conv_T")
    print("\npower-law exponents d ln G / d ln T (finite differences):")
    for (N, s), d in t.groupby(["N", "sigma"]):
        d = d.sort_values("T"); al = np.diff(np.log(d.G_mp)) / np.diff(np.log(d["T"]))
        print(f"  N={N} sigma={s:g}: T pairs {[f'{x:g}-{y:g}' for x, y in zip(d['T'][:-1], d['T'][1:])]}\n     alpha = {np.round(al, 2).tolist()};  fit 10-30 K: {np.polyfit(np.log(d['T'][d['T']<=30]), np.log(d.G_mp[d['T']<=30]), 1)[0]:.2f}")
if __name__ == "__main__": main()
