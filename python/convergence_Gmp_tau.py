"""
Convergence of G_mp (relativistic Boltzmann rates, phonon-side estimator of export_Gmp_vs_T.gmp) for bcc Fe and fcc Ni (SPR-KKR JXC set)
in the q mesh N and the Gaussian smearing sigma, and of the Fe remagnetization time tau_mr (remag_time_Fe.taus).

Sources (all relativistic, --full_bz --no_slc --bare_only, phph off in the rate kernels; nothing else is mixed in):
  bcc Fe  : conv_rel_20261112 (N 12/20/40), conv_rel_sigma_20261117 (N40 sigma 2/4), conv_remag_Fe_20261208 (N 40..80, 100 K checks),
            production reference Tscan_rel_20261112 N40_s0.2 (T = 100, 300 K)
  fcc Ni  : conv_rel_JXC_20261208 (N 20..60 x sigma 0.1/0.2/0.4 at 300 K; N 20/40/60 at 100 K),
            production reference Tscan_rel_JXC_20261207 N40_s0.2 (T = 100, 300 K)
    python3 python/convergence_Gmp_tau.py [--out_dir Outputs/paper_JXC]
Writes convergence_Gmp_FeNi.csv (all runs) and, at 300 K, convergence_tauE_tauM_300K.{csv,pdf,png}: tau_E = C_m C_p / [G_mp (C_m + C_p)]\n(Fe, Ni; C_m, C_p of the production run) and tau_M (Fe, thermal-excess weight, Eq. tau_M) vs N, sigma = 0.1/0.2/0.4 meV.
"""
import argparse, glob, os, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P
from export_Gmp_vs_T import gmp, VOL
from remag_time_Fe import taus, params

ROOT = "Outputs/convergence_rel"
SRC = {"bccFe": ["conv_rel_20261112/bccFe_N*", "conv_rel_sigma_20261117/bccFe_N40_s*", "conv_remag_Fe_20261208/bccFe_N*",
                 "Tscan_rel_20261112/bccFe_N40_s0.2_T100K", "Tscan_rel_20261112/bccFe_N40_s0.2_T300K"],
       "fccNi": ["conv_rel_JXC_20261208/fccNi_JXC_N*", "Tscan_rel_JXC_20261207/fccNi_JXC_N40_s0.2_T100K",
                 "Tscan_rel_JXC_20261207/fccNi_JXC_N40_s0.2_T300K"]}
COL = {"bccFe": "#1D4E89", "fccNi": "#C85A32"}
MK = {0.1: "v", 0.2: "o", 0.4: "^"}


def row(m, d):
    p = params(d); T = float(p["T"]); f = os.path.join(d, "path_lifetimes.csv")
    G, sc = gmp(f, T, VOL[m])
    r = dict(material=m, scan=d.split("/")[-2], run=d.split("/")[-1], T_K=T, N=int(p["N"]), sigma_meV=float(p["smearing"]),
             commit=p.get("git_commit", ""), Gmp_W_m3K=G["mp"] * sc, Gexch_W_m3K=G["exch"] * sc, Grel_W_m3K=G["rel"] * sc)
    if m == "bccFe":
        t = taus(d); r.update(tau_mr_T_ns=t["tau_T_ps"] / 1e3, tau_mr_mu_ns=t["tau_mu_ps"] / 1e3)
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default="Outputs/paper_JXC"); a = ap.parse_args(); P.style()
    rows = [row(m, d) for m, pats in SRC.items() for pat in pats for d in sorted(glob.glob(f"{ROOT}/{pat}"))
            if os.path.exists(os.path.join(d, "path_lifetimes.csv")) and "ok" in open(os.path.join(d, "status.txt")).read()]
    df = pd.DataFrame(rows).sort_values(["material", "T_K", "sigma_meV", "N", "scan"])
    df.to_csv(os.path.join(a.out_dir, "convergence_Gmp_FeNi.csv"), index=False)
    pd.set_option("display.width", 250)
    print(df.drop(columns=["commit", "Gexch_W_m3K"]).to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    conv = df[(df.T_K == 300.0) & df.sigma_meV.isin(list(MK))].drop_duplicates(["material", "N", "sigma_meV"], keep="last")
    C = pd.read_csv("Outputs/paper_JXC/Gmp_vs_T_FeNi.csv").query("T_K == 300.0").set_index("material")   # production C_m, C_p (mesh independent here)
    conv = conv.assign(tau_E_ps=[C.Cm_J_m3K[m] * C.Cp_J_m3K[m] / (G * (C.Cm_J_m3K[m] + C.Cp_J_m3K[m])) * 1e12
                                 for m, G in zip(conv.material, conv.Gmp_W_m3K)])
    conv.to_csv(os.path.join(a.out_dir, "convergence_tauE_tauM_300K.csv"), index=False)
    fig, (axE, axM) = plt.subplots(2, 1, sharex=True, figsize=(3.375, 3.4), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.02, hspace=0.0)
    for ax, col, mats in ((axE, "tau_E_ps", ("bccFe", "fccNi")), (axM, "tau_mr_T_ns", ("bccFe",))):
        for m in mats:
            g = conv[(conv.material == m) & (conv.N >= 20)]
            s2 = g[g.sigma_meV == 0.2].sort_values("N")
            ax.plot(s2.N, s2[col], "-", color=COL[m], lw=1.2, zorder=4, label=("bcc Fe" if m == "bccFe" else "fcc Ni"))
            for s_, ls in ((0.1, ":"), (0.4, "--")):
                gs = g[g.sigma_meV == s_].sort_values("N")
                ax.plot(gs.N, gs[col], ls=ls, color=COL[m], lw=0.9, alpha=0.75, zorder=3)
        ax.axvline(40, color="0.8", lw=0.6, zorder=0)
    axE.set_ylim(0, 160); axM.set_ylim(0, 250); axM.set_xlim(15, 85); axM.set_xlabel(r"Mesh size $N$ ($N^3$ $\mathbf{q}$ points)")
    axE.set_ylabel("Energy relaxation\n" + r"$\tau_E$ (ps)"); axM.set_ylabel("Magnetization relaxation\n" + r"$\tau_M$ (ns)")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color="0.3", ls=ls, lw=w) for ls, w in (("-", 1.2), (":", 0.9), ("--", 0.9))]
    axM.legend(hs, [r"$\sigma$ = 0.2 meV", r"$\sigma$ = 0.1 meV", r"$\sigma$ = 0.4 meV"], frameon=False, fontsize=6.5, loc="upper right", bbox_to_anchor=(1.0, 0.86), handlelength=1.8)
    axE.text(70, 125, "fcc Ni", color=COL["fccNi"], ha="center", va="bottom", fontsize=7); axE.text(70, 50, "bcc Fe", color=COL["bccFe"], ha="center", va="bottom", fontsize=7)
    axE.text(0.03, 0.04, "(a)", transform=axE.transAxes, fontweight="bold"); axM.text(0.03, 0.04, "(b)", transform=axM.transAxes, fontweight="bold")
    axM.text(0.97, 0.94, "bcc Fe, 300 K", transform=axM.transAxes, ha="right", va="top"); axE.text(0.97, 0.06, "300 K", transform=axE.transAxes, ha="right")
    fig.align_ylabels((axE, axM))
    P.save(fig, a.out_dir, "convergence_tauE_tauM_300K")


if __name__ == "__main__":
    main()
