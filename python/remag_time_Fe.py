"""
Remagnetization time of bcc Fe from the relativistic (magnon-number non-conserving) magnon-phonon rates, linear response:

    dDM/dt = -(M0 / N S) sum_k dn_k/dt|nc  =  -DM / tau_mr,      sum_k dn_k/dt|nc = -2 sum_k gamma^nc_k dn_k   (k <-> q-k relabelling)
    1/tau_mr = 2 sum_k gamma^nc_k w_k / sum_k w_k

  w_k = dn_BE/dT  (thermal excess, mu_m = 0: magnons hotter than the lattice, regime t < tau_mp)            -> tau_mr (column tau_T_ps)
  w_k = n(n+1)    (chemical-potential excess, T_m = T_p: energy equilibrated, number not; regime t > tau_mp) -> tau_mu_ps
Only gamma_rel of path_lifetimes.csv enters (number-conserving and four-magnon scattering drop out of sum_k dn_k/dt). Modes below
E_MIN = 0.2 meV are excluded (as in the kernels). Data: production T series (Tscan_rel_20261112 + Tscan_rel_low, N = 40, sigma = 0.2 meV)
and, at 300 K, the N / sigma convergence runs conv_rel_20261112, conv_rel_sigma_20261117, conv_rel_sigma_nophph_20261117 and
conv_remag_Fe_* (N = 50..80 on Fourier-interpolated meshes, python/interp_mesh_h5.py; run N40_s0.2 there is the code control).
    python3 python/remag_time_Fe.py [--out_dir Outputs/paper_JXC]
Writes remag_time_Fe.csv, remag_time_Fe_convergence.csv and remag_time_Fe.{pdf,png} (tau_mr(T), with tau_mp(T) of Gmp_vs_T_FeNi.csv).
"""
import argparse, glob, os, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P

KB, E_MIN = 0.08617333262, 0.2
ROOT = "Outputs/convergence_rel"


def params(d):
    return dict(re.findall(r"^(\w+)=(.*)$", open(os.path.join(d, "params.txt")).read(), re.M))


def taus(d):
    p = params(d); T = float(p["T"])
    r = pd.read_csv(os.path.join(d, "path_lifetimes.csv"), comment="#"); g = r[(r.particle == "magnon") & (r.energy_meV > E_MIN)]
    E = g.energy_meV.to_numpy(float); x = E / (KB * T); nn1 = np.exp(x) / np.expm1(x) ** 2       # n(n+1);  dn/dT = n(n+1) x / T
    gr = np.nan_to_num(g["gamma_rel_ps-1"].to_numpy(float))
    out = dict(T_K=T, N=int(p["N"]), sigma_meV=float(p["smearing"]), commit=p.get("git_commit", ""), n_modes_rel=int((gr > 0).sum()))
    for tag, w in (("T", nn1 * x / T), ("mu", nn1)):
        out[f"tau_{tag}_ps"] = 1.0 / (2.0 * np.sum(w * gr) / np.sum(w))
        out[f"share_E<2meV_{tag}"] = np.sum((w * gr)[E < 2]) / np.sum(w * gr)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default="Outputs/paper_JXC"); a = ap.parse_args(); P.style()
    os.makedirs(a.out_dir, exist_ok=True)
    runs = sorted(glob.glob(f"{ROOT}/Tscan_rel_20261112/bccFe_N40_s0.2_T*K") + glob.glob(f"{ROOT}/Tscan_rel_low/bccFe_N40_s0.2_T*K"))
    ts = pd.DataFrame([taus(d) for d in runs]).sort_values("T_K")
    assert ts.T_K.is_unique and set(ts.N) == {40} and set(ts.sigma_meV) == {0.2} and ts.commit.nunique() == 1, ts[["T_K", "N", "sigma_meV", "commit"]]
    conv = pd.DataFrame([dict(taus(d), scan=d.split("/")[-2]) for d in sorted(glob.glob(f"{ROOT}/conv_rel_20261112/bccFe_N*") + glob.glob(f"{ROOT}/conv_rel_sigma_20261117/bccFe_N40_s*")
                                                    + glob.glob(f"{ROOT}/conv_rel_sigma_nophph_20261117/bccFe_N40_s*") + glob.glob(f"{ROOT}/conv_remag_Fe_*/bccFe_N*"))
                         if os.path.exists(os.path.join(d, "path_lifetimes.csv"))]).sort_values(["N", "sigma_meV"])
    ts.to_csv(os.path.join(a.out_dir, "remag_time_Fe.csv"), index=False); conv.to_csv(os.path.join(a.out_dir, "remag_time_Fe_convergence.csv"), index=False)
    f = lambda v: f"{v:.3g}"
    print("T series (N = 40, sigma = 0.2 meV):\n" + ts.drop(columns="commit").to_string(index=False, float_format=f))
    print("\n300 K convergence:\n" + conv.drop(columns="commit").to_string(index=False, float_format=f))

    tmp = pd.read_csv("Outputs/paper_JXC/Gmp_vs_T_FeNi.csv"); tmp = tmp[tmp.material == "bccFe"].sort_values("T_K")
    fig, ax = plt.subplots(figsize=(3.375, 2.4))
    ax.plot(ts.T_K, ts.tau_T_ps / 1e3, "-o", color="#1D4E89", ms=3.5, mec="w", mew=0.6, lw=1.0, label=r"$\tau_\mathrm{mr}$, thermal excess", zorder=4)
    ax.plot(ts.T_K, ts.tau_mu_ps / 1e3, "--s", color="#1D4E89", ms=3.0, mfc="w", mew=0.8, lw=0.9, label=r"$\tau_\mathrm{mr}$, number excess", zorder=3)
    ax.plot(tmp.T_K, tmp.tau_ps / 1e3, ":", color="0.4", lw=1.0, marker="^", ms=3.0, label=r"$\tau_\mathrm{mp}$ (energy)", zorder=2)
    ax.set_yscale("log"); ax.set_xlim(0, 1050); ax.set_xlabel(r"Temperature $T$ (K)"); ax.set_ylabel("Relaxation time (ns)")
    ax.legend(frameon=False, loc="center right", fontsize=6.5); fig.tight_layout(pad=0.3); P.save(fig, a.out_dir, "remag_time_Fe")


if __name__ == "__main__":
    main()
