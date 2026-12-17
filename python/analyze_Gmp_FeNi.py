"""
Why is G_mp(Fe) ~ 13 x G_mp(Ni) at 300 K?  Analysis figure from the production runs (N = 40, s = 0.2, the runs behind Gmp_vs_T_FeNi.csv):
    Fe: Tscan_rel_20261112 + Tscan_rel_low (bccFe_N40_s0.2_T*K);  Ni: Tscan_rel_JXC_20261207 (fccNi_JXC_N40_s0.2_T*K)
G_mp is the phonon-side sum (export_Gmp_vs_T.gmp):  G = (1/N V) sum_phonons c_q gamma_q,  c_q = E dn/dT  ->  G = C_p <gamma_p>_c.
Every quantity of one material and temperature is taken from the same run folder.
(a) Fe/Ni ratios vs T: G, C_m, C_p, <gamma_p>_c = G/C_p, G/C_m, thermal magnon number N_m
(b) spectral magnon heat capacity dC_m/dE at 300 K     (c) spectral G_mp, dG/dE over phonon energy at 300 K
(d) phonon rate from magnon scattering vs phonon energy (bin means)   (e) magnon rate from phonon scattering vs magnon energy (bin means)
(f) factor budget at 300 K (log bars): G = C_m x coupling x rest  and  G = C_p x <gamma_p>_c
    python3 python/analyze_Gmp_FeNi.py   ->  Outputs/paper_JXC/Gmp_FeNi_analysis.{pdf,png,csv}
"""
import glob, os, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

ROOT, OUT = "Outputs/convergence_rel", "Outputs/paper_JXC"
RUNS = {"bccFe": sorted(glob.glob(f"{ROOT}/Tscan_rel_20261112/bccFe_N40_s0.2_T*K") + glob.glob(f"{ROOT}/Tscan_rel_low/bccFe_N40_s0.2_T*K")),
        "fccNi": sorted(glob.glob(f"{ROOT}/Tscan_rel_JXC_20261207/fccNi_JXC_N40_s0.2_T*K"))}
TC = {"bccFe": 1043.0, "fccNi": 627.0}
VOL = {"bccFe": 2.8665 ** 3 / 2.0, "fccNi": 3.516822176 ** 3 / 4.0}          # A^3 per atom (as export_Gmp_vs_T)
KB, E_MIN, MEV = 0.08617333262, 0.2, 1.602176634e-22
COL = {"bccFe": "#1D4E89", "fccNi": "#C85A32"}; LAB = {"bccFe": "Fe", "fccNi": "Ni"}
# isotropic SLC weight per site (sum over all file entries of (Tr J / 3)^2, meV^2/bohr^2), spin S of the mesh, mass (u): see chat analysis
SLC2 = {"bccFe": 5750.0, "fccNi": 1023.5}   # Fe: the 216-row cluster files the production runs used (Outputs/paper_JXC/vertex_inputs)
SPIN = {"bccFe": 1.1, "fccNi": 0.3}; MASS = {"bccFe": 55.845, "fccNi": 58.6934}


def params(d):
    return dict(re.findall(r"^(\w+)=(.*)$", open(os.path.join(d, "params.txt")).read(), re.M))


def dndT(E, T):
    x = E / (KB * T); return np.exp(x) / np.expm1(x) ** 2 * x / T


def load(d):
    r = pd.read_csv(os.path.join(d, "path_lifetimes.csv"), comment="#", usecols=["q_idx", "particle", "energy_meV", "gamma_exch_ps-1", "gamma_rel_ps-1"])
    nq = r.q_idx.nunique(); r = r[r.energy_meV > E_MIN].copy()
    r["g"] = np.nan_to_num(r["gamma_exch_ps-1"].to_numpy(float)) + np.nan_to_num(r["gamma_rel_ps-1"].to_numpy(float))
    return r, nq


def per_run(m, d):
    p = params(d); T = float(p["T"]); r, nq = load(d); f = MEV * 1e30 / VOL[m] / nq         # meV per cell -> J m^-3
    mg, ph = r[r.particle == "magnon"], r[r.particle == "phonon"]
    cm, cp = mg.energy_meV * dndT(mg.energy_meV, T), ph.energy_meV * dndT(ph.energy_meV, T)
    x = mg.energy_meV / (KB * T)
    return dict(material=m, T_K=T, git=p.get("git_commit"), Cm=f * cm.sum(), Cp=f * cp.sum(), G=f * 1e12 * (cp * ph.g).sum(),
                gp_c=(cp * ph.g).sum() / cp.sum(), Nm=1e30 / VOL[m] / nq * (1 / np.expm1(x)).sum()), r


def binned(E, y, bins):
    i = np.digitize(E, bins); mid = np.sqrt(bins[1:] * bins[:-1])
    v = np.array([y[i == k].mean() if (i == k).sum() >= 5 else np.nan for k in range(1, len(bins))])
    return mid, v


def main():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "pdf.fonttype": 42})
    rows, R300 = [], {}
    for m, ds in RUNS.items():
        for d in ds:
            row, r = per_run(m, d)
            if row["T_K"] > TC[m] or any(x["material"] == m and x["T_K"] == row["T_K"] for x in rows):
                continue
            rows.append(row)
            if row["T_K"] == 300:
                R300[m] = r
    t = pd.DataFrame(rows).sort_values(["material", "T_K"]); t.to_csv(f"{OUT}/Gmp_FeNi_analysis.csv", index=False)
    ref = pd.read_csv(f"{OUT}/Gmp_vs_T_FeNi.csv")      # sanity: same G as the production table
    chk = t.merge(ref, left_on=["material", "T_K"], right_on=["material", "T_K"])
    print("max |G / G_table - 1| =", float((chk.G / chk.Gmp_W_m3K - 1).abs().max()), "  max |Cp/Cp_table - 1| =", float((chk.Cp / chk.Cp_J_m3K - 1).abs().max()),
          "  max |Cm/Cm_table - 1| =", float((chk.Cm / chk.Cm_J_m3K - 1).abs().max()))
    fe, ni = t[t.material == "bccFe"].set_index("T_K"), t[t.material == "fccNi"].set_index("T_K"); Ts = fe.index.intersection(ni.index)
    rat = (fe.loc[Ts, ["G", "Cm", "Cp", "gp_c", "Nm"]] / ni.loc[Ts, ["G", "Cm", "Cp", "gp_c", "Nm"]]); rat["G_Cm"] = rat.G / rat.Cm
    print("\nFe / Ni ratios:\n" + rat.to_string(float_format=lambda v: f"{v:.3g}"))

    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.7), layout="constrained"); ax = axs.ravel()
    # (a) ratios vs T
    spec = [("G", r"$G_\mathrm{mp}$", "k", "o", "-"), ("gp_c", r"$\langle\gamma_\mathrm{p}\rangle_c = G/C_\mathrm{p}$", "0.35", "s", "--"),
            ("Cm", r"$C_\mathrm{m}$", "#7B4EA3", "^", "-"), ("Nm", r"$N_\mathrm{m}$ (thermal magnons)", "#7B4EA3", "v", ":"),
            ("G_Cm", r"$G/C_\mathrm{m}$", "#2A9D8F", "D", "-."), ("Cp", r"$C_\mathrm{p}$", "0.6", "x", "-")]
    for k, lab, c, mk, ls in spec:
        ax[0].plot(Ts, rat[k], ls, color=c, marker=mk, ms=3, lw=1, label=lab)
    ax[0].axhline(1, color="0.8", lw=0.6, zorder=0); ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("Temperature $T$ (K)"); ax[0].set_ylabel("Ratio Fe / Ni"); ax[0].set_ylim(0.12, 300); ax[0].legend(frameon=False, fontsize=5.6, loc="lower left", ncol=2, handlelength=2.0, columnspacing=0.8, borderaxespad=0.2)
    # (b) spectral magnon heat capacity, (c) spectral G over phonon energy
    for m, r in R300.items():
        nq = len(r[r.particle == "magnon"]) or 1
        f = MEV * 1e30 / VOL[m] / r.q_idx.nunique()
        mg, ph = r[r.particle == "magnon"], r[r.particle == "phonon"]
        bm = np.geomspace(0.3, 800, 28); h, _ = np.histogram(mg.energy_meV, bm, weights=f * mg.energy_meV * dndT(mg.energy_meV, 300.0))
        ax[1].step(np.sqrt(bm[1:] * bm[:-1]), h / np.diff(bm), where="mid", color=COL[m], lw=1, label=LAB[m])
        bp = np.linspace(0, 40, 41); cp = ph.energy_meV * dndT(ph.energy_meV, 300.0)
        h, _ = np.histogram(ph.energy_meV, bp, weights=f * 1e12 * cp * ph.g); ax[2].step(bp[:-1] + 0.5, h / np.diff(bp) / 1e13, where="mid", color=COL[m], lw=1, label=LAB[m])
        mid, v = binned(ph.energy_meV.to_numpy(), ph.g.to_numpy(), np.linspace(0.5, 40, 40)); ax[3].plot(mid, v, color=COL[m], lw=1, label=LAB[m])
        mid, v = binned(mg.energy_meV.to_numpy(), mg.g.to_numpy(), np.geomspace(0.5, 800, 45)); ax[4].plot(mid, v, color=COL[m], lw=1, label=LAB[m])
    ax[1].axvline(KB * 300, color="0.7", ls=":", lw=0.8); ax[1].text(KB * 300 * 1.08, ax[1].get_ylim()[1] * 0.9 if False else 0, "")
    ax[1].set_xscale("log"); ax[1].set_xlabel("Magnon energy (meV)"); ax[1].set_ylabel(r"$dC_\mathrm{m}/dE$ (J m$^{-3}$ K$^{-1}$ meV$^{-1}$)")
    ax[2].set_xlabel("Phonon energy (meV)"); ax[2].set_ylabel(r"$dG_\mathrm{mp}/dE$ ($10^{13}$ W m$^{-3}$ K$^{-1}$ meV$^{-1}$)")
    ax[3].set_yscale("log"); ax[3].set_xlabel("Phonon energy (meV)"); ax[3].set_ylabel(r"$\gamma_\mathrm{p}^\mathrm{mp}$, bin mean (ps$^{-1}$)")
    ax[4].set_xscale("log"); ax[4].set_yscale("log"); ax[4].set_xlabel("Magnon energy (meV)"); ax[4].set_ylabel(r"$\gamma_\mathrm{m}^\mathrm{mp}$, bin mean (ps$^{-1}$)")
    for a_ in ax[1:5]:
        a_.legend(frameon=False, loc="best")
    ax[1].text(KB * 300 * 1.1, 0.02, r"$k_\mathrm{B}T$", transform=ax[1].get_xaxis_transform(), color="0.5", fontsize=7)
    # (f) factor budget at 300 K
    r3 = rat.loc[300.0]; coup = (SLC2["bccFe"] / SPIN["bccFe"] ** 2 / MASS["bccFe"]) / (SLC2["fccNi"] / SPIN["fccNi"] ** 2 / MASS["fccNi"])
    bars = [(r"$G_\mathrm{mp}$", r3.G, "k"), (r"$C_\mathrm{m}$", r3.Cm, "#7B4EA3"), (r"coupling $\sum J'^2/S^2M$", coup, "#E9A23B"),
            ("rest (phase space)", r3.G / r3.Cm / coup, "#2A9D8F"), (r"$C_\mathrm{p}$", r3.Cp, "0.6"), (r"$\langle\gamma_\mathrm{p}\rangle_c$", r3.gp_c, "0.35")]
    y = np.arange(len(bars))[::-1]
    for yy, (lab, v, c) in zip(y, bars):
        ax[5].barh(yy, np.log10(v), color=c, height=0.6); ax[5].text(np.log10(v) + (0.03 if v >= 1 else -0.03), yy, f"{v:.2g}", va="center", ha="left" if v >= 1 else "right", fontsize=7)
    ax[5].set_yticks(y, [b[0] for b in bars], fontsize=7); ax[5].axvline(0, color="0.5", lw=0.6)
    ax[5].axhline(y[3] - 0.5, color="0.8", lw=0.6, ls="--")
    ax[5].set_xlim(-0.6, 1.6); ax[5].set_xticks([-0.5, 0, 0.5, 1, 1.5], ["0.3", "1", "3", "10", "30"]); ax[5].set_xlabel("Fe / Ni at 300 K")
    ax[5].tick_params(axis="y", length=0); ax[5].yaxis.set_ticks_position("left")
    for a_, l in zip(ax, "abcdef"):
        a_.set_title(f"({l})", loc="left", fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/Gmp_FeNi_analysis.{ext}", dpi=300)
    print("coupling ratio Fe/Ni:", round(coup, 3), " rest at 300 K:", round(r3.G / r3.Cm / coup, 3))


if __name__ == "__main__":
    main()
