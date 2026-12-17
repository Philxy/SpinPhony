"""G_mp of fcc Ni at 300 K with all exchange constants Jij scaled by lambda (stiffness test), compared with bcc Fe.

Scaling Jij scales the whole magnon dispersion (no anisotropy in Ni) and leaves the spin-lattice coupling, the spin S and the phonons
unchanged, so the magnon-phonon vertex is the same in every run: only magnon population and phase space change.
Runs: Outputs/convergence_rel/Jscale_Ni_20261211 (lambda != 1, job 6502861) and the production 300 K run (lambda = 1),
both 40^3 full BZ, s = 0.2, same SpinPhony.py (md5 5925ccf2...). Fe: production 300 K run.
Stiffness D = median of eps/|q|^2 over the magnons with |q| < 0.25 1/A.
Output: Outputs/paper_JXC/Gmp_Ni_Jscale.{pdf,png,csv}
"""
import glob, os, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from analyze_Gmp_FeNi import per_run, COL, ROOT, OUT

NI = {1.0: f"{ROOT}/Tscan_rel_JXC_20261207/fccNi_JXC_N40_s0.2_T300K"}
for d in glob.glob(f"{ROOT}/Jscale_Ni_20261211/fccNi_JXC_J*_N40_s0.2_T300K"):
    if os.path.isfile(f"{d}/path_lifetimes.csv"):
        NI[float(re.search(r"_J(\d+p\d+)_", d).group(1).replace("p", "."))] = d
FE = f"{ROOT}/Tscan_rel_20261112/bccFe_N40_s0.2_T300K"
QMAX = 0.25


def stiffness(d):
    r = pd.read_csv(f"{d}/path_lifetimes.csv", comment="#", usecols=["particle", "energy_meV", "path_dist"])
    m = r[(r.particle == "magnon") & (r.path_dist > 1e-6) & (r.path_dist < QMAX)]
    return float(np.median(m.energy_meV / m.path_dist ** 2))


def main():
    rows = []
    for lam, d in sorted(NI.items()):
        s, _ = per_run("fccNi", d); s.update(lam=lam, D=stiffness(d), run=d); rows.append(s)
    s, _ = per_run("bccFe", FE); s.update(lam=np.nan, D=stiffness(FE), run=FE); rows.append(s)
    t = pd.DataFrame(rows); t["G_over_Cm"] = t.G / t.Cm
    t[["material", "lam", "D", "G", "Cm", "Cp", "Nm", "G_over_Cm", "gp_c", "git", "run"]].to_csv(f"{OUT}/Gmp_Ni_Jscale.csv", index=False)
    print(t[["material", "lam", "D", "G", "Cm", "Nm", "G_over_Cm"]].to_string(index=False))

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.direction": "in",
                         "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
    ni, fe = t[t.material == "fccNi"], t[t.material == "bccFe"].iloc[0]
    spec = [("G", r"$G_\mathrm{mp}$ (W m$^{-3}$ K$^{-1}$)", 1), ("Cm", r"$C_\mathrm{m}$ (J m$^{-3}$ K$^{-1}$)", 1),
            ("G_over_Cm", r"$G_\mathrm{mp}/C_\mathrm{m}$ (ps$^{-1}$)", 1e-12)]
    from matplotlib.ticker import FixedLocator, NullFormatter, FixedFormatter
    for var in ("D", "lam", "paper"):
        xk = "D" if var == "D" else "lam"
        fig, axs = plt.subplots(3, 1, sharex=True, figsize=(3.375, 3.25 if var == "paper" else 4.2), layout="constrained")
        if var == "paper":
            fig.get_layout_engine().set(h_pad=0.01, w_pad=0.01, hspace=0.0, wspace=0.0)
        for ax, (k, lab, sc), let in zip(axs, spec, "abc"):
            ax.plot(ni[xk], ni[k] * sc, "-o", color=COL["fccNi"], ms=4, lw=1, label=r"Ni, $J_{ij}\to\lambda J_{ij}$")
            p = ni[ni.lam == 1.0]
            ax.plot(p[xk], p[k] * sc, "o", ms=7, mfc="none", mec=COL["fccNi"], mew=1)
            if xk == "D":
                ax.plot(fe.D, fe[k] * sc, "D", color=COL["bccFe"], ms=5, label="Fe")
            else:                                                       # Fe has no lambda: its value as a horizontal line
                ax.axhline(fe[k] * sc, color=COL["bccFe"], lw=1, ls="--", label="Fe")
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylabel(lab)
            ax.text(0.03, 0.06, f"({let})", transform=ax.transAxes, va="bottom", fontweight="bold" if var == "paper" else "normal")
        if xk == "D":
            for _, r in ni.iterrows():
                axs[0].annotate(f"{r.lam:g}", (r.D, r.G), textcoords="offset points", xytext=(4, 3), fontsize=6, color=COL["fccNi"])
            tk, lim, xl, fn = [150, 200, 300, 500, 1000], (130, 1400), r"Spin-wave stiffness $D$ (meV $\mathrm{\AA}^2$)", "Gmp_Ni_Jscale"
        else:
            tk, lim, xl, fn = [0.25, 0.5, 1, 2], (0.22, 2.3), r"Exchange scaling factor $\lambda$", "Gmp_Ni_Jscale_lambda" + ("_paper" if var == "paper" else "")
        axs[0].legend(loc="upper right", frameon=False, handlelength=1.8, borderaxespad=0.3)
        axs[0].set_ylim(top=axs[0].get_ylim()[1] * (4 if var != "paper" else 2.5))
        if var == "paper":
            for ax in axs: ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=4)); ax.yaxis.set_minor_formatter(NullFormatter())
            for ax in axs: ax.yaxis.labelpad = 1
        axs[-1].xaxis.set_major_locator(FixedLocator(tk)); axs[-1].xaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in tk]))
        axs[-1].xaxis.set_minor_formatter(NullFormatter()); axs[-1].set_xlim(*lim); axs[-1].set_xlabel(xl)
        for ext in ("pdf", "png"):
            fig.savefig(f"{OUT}/{fn}.{ext}", dpi=300)
        plt.close(fig); print("->", f"{OUT}/{fn}.pdf")


if __name__ == "__main__":
    main()
