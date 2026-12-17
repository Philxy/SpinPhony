"""
Bare scattering rates of CrI3 (eigenmode-basis vertices) versus mode energy, linear energy axis: magnons (left) and phonons (right).

    python python/plot_lifetimes_CrI3_bare.py [--runs DIR [DIR ...]] [--out_dir Outputs/paper]

Every point is one mode (q, branch) of the full 12^3 BZ; the rate is gamma_ps-1 of path_lifetimes.csv (magnon-phonon channels, gamma_exch + gamma_rel).
Default: the three broadenings sigma = 0.2, 1, 2 meV of Outputs/bare_multisub/cri3_bare_20261117 (15 K). Modes with rate 0 (below the 0.2 meV cut-off,
or without a partner on the energy shell) are not shown; their number is printed.
"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=[f"Outputs/bare_multisub/cri3_bare_20261117/CrI3_N12_s{s}" for s in ("0.2", "1", "2")])
    ap.add_argument("--out_dir", default="Outputs/paper")
    a = ap.parse_args(); P.style()
    cols = ["#4c78a8", "#f28e2b", "#e15759", "#59a14f"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for run, col in zip(a.runs, cols):
        df = pd.read_csv(os.path.join(run, "path_lifetimes.csv"), comment="#")
        sig = None
        pf = os.path.join(run, "params.txt")
        if os.path.exists(pf):
            sig = dict(l.strip().split("=", 1) for l in open(pf) if "=" in l).get("smearing")
        for ax, part in zip(axs, ("magnon", "phonon")):
            d = df[df.particle == part]
            g = P.rate(d, "mp"); E = d.energy_meV.to_numpy(float)
            ok = np.isfinite(g) & (g > 0) & (E > 0.2)
            print(f"{os.path.basename(run)} {part}: {ok.sum()} of {len(d)} modes shown, {(~ok).sum()} without rate; median rate {np.median(g[ok]):.3g} ps^-1")
            ax.plot(E[ok], g[ok], ".", ms=1.6, alpha=0.35, color=col, rasterized=True, label=rf"$\sigma={float(sig):g}$ meV" if sig and part == "magnon" else None)
    axs[0].set_ylabel(r"scattering rate $\gamma$ (ps$^{-1}$)")
    for ax, t in zip(axs, ("magnons", "phonons")):
        ax.set_yscale("log"); ax.set_xlabel("energy (meV)"); ax.set_title(rf"CrI$_3$ {t}, bare, $12^3$ grid, 15 K", fontsize=8)
    axs[0].legend(frameon=False, fontsize=6.5, markerscale=6, loc="lower right")
    for ax, l in zip(axs, "ab"): ax.text(0.03, 0.95, f"({l})", transform=ax.transAxes, fontweight="bold", va="top")
    fig.tight_layout(); P.save(fig, a.out_dir, "lifetimes_CrI3_bare_12")
if __name__ == "__main__": main()
