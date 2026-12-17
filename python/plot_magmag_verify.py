"""
Figures of the four-magnon rate verification (python/verify_magmag.py, Outputs/magmag_dev/mm_verify.sh).

    python python/plot_magmag_verify.py --dir Outputs/magmag_dev/verify --out Outputs/magmag_dev/verify/figures

magmag_verify_T  (check 2, bcc Fe, 40^3, snapped bonds): (a) gamma_mm (filled) and gamma_mp,c (open; conserving magnon-phonon,
                 SpinPhony --full_bz) vs magnon energy at T = 100/300/600/1000 K (medians in log-energy bins); (b) ratio
                 gamma_mm / gamma_mp,c per bin; (c) BZ-mean rates vs T with T^2 and T^{5/2} guides.
magmag_verify_harris (check 1, simple-cubic NN ferromagnet): (a) gamma vs ka along [100] against the Harris et al. leading-log
                 formula; (b) gamma / gamma_Harris; (c) local exponent d ln gamma / d ln T vs the prediction 2 + 2/ln(kT/eps).
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_Gmp_rel_paper import save, style
from plot_magnon_rates_all import grid_key

COL = 3.375
TS = [100, 300, 600, 1000]
CT = {100: "#0072B2", 300: "#009E73", 600: "#E69F00", 1000: "#D55E00"}


def binned(E, g, edges):
    ib = np.digitize(E, edges)
    x, y = [], []
    for i in range(1, len(edges)):
        s = (ib == i) & (g > 0)
        if s.sum() >= 3:
            x.append(np.exp(np.mean(np.log(E[s]))))
            y.append(np.median(g[s]))
    return np.array(x), np.array(y)


def tscan(a):
    edges = np.logspace(np.log10(3.0), np.log10(560.0), 26)
    fig, axs = plt.subplots(3, 1, figsize=(COL, 6.2), gridspec_kw=dict(height_ratios=[1.4, 0.9, 1.0]))
    rows = []
    for T in TS:
        mm = pd.read_csv(os.path.join(a.dir, a.tscan, f"magmag_rates_T{T}.csv"), comment="#")
        mpf = os.path.join(a.dir, f"mp40_T{T}", "path_lifetimes.csv")
        if not os.path.exists(mpf):
            print(f"missing {mpf}")
            continue
        mp = pd.read_csv(mpf, comment="#")
        mp = mp[mp.particle == "magnon"]
        Em, gmm = mm.energy_meV.to_numpy(), mm["gamma_mm_ps-1"].to_numpy()
        Ep, gmp = mp.energy_meV.to_numpy(), mp["gamma_exch_ps-1"].to_numpy()
        am, ap_ = Em > 0.2, Ep > 0.2
        xm, ym = binned(Em[am], gmm[am], edges)
        xp, yp = binned(Ep[ap_], gmp[ap_], edges)
        axs[0].loglog(xm, ym, "o-", color=CT[T], ms=2.5, lw=0.8, label=f"{T} K")
        axs[0].loglog(xp, yp, "o--", color=CT[T], ms=2.5, lw=0.8, mfc="white")
        # ratio of the bin medians (the two files may be on different grids: 4-magnon 20^3 / 40^3, magnon-phonon 40^3)
        ib_m, ib_p = np.digitize(Em[am], edges), np.digitize(Ep[ap_], edges)
        xr, yr = [], []
        for i in range(1, len(edges)):
            sm, sp = (ib_m == i) & (gmm[am] > 0), (ib_p == i) & (gmp[ap_] > 0)
            if sm.sum() >= 3 and sp.sum() >= 3:
                xr.append(np.sqrt(edges[i - 1] * edges[i]))
                yr.append(np.median(gmm[am][sm]) / np.median(gmp[ap_][sp]))
        axs[1].loglog(xr, yr, "o-", color=CT[T], ms=2.5, lw=0.8)
        lo_m, lo_p = am & (Em < 20), ap_ & (Ep < 20)
        print(f"T = {T:5d} K: <gamma_mm> {gmm[am].mean():.4e}  <gamma_mp,c> {gmp[ap_].mean():.4e} ps^-1  ratio of means "
              f"{gmm[am].mean() / gmp[ap_].mean():.3f}, max bin ratio {max(yr):.2f} at {xr[int(np.argmax(yr))]:.0f} meV;  eps < 20 meV: "
              f"mm {gmm[lo_m].mean():.3e}, mp,c {gmp[lo_p].mean():.3e}")
        rows.append((T, gmm[am].mean(), gmp[ap_].mean()))
    axs[0].plot([], [], "o-", color="k", ms=2.5, lw=0.8, label="four-magnon")
    axs[0].plot([], [], "o--", color="k", ms=2.5, lw=0.8, mfc="white", label="magnon-phonon (cons.)")
    axs[0].set_ylabel(r"$\gamma_{\mathbf{k}}$ (ps$^{-1}$)")
    axs[0].set_xlabel(r"$\epsilon_{\mathbf{k}}$ (meV)")
    axs[0].set_ylim(3e-5, None)
    axs[0].legend(frameon=False, fontsize=5.5, ncol=2, loc="lower right")
    axs[1].axhline(1, color="0.6", lw=0.6)
    axs[1].set_ylabel(r"$\gamma_{\mathrm{mm}}/\gamma_{\mathrm{mp,c}}$")
    axs[1].set_xlabel(r"$\epsilon_{\mathbf{k}}$ (meV)")
    if rows:
        R = np.array(rows)
        axs[2].loglog(R[:, 0], R[:, 1], "s-", color="#D55E00", ms=3, lw=0.9, label="four-magnon")
        axs[2].loglog(R[:, 0], R[:, 2], "o--", color="#0072B2", ms=3, lw=0.9, mfc="white", label="magnon-phonon (cons.)")
        Tg = np.array([100, 1000.0])
        for p, ls in [(2, ":"), (2.5, "-.")]:
            axs[2].loglog(Tg, R[0, 1] * (Tg / 100) ** p, ls, color="0.5", lw=0.7, label=rf"$\propto T^{{{p:g}}}$")
        axs[2].legend(frameon=False, fontsize=5.5)
        for i in range(1, len(R)):
            print(f"   effective exponent of <gamma_mm> {R[i-1,0]:.0f}->{R[i,0]:.0f} K: "
                  f"{np.log(R[i,1]/R[i-1,1])/np.log(R[i,0]/R[i-1,0]):.2f};  <gamma_mp,c>: {np.log(R[i,2]/R[i-1,2])/np.log(R[i,0]/R[i-1,0]):.2f}")
    axs[2].set_xlabel(r"$T$ (K)")
    axs[2].set_ylabel(r"$\langle\gamma\rangle_{\mathrm{BZ}}$ (ps$^{-1}$)")
    for ax, l in zip(axs, "abc"):
        ax.text(0.02, 0.88, f"({l})", transform=ax.transAxes, fontsize=8)
    axs[0].set_title(rf"bcc Fe, 4-magnon {a.tscan[-2:]}$^3$, magnon-phonon $40^3$, $T_{{\mathrm{{m}}}} = T_{{\mathrm{{p}}}} = T$", fontsize=7)
    fig.tight_layout(h_pad=0.3)
    save(fig, a.out, "magmag_verify_T")


def harris(a):
    f = os.path.join(a.dir, a.harris, "harris_sc.csv")
    if not os.path.exists(f):
        print(f"missing {f}")
        return
    d = pd.read_csv(f, comment="#")
    d = d.rename(columns={"base_smearing": "smear", "kT_over_JS": "kTJS", "gamma_ps-1": "gamma", "gamma_harris_ps-1": "gamma_H"})
    d["grid"] = d.grid.astype(int)
    d = d[d.eps_meV < d.kTJS * 10.0 / 3.0]          # leading-log formula only meaningful for eps < k_BT (JS = 10 meV)
    fig, axs = plt.subplots(3, 1, figsize=(COL, 6.2))
    cols = ["#0072B2", "#009E73", "#E69F00", "#D55E00"]
    mk = {g: m for g, m in zip(sorted(d.grid.unique()), "o^s")}
    sm0 = a.smear if a.smear in set(d.smear) else sorted(d.smear.unique())[-1]
    for (kt, c) in zip(sorted(d.kTJS.unique()), cols):
        for g in sorted(d.grid.unique()):
            s = d[(d.kTJS == kt) & (d.grid == g) & (d.smear == sm0)].sort_values("ka")
            lab = rf"$k_BT/JS = {kt:g}$" if g == d.grid.max() else None
            axs[0].loglog(s.ka, s.gamma, mk[g], color=c, ms=2.5, mfc="none" if g != d.grid.max() else c, label=lab)
            axs[1].loglog(s.ka, s.gamma / s.gamma_H, mk[g], color=c, ms=2.5, mfc="none" if g != d.grid.max() else c)
        s = d[(d.kTJS == kt) & (d.grid == d.grid.max()) & (d.smear == sm0)].sort_values("ka")
        axs[0].loglog(s.ka, s.gamma_H, "-", color=c, lw=0.7)
    axs[0].set_ylabel(r"$\gamma_k$ (ps$^{-1}$)")
    axs[0].legend(frameon=False, fontsize=5.5)
    axs[1].axhline(1, color="0.6", lw=0.6)
    axs[1].set_ylabel(r"$\gamma/\gamma_{\mathrm{Harris}}$")
    axs[1].set_xlabel(r"$ka$ along [100]")
    axs[0].set_xlabel(r"$ka$ along [100]")
    # local T exponent between neighbouring kT/JS at fixed k (largest grid)
    g = d.grid.max()
    kts = sorted(d.kTJS.unique())
    for i in range(1, len(kts)):
        A = d[(d.kTJS == kts[i - 1]) & (d.grid == g) & (d.smear == sm0)].set_index("ka").gamma
        B = d[(d.kTJS == kts[i]) & (d.grid == g) & (d.smear == sm0)].set_index("ka").gamma
        j = A.index.intersection(B.index)
        p = np.log(B[j] / A[j]) / np.log(kts[i] / kts[i - 1])
        axs[2].semilogx(j, p, "o", color=cols[i], ms=2.5, label=rf"{kts[i-1]:g}$\to${kts[i]:g}")
    axs[2].axhline(2.5, color="0.5", ls="-.", lw=0.7)
    axs[2].axhline(2.0, color="0.5", ls=":", lw=0.7)
    axs[2].set_xlabel(r"$ka$ along [100]")
    axs[2].set_ylabel(r"$d\ln\gamma/d\ln T$")
    axs[2].legend(frameon=False, fontsize=5.5, title=r"$k_BT/JS$", title_fontsize=5.5)
    for ax, l in zip(axs, "abc"):
        ax.text(0.02, 0.88, f"({l})", transform=ax.transAxes, fontsize=8)
    from matplotlib.ticker import NullFormatter
    for ax in axs:
        ax.xaxis.set_minor_formatter(NullFormatter())
    axs[0].set_title(rf"simple cubic ({a.harris}), $S=1$, $J = 10$ meV, smearing {sm0:g}", fontsize=7)
    fig.tight_layout(h_pad=0.3)
    save(fig, a.out, f"magmag_verify_{a.harris}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="Outputs/magmag_dev/verify")
    ap.add_argument("--tscan", default="tscan40")
    ap.add_argument("--out", default=None)
    ap.add_argument("--harris", default="harris")
    ap.add_argument("--smear", type=float, default=0.15)
    a = ap.parse_args()
    a.out = a.out or os.path.join(a.dir, "figures")
    style()
    tscan(a)
    harris(a)


if __name__ == "__main__":
    main()
