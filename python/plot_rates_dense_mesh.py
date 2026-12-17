"""
bcc Fe, T = 300 K, s = 0.2: magnon-phonon scattering rates on the dense convergence meshes (conv_remag_Fe_20261208, one commit, unsnapped).
Figure 1  rates_rel_dense.{pdf,png}:  relativistic (non-conserving) rate vs energy, magnons (a) and phonons (b), N = 40 vs N = 80.
Figure 2  rates_perk_convergence.{pdf,png}:  rate at fixed q points vs mesh N (every N whose mesh contains that q),
          exchange (a: magnons, c: phonons) and relativistic (b: magnons, d: phonons).
    python3 python/plot_rates_dense_mesh.py [--snapped DIR]   (DIR: a snapped run's folder, overlaid in Fig. 1 as a third set)
"""
import argparse, os, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

ROOT = "Outputs/convergence_rel/conv_remag_Fe_20261208"
OUT = "Outputs/paper_JXC/rates_dense"
COLS = ["qx", "qy", "qz", "particle", "branch", "energy_meV", "gamma_exch_ps-1", "gamma_rel_ps-1"]
E_MIN = 0.2
FLOOR = 1e-14   # rates below this are Gaussian-tail round-off (down to 1e-35), not shown
# magnon q points (fractional) on the 40, 60 and 80 meshes, increasing energy; (0.025,0,0) only on 40 and 80
QM = [(0.025, 0, 0), (0.95, 0, 0), (0.95, 0.05, 0), (0.05, 0, 0), (0.95, 0.95, 0.05), (0.95, 0.95, 0), (0.9, 0.05, 0), (0.9, 0, 0)]
QP = [(0.025, 0, 0), (0.05, 0, 0), (0.05, 0.05, 0), (0.95, 0.05, 0), (0.1, 0, 0)]


def params(d):
    return dict(re.findall(r"^(\w+)=(.*)$", open(os.path.join(d, "params.txt")).read(), re.M))


def load(d):
    r = pd.read_csv(os.path.join(d, "path_lifetimes.csv"), comment="#", usecols=COLS)
    return r[r.energy_meV > E_MIN]


def style():
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True, "pdf.fonttype": 42, "font.family": "serif", "mathtext.fontset": "dejavuserif"})


def at(r, q, N, particle):
    i = np.round(np.array(q) * N)
    if not np.allclose(i, np.array(q) * N, atol=1e-6):
        return None
    m = (r.particle == particle) & np.isclose(r.qx, i[0] / N) & np.isclose(r.qy, i[1] / N) & np.isclose(r.qz, i[2] / N)
    return r[m].sort_values("branch")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--snapped", default=None); a = ap.parse_args(); style(); os.makedirs(OUT, exist_ok=True)
    runs = {N: f"{ROOT}/bccFe_N{N}_s0.2" for N in (40, 50, 60, 70, 80)}
    P = {N: params(d) for N, d in runs.items()}
    assert len({p["git_commit"] for p in P.values()}) == 1 and all(float(p["T"]) == 300 and float(p["smearing"]) == 0.2 for p in P.values())
    R = {N: load(d) for N, d in runs.items()}

    # ---- Figure 1: relativistic rates vs energy, N = 40 vs 80 (+ snapped)
    sets = [("$N=40$", R[40], dict(s=6, c="#9aa5b1", marker="o", lw=0)), ("$N=80$", R[80], dict(s=1.5, c="#1D4E89", marker="o", lw=0))]
    if a.snapped:
        ps = params(a.snapped); sets.append((f"$N={ps['N']}$, snapped", load(a.snapped), dict(s=8, facecolors="none", edgecolors="#C85A32", marker="o", lw=0.5)))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True, layout="constrained")
    for ax, part, lab in zip(axs, ("magnon", "phonon"), ("(a) magnons", "(b) phonons")):
        for name, r, kw in sets:
            g = r[(r.particle == part) & (r["gamma_rel_ps-1"] > FLOOR)]
            ax.scatter(g.energy_meV, g["gamma_rel_ps-1"], label=f"{name} ({len(g)} modes)", rasterized=True, **kw)
        ax.set_yscale("log"); ax.set_ylim(FLOOR, 1e-3); ax.set_xlabel("Energy (meV)"); ax.text(0.97, 0.95, lab, transform=ax.transAxes, va="top", ha="right")
        ax.legend(loc="lower left", frameon=False, markerscale=2)
    axs[0].set_ylabel(r"$\gamma^{\mathrm{rel}}$ (ps$^{-1}$)")
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/rates_rel_dense.{ext}", dpi=300)

    # ---- Figure 2: per-q convergence
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0), sharex=True, layout="constrained")
    cm = plt.get_cmap("viridis")
    rows = []
    for col, (part, QS) in enumerate((("magnon", QM), ("phonon", QP))):
        for k, q in enumerate(QS):
            c = cm(k / max(1, len(QS) - 1))
            for b in ((0,) if part == "magnon" else (0, 1, 2)):
                pts = []
                for N, r in R.items():
                    s = at(r, q, N, part)
                    if s is None or len(s) <= b:
                        continue
                    row = s.iloc[b]; pts.append((N, row.energy_meV, row["gamma_exch_ps-1"], row["gamma_rel_ps-1"]))
                    rows.append(dict(particle=part, q=str(q), branch=b, N=N, E_meV=row.energy_meV, gamma_exch=row["gamma_exch_ps-1"], gamma_rel=row["gamma_rel_ps-1"]))
                if not pts:
                    continue
                pts = np.array(pts); ls = ("-", "--", ":")[b]
                lab = f"{pts[0, 1]:.1f} meV" if part == "magnon" else (f"{q}" if b == 0 else None)
                axs[0, col].plot(pts[:, 0], pts[:, 2], ls, marker="o", ms=3, color=c, label=lab)
                if (pts[:, 3] > FLOOR).any():
                    axs[1, col].plot(pts[:, 0], np.where(pts[:, 3] > FLOOR, pts[:, 3], np.nan), ls, marker="o", ms=3, color=c)
    for ax in axs.ravel():
        ax.set_yscale("log")
    for ax in axs[1]:
        ax.set_xlabel(r"Mesh size $N$"); ax.set_xticks([40, 50, 60, 70, 80])
    axs[0, 0].set_ylabel(r"$\gamma^{\mathrm{exch}}$ (ps$^{-1}$)"); axs[1, 0].set_ylabel(r"$\gamma^{\mathrm{rel}}$ (ps$^{-1}$)")
    for ax, t in zip(axs.ravel(), ("(a) magnons", "(b) phonons", "(c) magnons", "(d) phonons")):
        ax.set_title(t, fontsize=8, loc="left")
    axs[0, 0].legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.08), fontsize=6, title="magnon energy", title_fontsize=6)
    axs[0, 1].legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.08), fontsize=6, title="phonon q (fractional); branch 1/2/3: solid/dashed/dotted", title_fontsize=6)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/rates_perk_convergence.{ext}", dpi=300)
    t = pd.DataFrame(rows); t.to_csv(f"{OUT}/rates_perk_convergence.csv", index=False)
    piv = t.pivot_table(index=["particle", "q", "branch"], columns="N", values=["gamma_exch", "gamma_rel"])
    print(piv.to_string(float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
