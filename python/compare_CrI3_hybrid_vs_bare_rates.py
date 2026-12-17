"""
CrI3: hybrid (magnon-polaron) path lifetimes versus the current bare eigenmode-basis scattering rates, mode by mode, full 12^3 BZ.

    python python/compare_CrI3_hybrid_vs_bare_rates.py [--hyb DIR] [--bare DIR [DIR ...]] [--slc DIR] [--out_dir Outputs/paper]

--hyb  : hybrid_path_lifetimes.csv of a --no_slc run (bare limit: hybrid modes = bare modes), default the 10 K run of Outputs/scans/CrI3_fullbz_Tscan_20261106
         (git 05caa93, smearing scale 0.15, min_sigma 0.001).  It also contains that run's own (old-code) path_lifetimes.csv.
--bare : current bare runs (path_lifetimes.csv, gamma_exch), default Outputs/convergence_rel/Tscan_rel_CrI3_20261117/CrI3_N12_s{0.2,1}_T10K (git 35a1eae).
--slc  : optional hybrid run WITH spin-lattice coupling at the same T (default Outputs/CrI3_pump: 10 K, scale 0.15, min_sigma 0.1; rates of the
         equilibrium state before the pump), drawn in the gamma-vs-E panels only (its modes are mixed, so no mode-by-mode ratio).
Matching: per q point the 26 modes of both files are sorted by energy and paired; the energy mismatch is printed (must be ~0 for --no_slc).
Magnon-like = mag_character > 0.5 in the hybrid file.
"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P

ap = argparse.ArgumentParser()
ap.add_argument("--hyb", default="Outputs/scans/CrI3_fullbz_Tscan_20261106/CrI3_fullbz_T10K")
ap.add_argument("--bare", nargs="+", default=[f"Outputs/convergence_rel/Tscan_rel_CrI3_20261117/CrI3_N12_s{s}_T10K" for s in ("0.2", "1")])
ap.add_argument("--slc", default="Outputs/CrI3_pump"); ap.add_argument("--out_dir", default="Outputs/paper")
a = ap.parse_args(); P.style(); os.makedirs(a.out_dir, exist_ok=True)
rd = lambda d, f: pd.read_csv(os.path.join(d, f), comment="#")


def pair(hyb, bare, gcol):
    """sort both by (q_idx, energy) and pair row by row; returns energy, magnon flag, gamma_hyb, gamma_bare"""
    h = hyb.sort_values(["q_idx", "energy_meV"]).reset_index(drop=True); b = bare.sort_values(["q_idx", "energy_meV"]).reset_index(drop=True)
    assert len(h) == len(b) and (h.q_idx.values == b.q_idx.values).all(), "mode sets differ"
    dE = np.abs(h.energy_meV.values - b.energy_meV.values)
    return h.energy_meV.values, (h.mag_character.values > 0.5), h["gamma_ps-1"].values, b[gcol].values, dE, b.particle.values


hyb = rd(a.hyb, "hybrid_path_lifetimes.csv"); GMIN = 1e-10   # ps^-1; smaller hybrid rates are round-off of the ~1e-20 magnon weight of no-SLC phonons, treated as 0
hyb.loc[hyb["gamma_ps-1"] < GMIN, "gamma_ps-1"] = 0.0
sets = [(f"old bare ({os.path.basename(a.hyb)}, same run)", rd(a.hyb, "path_lifetimes.csv"), "gamma_ps-1")]
for d in a.bare: sets.append((f"current bare {os.path.basename(d)}", rd(d, "path_lifetimes.csv"), "gamma_exch_ps-1"))
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.4), sharex="col")
cols = ["0.55", "#C85A32", "#E3B505", "#3A8B4F"]
for j, part in enumerate(("magnon", "phonon")):
    ax = axs[0, j]
    E, mag, gh, _, _, _ = pair(hyb, sets[1][1], sets[1][2]); sel = mag if part == "magnon" else ~mag; ok = sel & (gh > 0)
    ax.scatter(E[ok], gh[ok], s=1.5, lw=0, color="k", alpha=0.6, label="hybrid, no SLC", rasterized=True, zorder=3)
    if a.slc and os.path.exists(os.path.join(a.slc, "hybrid_path_lifetimes.csv")):
        s = rd(a.slc, "hybrid_path_lifetimes.csv"); ss = s[(s.mag_character > 0.5) == (part == "magnon")]; ss = ss[ss["gamma_ps-1"] > GMIN]
        ax.scatter(ss.energy_meV, ss["gamma_ps-1"], s=1.5, lw=0, color="#7B4EA3", alpha=0.35, label="hybrid, SLC on", rasterized=True, zorder=1)
    for (lab, b, gc), c in zip(sets[1:], cols[1:]):
        bb = b[b.particle == part]; bb = bb[bb[gc] > GMIN]; ax.scatter(bb.energy_meV, bb[gc], s=1.5, lw=0, color=c, alpha=0.4, label=lab.replace("current bare CrI3_N12_", "bare "), rasterized=True, zorder=2)
    ax.set_yscale("log"); ax.set_title(f"({'ab'[j]}) {part}s, 12$^3$, 10 K", fontsize=8); ax.legend(frameon=False, fontsize=5.5, markerscale=4, loc="lower right")
    ax = axs[1, j]
    print(f"\n{part}s:")
    for (lab, b, gc), c in zip(sets, cols):
        E, mag, gh, gb, dE, pb = pair(hyb, b, gc); sel = (mag if part == "magnon" else ~mag) & (gh > 0) & (gb > GMIN)
        r = gh[sel] / gb[sel]; ax.scatter(E[sel], r, s=1.2, lw=0, color=c, alpha=0.4, label=lab.replace("current bare CrI3_N12_", "bare "), rasterized=True)
        agree = np.mean((mag if part == "magnon" else ~mag) == (pb == part))
        print(f"  vs {lab:45s}: max |dE| {dE.max():.1e} meV, particle labels agree {100*agree:.2f} %, {sel.sum()} modes with both > 0, "
              f"gamma_hyb/gamma_bare median {np.median(r):.3f}, quartiles {np.percentile(r,25):.3f}..{np.percentile(r,75):.3f}, ratio of sums {gh[sel].sum()/gb[sel].sum():.3f}")
    ax.axhline(1, color="k", lw=0.6, ls=":"); ax.set_yscale("log"); ax.set_ylim(1e-3, 1e3); ax.set_xlabel("Energy (meV)"); ax.legend(frameon=False, fontsize=5.5, markerscale=4, loc="upper right")
axs[0, 0].set_ylabel(r"$\gamma$ (ps$^{-1}$)"); axs[1, 0].set_ylabel(r"$\gamma_\mathrm{hyb}/\gamma_\mathrm{bare}$")
fig.tight_layout(); P.save(fig, a.out_dir, "CrI3_hybrid_vs_bare_rates")
