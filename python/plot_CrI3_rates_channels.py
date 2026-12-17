"""
CrI3 bare magnon-phonon scattering rates versus mode energy, split into the magnon-number-conserving channel (gamma_exch) and the
relativistic, number non-conserving channel (gamma_rel), magnons (left) and phonons (right). One point per mode (q, branch) of the full BZ.

    python python/plot_CrI3_rates_channels.py [--run Outputs/convergence_rel/conv_rel_CrI3_N32_20261118/CrI3_N32_s0.2] [--out_dir Outputs/paper]

All columns come from ONE path_lifetimes.csv (same run). Modes with rate 0 cannot be drawn on the log axis; their number is printed.
"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="Outputs/convergence_rel/conv_rel_CrI3_N32_20261118/CrI3_N32_s0.2"); ap.add_argument("--out_dir", default="Outputs/paper")
a = ap.parse_args(); P.style(); os.makedirs(a.out_dir, exist_ok=True)
prm = dict(l.strip().split("=", 1) for l in open(os.path.join(a.run, "params.txt")) if "=" in l)
df = pd.read_csv(os.path.join(a.run, "path_lifetimes.csv"), comment="#")
COL = {("magnon", "exch"): "#C85A32", ("phonon", "exch"): "#1D4E89", ("magnon", "rel"): "#E3B505", ("phonon", "rel"): "#3A8B4F"}
LAB = {"exch": "number-conserving", "rel": "relativistic"}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
print(f"run {a.run}: N={prm.get('N')}, sigma={prm.get('smearing')}, T={prm.get('T')} K")
for ax, part in zip(axs, ("magnon", "phonon")):
    d = df[df.particle == part]
    for ch in ("exch", "rel"):
        g = d[f"gamma_{ch}_ps-1"].to_numpy(); e = d.energy_meV.to_numpy(); ok = g > 0
        print(f"  {part:6s} {ch:4s}: {len(g)} modes, {ok.sum()} with rate > 0, max {g.max():.3e} /ps, mean over all {g.mean():.3e} /ps")
        if ok.any(): ax.scatter(e[ok], g[ok], s=1.2, lw=0, alpha=0.5, color=COL[(part, ch)], label=LAB[ch], rasterized=True)
        else: ax.text(0.97, 0.05 if ch == "rel" else 0.12, f"{LAB[ch]}: identically 0", transform=ax.transAxes, ha="right", color=COL[(part, ch)], fontsize=7)
    ax.set_yscale("log"); ax.set_xlabel("Energy (meV)"); ax.set_title(f"({'ab'[part == 'phonon']}) {part}s", fontsize=8)
    ax.legend(frameon=False, fontsize=6.5, markerscale=5, loc="upper left")
axs[0].set_ylabel(r"$\gamma$ (ps$^{-1}$)")
fig.tight_layout(); P.save(fig, a.out_dir, "CrI3_rates_exch_rel_vs_E")
out = os.path.join(a.out_dir, "CrI3_rates_exch_rel.csv")
df[["q_idx", "particle", "branch", "energy_meV", "gamma_exch_ps-1", "gamma_rel_ps-1", "gamma_ps-1", "tau_ps"]].to_csv(out, index=False); print("wrote", out)
