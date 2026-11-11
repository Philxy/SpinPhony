"""
Where does the bare magnon-phonon rate of a high-energy magnon come from?  (bcc Fe, numpy reference of ref_bare_rates.py, version 'tex' = what the kernels do)

Decomposes the rate of selected magnons into the contributions of the emitted/absorbed phonon (energy w_ph, |momentum| |p|) and evaluates the rate with
extra cut-offs: minimum phonon energy (the current kernels use 0.2 meV and a vertex cut-off 0.1 meV) and minimum phonon momentum (distance to Gamma).
Also prints omega*|V|^2 vs omega (constant = no acoustic suppression of the vertex, i.e. the sum-rule problem).

    python theory/checks/magph/cutoff_test.py [--mesh Inputs/bccFe/combined_band_20x20x20.h5] [--T 300] [--smearing 0.4]
"""
import argparse, sys
import numpy as np
sys.path.insert(0, "python"); sys.path.insert(0, "theory/checks/magph")
import ref_bare_rates as R

ap = argparse.ArgumentParser()
ap.add_argument("--mesh", default="Inputs/bccFe/combined_band_20x20x20.h5")
ap.add_argument("--T", type=float, default=300.0)
ap.add_argument("--smearing", type=float, default=0.4)
ap.add_argument("--nmodes", type=int, default=6)
a = ap.parse_args()

ref = R.Ref(a.mesh, a.T, a.T)
N = ref.N
HB = R.HBAR


def contributions(iq):
    """arrays (contribution to the rate [1/ps], phonon energy, phonon |momentum|) of all emission+absorption terms of magnon iq"""
    k = np.arange(N)
    ok0 = (k != ref.gamma_idx) & (ref.w_mg[k] >= R.ECUT) & (ref.w_mg[iq] >= R.ECUT)
    kq = ref.idx(ref.q_int[iq][None] - ref.q_int)
    kmq = ref.idx(ref.q_int - ref.q_int[iq][None])
    pref = 2 * np.pi / (HB * N)
    C, W, P, V2, PM = [], [], [], [], []
    for lam in range(3):
        w_em, w_ab = ref.w_ph[kq, lam], ref.w_ph[kmq, lam]
        qk = ref.qc[iq][None] - ref.qc
        kq_c = ref.qc - ref.qc[iq][None]
        Kq = np.broadcast_to(ref.qc[iq], (N, 3))
        Vv = ref.V(Kq, qk, kq, lam)                                  # tex 2.1: V_{q,q-k}
        for kind, w, B, dE, idxph in (("em", w_em, 1.0 + ref.np_[kq, lam] + ref.nm, ref.w_mg[iq] - ref.w_mg - w_em, kq),
                                      ("ab", w_ab, ref.np_[kmq, lam] - ref.nm, ref.w_mg[iq] - ref.w_mg + w_ab, kmq)):
            ok = ok0 & (w >= R.ECUT)
            d = R._delta(ref, dE, "mag", k, idxph, a.smearing, None, lam)
            C.append(pref * Vv * B * d * ok); W.append(w); P.append(np.linalg.norm(ref.qc[idxph], axis=1)); V2.append(Vv); PM.append(ref.w_mg.copy())
    return np.concatenate(C), np.concatenate(W), np.concatenate(P), np.concatenate(V2), np.concatenate(PM)


order = np.argsort(ref.w_mg)
nonG = [i for i in order if i != ref.gamma_idx]
picks = [nonG[int(f * (len(nonG) - 1))] for f in np.linspace(1.0, 0.45, a.nmodes)]      # from the band top downwards
print(f"mesh {a.mesh}, N={N}, T={a.T} K, smearing {a.smearing}; magnon band {ref.w_mg.min():.2f} .. {ref.w_mg.max():.1f} meV")
cuts = [0.2, 0.5, 1, 2, 4, 8, 16]
print("\nrate (1/ps) of magnons from the band top downward vs minimum phonon energy of the bath:")
print("  E_mag/meV  " + "  ".join(f"w>={c:<5g}" for c in cuts) + "   total  | hbar*gamma/E_mag")
store = {}
for iq in picks:
    C, W, P, V2, PM = contributions(iq)
    store[iq] = (C, W, P, V2, PM)
    r = [C[W >= c].sum() for c in cuts]
    print(f"  {ref.w_mg[iq]:8.1f}   " + "  ".join(f"{x:8.3g}" for x in r) + f"   {C.sum():8.3g} | {HB * C.sum() / ref.w_mg[iq]:.3f}")

iq = picks[0]
C, W, P, V2, PM = store[iq]
print(f"\nmagnon at {ref.w_mg[iq]:.1f} meV: contribution by phonon energy bin")
edges = [0, 0.2, 1, 2, 5, 10, 20, 30, 40]
tot = C.sum()
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (W >= lo) & (W < hi)
    print(f"  w_ph in [{lo:>4g},{hi:>4g}) meV: rate {C[m].sum():9.3g} 1/ps  ({100 * C[m].sum() / tot:5.1f} %)   mean omega*|V|^2 {np.mean(W[m & (W > 0)] * V2[m & (W > 0)]) if (m & (W > 0)).any() else float('nan'):.3g}")
print("\nvertex check, all modes: mean omega*|V|^2 (meV^3 units) in phonon-energy bins (constant => no acoustic suppression)")
for lo, hi in zip(edges[:-1], edges[1:]):
    sel = []
    for i in picks[:1]:
        pass
    m = (W >= max(lo, 0.1)) & (W < hi)
    if m.any():
        print(f"  [{lo:>4g},{hi:>4g}): omega*<|V|^2> = {np.mean(W[m] * V2[m]):.4g}   (n = {m.sum()})")

print("\nsame magnon: rate vs minimum energy of the PARTNER magnon (cut on modes close to Gamma of the magnon bath)")
for c in (0.2, 5, 10, 20, 50, 100, 200):
    print(f"  partner magnon E >= {c:>5g} meV: rate {C[PM >= c].sum():8.3g} 1/ps ({100 * C[PM >= c].sum() / tot:5.1f} %)")
print("\nsame magnon: rate vs minimum |momentum| of the emitted phonon (units 1/A; zone boundary ~ 1.1 1/A)")
for c in (0.0, 0.1, 0.2, 0.4, 0.6, 0.8):
    print(f"  |p| >= {c:>4g}: rate {C[P >= c].sum():8.3g} 1/ps ({100 * C[P >= c].sum() / tot:5.1f} %)")
