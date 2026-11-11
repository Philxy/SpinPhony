"""
Long-wavelength limit of the bare vertex: a magnon with q -> 0 is a rigid rotation of all spins, which leaves the (Heisenberg-like) exchange invariant, so the
amplitude to annihilate (or create) a q -> 0 magnon must vanish, V ~ q^2 (cf. magnetoelastic coupling ~ B' eps (grad m)^2).  Checks |W|^2 = omega |V|^2 (2M/hbar^2)
as a function of the annihilated-magnon momentum |q| for fixed phonon momentum Q (bcc Fe, 20^3 mesh, version 'tex' bookkeeping V_{K=Q+q,Q}, annihilated momentum q).

    python theory/checks/magph/vertex_q0_limit.py [--mesh ...]
"""
import argparse, sys
import numpy as np
sys.path.insert(0, "python"); sys.path.insert(0, "theory/checks/magph")
import ref_bare_rates as R

ap = argparse.ArgumentParser()
ap.add_argument("--mesh", default="Inputs/bccFe/combined_band_20x20x20.h5")
a = ap.parse_args()
ref = R.Ref(a.mesh, 300.0, 300.0)
N = ref.N
rng = np.random.default_rng(1)
Qidx = rng.choice([i for i in range(N) if i != ref.gamma_idx and ref.w_ph[i, 2] > 15.0], 12, replace=False)
print(f"{len(Qidx)} phonon momenta Q (|Q| = {np.round(np.linalg.norm(ref.qc[Qidx], axis=1), 2)} 1/A), all branches; W2 = omega|V|^2 * 2M/hbar^2  [(meV/A)^2]")
# annihilated magnon momenta along the three cubic directions: q = n * dq
step = ref.qc[1] if np.linalg.norm(ref.qc[1]) > 0 else ref.qc[2]
shell = np.argsort(np.linalg.norm(ref.qc, axis=1))
# take all grid points sorted by |q|, bin by |q|
qn = np.linalg.norm(ref.qc, axis=1)
bins = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5]
fac = 2 * ref.mass / R.HBAR ** 2
print("  |q| bin (1/A)    mean W2 over branches, Q, directions     ratio to the last bin")
res = []
for lo, hi in zip(bins[:-1], bins[1:]):
    sel = np.where((qn > max(lo, 1e-9)) & (qn <= hi))[0]
    sel = sel[:400]
    if len(sel) == 0:
        res.append(np.nan); continue
    vals = []
    for j in Qidx:
        Q = ref.qc[j]
        K = Q[None] + ref.qc[sel]
        for lam in range(3):
            V = ref.V(K, np.broadcast_to(Q, K.shape), j, lam)          # |V|^2, annihilated magnon momentum K-Q = q
            vals.append(V * ref.w_ph[j, lam] * fac)
    res.append(np.mean(vals))
for (lo, hi), r in zip(zip(bins[:-1], bins[1:]), res):
    print(f"  ({lo:4.2f},{hi:4.2f}]      {r:12.4g}               {r / res[-1] if np.isfinite(r) else float('nan'):8.4f}")
print("expected for a rotation-invariant coupling: W2 ~ q^4 (ratio falls by 16 per doubling of q at small q); a plateau means the q -> 0 magnon couples (rotational invariance broken).")
