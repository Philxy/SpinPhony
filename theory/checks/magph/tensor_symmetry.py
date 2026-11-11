"""
Does the SLC tensor satisfy the symmetries used to derive W^{+-} (theory/mag_ph.txt, around Eq. for W^{+-})?

  (S1)  J~^{ab,mu}(p, q) = J~^{ba,mu}(-p-q, q)       (exchange symmetry (i,a) <-> (j,b), merges b b^+ and b^+ b into the factor 1/sqrt(S S) instead of 1/(2 sqrt(S S)))
  (S2)  J~^{zz,mu}(-q, q) = J~^{zz,mu}(0, q)         (merges the two longitudinal terms into -2/S J~zz(0,q))
  (S3)  acoustic sum rule  J~^{ab,mu}(p, q -> 0) -> 0  (translation invariance)

with J~(p, q) = sum_{jk} J_{0jk} exp(i p.r_ij + i q.r_ik) as in conv/kernels (python calc_fourier_transform_vec).  Prints relative deviations
  dev = <|A - B|> / <(|A| + |B|)/2>   over random (p, q) in the BZ, per displacement axis mu.
    python theory/checks/magph/tensor_symmetry.py
"""
import sys
import numpy as np
sys.path.insert(0, "python"); sys.path.insert(0, "theory/checks/magph")
import ref_bare_rates as R

ref = R.Ref("Inputs/bccFe/combined_band_20x20x20.h5", 300.0, 300.0)
rng = np.random.default_rng(0)
B = 400
p = ref.qc[rng.integers(0, ref.N, B)]
q = ref.qc[rng.integers(0, ref.N, B)]


def dev(a, b):
    return np.mean(np.abs(a - b)) / np.mean(0.5 * (np.abs(a) + np.abs(b)))


print("rows per displacement axis:", [len(s[2]) for s in ref.slc])
for mu in range(3):
    A = ref.Jt(p, q, mu); Bm = ref.Jt(-p - q, q, mu)
    s1 = {nm: dev(A[:, a, b], Bm[:, b, a]) for nm, (a, b) in (("xx", (0, 0)), ("yy", (1, 1)), ("zz", (2, 2)), ("xy", (0, 1)), ("yx", (1, 0)))}
    z1 = ref.Jt(-q, q, mu)[:, 2, 2]; z0 = ref.Jt(np.zeros_like(q), q, mu)[:, 2, 2]
    print(f"mu={mu}  (S1) deviations " + "  ".join(f"{k}: {v:.3f}" for k, v in s1.items()) + f"   (S2) zz(-q,q) vs zz(0,q): {dev(z1, z0):.3f}")
# the combination that enters W+-: dynamic term at p = K-Q vs the static one
print("\\n(S3) acoustic sum rule: |J~(p, q)| for small q vs large q (xx+yy+zz)/3, random p")
for lo, hi in ((0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 3.0)):
    qq = ref.qc[(np.linalg.norm(ref.qc, axis=1) > max(lo, 1e-9)) & (np.linalg.norm(ref.qc, axis=1) <= hi)]
    if len(qq) == 0: continue
    qq = qq[rng.integers(0, len(qq), 200)]
    pp = ref.qc[rng.integers(0, ref.N, 200)]
    vals = []
    for mu in range(3):
        J = ref.Jt(pp, qq, mu)
        vals.append(np.mean(np.abs(J[:, 0, 0] + J[:, 1, 1] + J[:, 2, 2]) / 3))
    print(f"  |q| in ({lo:.2f},{hi:.2f}]:  <|J~| (p,q)> = {np.mean(vals):9.3f}  meV/A")
