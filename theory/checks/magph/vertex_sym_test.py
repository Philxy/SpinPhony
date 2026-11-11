"""
Number-conserving vertex: tex-symmetrised W^{+-} (what the kernels use) versus the vertex of the real-space Hamiltonian WITHOUT assuming the exchange symmetry of the stored tensor.

Real-space terms (theory/mag_ph.txt, 4th/3rd/5th/6th lines of H^{(2m,1p)}), single FM sublattice:
   b^+_K b_{K-Q}:  1/(2S) [Jxx+Jyy -iJxy +iJyx](K-Q, Q)  +  1/(2S) [Jxx+Jyy +iJxy -iJyx](-K, Q)   - 1/S [Jzz(0,Q) + Jzz(-Q,Q)]
   (second terms from  b_k b^+_{k+q} after normal ordering and k -> k-q)
tex / kernel (uses S1: A = B, S2: Jzz(-Q,Q) = Jzz(0,Q)):
   W_tex = 1/S [Jxx+Jyy -iJxy +iJyx](K-Q, Q) - 2/S Jzz(0,Q)
Compares the vertices, hermiticity |V_{K,Q}| = |V_{K-Q,-Q}|, and the rates of the highest-energy magnons.

    python theory/checks/magph/vertex_sym_test.py [--mesh ...] [--smearing 0.4] [--nmodes 6]
"""
import argparse, sys
import numpy as np
sys.path.insert(0, "python"); sys.path.insert(0, "theory/checks/magph")
import ref_bare_rates as R

ap = argparse.ArgumentParser()
ap.add_argument("--mesh", default="Inputs/bccFe/combined_band_20x20x20.h5")
ap.add_argument("--smearing", type=float, default=0.4)
ap.add_argument("--nmodes", type=int, default=6)
ap.add_argument("--nsample", type=int, default=150)
a = ap.parse_args()
ref = R.Ref(a.mesh, 300.0, 300.0)
N, S, HB = ref.N, ref.S, R.HBAR


def W_parts(K, Q, mu):
    A = ref.Jt(K - Q, Q, mu); Bt = ref.Jt(-K, Q, mu)
    Z0 = ref.Jt(np.zeros_like(K), Q, mu)[:, 2, 2]; Zm = ref.Jt(-Q, Q, mu)[:, 2, 2]
    dA = (A[:, 0, 0] + A[:, 1, 1] - 1j * A[:, 0, 1] + 1j * A[:, 1, 0])
    dB = (Bt[:, 0, 0] + Bt[:, 1, 1] + 1j * Bt[:, 0, 1] - 1j * Bt[:, 1, 0])
    return dA, dB, Z0, Zm


def V2(K, Q, iph, lam, mode):
    om = ref.w_ph[iph, lam]
    amp = np.sqrt(HB ** 2 / (2.0 * ref.mass * np.maximum(om, 1e-9)))
    V = 0.0
    for mu in range(3):
        dA, dB, Z0, Zm = W_parts(K, Q, mu)
        if mode == "tex":
            W = dA / S - 2.0 / S * Z0
        else:                                           # real-space Hamiltonian, no symmetry assumed
            W = 0.5 * (dA + dB) / S - (Z0 + Zm) / S
        V = V + amp * ref.e_ph[iph, lam, mu] * W
    return np.where(om < 0.1, 0.0, np.abs(V) ** 2)


rng = np.random.default_rng(2)
# 1) ratio of vertices and hermiticity
sel = rng.integers(0, N, 600); Qs = rng.integers(0, N, 600)
ok = (Qs != ref.gamma_idx) & (sel != ref.gamma_idx)
K, Q = ref.qc[sel[ok]], ref.qc[Qs[ok]]
iq = Qs[ok]
iqm = ref.idx(-ref.q_int[iq])                                  # index of -Q
Kmq = K - Q
res = {}
for mode in ("tex", "true"):
    herm, tot = [], []
    for lam in range(3):
        v = V2(K, Q, iq, lam, mode)
        # hermitian partner: V_{K-Q,-Q}; phonon -Q has branch lam (same energy), eigenvector e(-Q) = e(Q)^*
        vh = V2(Kmq, -Q, iqm, lam, mode)
        herm.append(np.mean(np.abs(v - vh)) / np.mean(0.5 * (v + vh)))
        tot.append(v)
    res[mode] = (np.mean(herm), np.concatenate(tot))
print(f"hermiticity |V_(K,Q)|^2 vs |V_(K-Q,-Q)|^2: relative deviation  tex-symmetrised {res['tex'][0]:.3f}   real-space (no symmetry) {res['true'][0]:.3f}")
r = res["true"][1] / np.maximum(res["tex"][1], 1e-30)
print(f"|V|^2 ratio true/tex over random (K,Q,branch): median {np.median(r):.3f}, mean {np.mean(res['true'][1]) / np.mean(res['tex'][1]):.3f}, 10-90% {np.percentile(r, 10):.3f} .. {np.percentile(r, 90):.3f}")

# 2) rates of the highest-energy magnons with both vertices (emission + absorption, tex 2.1, V_{q,q-k})
def rate(iqm_, mode):
    k = np.arange(N)
    ok0 = (k != ref.gamma_idx) & (ref.w_mg[k] >= R.ECUT) & (ref.w_mg[iqm_] >= R.ECUT)
    kq = ref.idx(ref.q_int[iqm_][None] - ref.q_int); kmq = ref.idx(ref.q_int - ref.q_int[iqm_][None])
    pref = 2 * np.pi / (HB * N)
    tot = 0.0
    for lam in range(3):
        qk = ref.qc[iqm_][None] - ref.qc
        Kq = np.broadcast_to(ref.qc[iqm_], (N, 3))
        Vv = V2(Kq, qk, kq, lam, mode)
        for w, Bf, dE, idxph in ((ref.w_ph[kq, lam], 1.0 + ref.np_[kq, lam] + ref.nm, ref.w_mg[iqm_] - ref.w_mg - ref.w_ph[kq, lam], kq),
                                 (ref.w_ph[kmq, lam], ref.np_[kmq, lam] - ref.nm, ref.w_mg[iqm_] - ref.w_mg + ref.w_ph[kmq, lam], kmq)):
            okE = ok0 & (w >= R.ECUT)
            tot += (pref * Vv * Bf * R._delta(ref, dE, "mag", k, idxph, a.smearing, None, lam) * okE).sum()
    return tot


order = np.argsort(ref.w_mg)
nonG = [i for i in order if i != ref.gamma_idx]
picks = [nonG[int(f * (len(nonG) - 1))] for f in np.linspace(1.0, 0.10, a.nmodes)]
print("\nrate (1/ps) of magnons of decreasing energy:   E_mag/meV   tex-symmetrised   real-space   ratio")
for i in picks:
    rt, rr = rate(i, "tex"), rate(i, "true")
    print(f"                                              {ref.w_mg[i]:8.1f}   {rt:14.4g}   {rr:12.4g}   {rr / rt:6.3f}")


# 3) phonon rates (absorption by a magnon k-q -> k, vertex V_{K=k,Q=+q}, as in the kernel) with both vertices
def prate(iq, lam, mode):
    k = np.arange(N)
    kmq = ref.idx(ref.q_int - ref.q_int[iq][None])
    Eq = ref.w_ph[iq, lam]
    dE = Eq + ref.w_mg[kmq] - ref.w_mg
    ok = (k != ref.gamma_idx) & (ref.w_mg >= R.ECUT) & (ref.w_mg[kmq] >= R.ECUT) & (Eq >= R.ECUT)
    Vv = V2(ref.qc, np.broadcast_to(ref.qc[iq], (N, 3)), np.full(N, iq), lam, mode)
    return (2 * np.pi / (HB * N) * Vv * (ref.nm[kmq] - ref.nm) * R._delta(ref, dE, "phon", k, kmq, a.smearing, None) * ok).sum()


print("\nphonon rates (1/ps), branch-sorted modes of increasing energy:   E_ph/meV   tex-symmetrised   real-space   ratio")
ph_order = np.argsort(ref.w_ph.ravel())
cand = [i for i in ph_order if ref.w_ph.ravel()[i] > 1.0]
for f in np.linspace(0.02, 0.99, 8):
    flat = cand[int(f * (len(cand) - 1))]
    iq, lam = divmod(flat, 3)
    rt, rr = prate(iq, lam, "tex"), prate(iq, lam, "true")
    print(f"                                                                {ref.w_ph[iq, lam]:8.2f}   {rt:14.4g}   {rr:12.4g}   {rr / rt if rt else float('nan'):6.3f}")


# 4) effect on G_mp = (1/N) sum_modes E gamma dn/dT : random sample of phonon modes (E > 1 meV), ratio of the two vertices
import time
KB = R.KB
rs = np.random.default_rng(5)
flat_ok = np.array([i for i in range(N * 3) if ref.w_ph.ravel()[i] > 1.0])
samp = rs.choice(flat_ok, size=min(a.nsample, len(flat_ok)), replace=False)
t0 = time.time()
sa = sb = 0.0
rows = []
for flat in samp:
    iq, lam = divmod(int(flat), 3)
    E = ref.w_ph[iq, lam]
    x = E / (KB * 300.0)
    dn = (x / 300.0) / (4.0 * np.sinh(0.5 * x) ** 2)
    rt, rr = prate(iq, lam, "tex"), prate(iq, lam, "true")
    sa += E * rt * dn; sb += E * rr * dn
    rows.append((E, rt, rr))
print(f"\nG_mp estimate from {len(samp)} random phonon modes ({time.time() - t0:.0f} s): sum E gamma dn/dT   tex {sa:.4g}   real-space {sb:.4g}   ratio real/tex = {sb / sa:.3f}")
rows = np.array(rows)
ratio = rows[:, 2] / np.maximum(rows[:, 1], 1e-30)
print(f"per-mode ratio real/tex: median {np.median(ratio):.2f}, 10-90% {np.percentile(ratio, 10):.2f} .. {np.percentile(ratio, 90):.2f}")
# bootstrap error of the ratio
bs = []
for _ in range(500):
    ii = rs.integers(0, len(rows), len(rows))
    E_, a_, b_ = rows[ii].T
    x_ = E_ / (KB * 300.0); dn_ = (x_ / 300.0) / (4.0 * np.sinh(0.5 * x_) ** 2)
    bs.append((E_ * b_ * dn_).sum() / (E_ * a_ * dn_).sum())
print(f"bootstrap 68% interval of the G_mp ratio: {np.percentile(bs, 16):.3f} .. {np.percentile(bs, 84):.3f}")
