"""
Make a denser (or coarser) phonon mesh file from an existing full-BZ mesh h5 by exact Fourier interpolation of the dynamical matrix
(one-atom cells). The input mesh N^3 gives the aliased real-space force constants Phi_N(R) = (1/N^3) sum_n D(n) exp(-2 pi i n.R/N),
R in the minimal-image range of the N^3 supercell; for force constants shorter than N/2 cells (bcc Fe: the phonopy supercell, ~4 cells)
Phi_N = Phi exactly, so D(q) = sum_R Phi_N(R) exp(2 pi i q.R) reproduces the phonopy dynamical matrix at ANY q (same force constants,
no new phonon calculation). Everything else (reciprocal lattice, masses, magnetic moments) is copied.

    python3 python/interp_mesh_h5.py IN.h5 M OUT.h5           (writes an M x M x M gamma-centred full mesh, x index fastest)
    python3 python/interp_mesh_h5.py IN.h5 --check REF.h5      (interpolate onto the mesh of REF.h5 and report the max deviation)
"""
import sys, numpy as np, h5py


def load(path):
    f = h5py.File(path, "r")
    return {k: f[k][()] for k in f}


def real_space(d):
    """Phi_N(R) on the minimal-image set of lattice vectors (fractional integer coordinates), weights for boundary images."""
    N = int(d["mesh"][0]); assert np.all(d["mesh"] == N) and d["natom"] == 1
    qi = np.round(d["q_positions"] * N).astype(int) % N
    D = np.zeros((N, N, N, 3, 3), complex); D[qi[:, 0], qi[:, 1], qi[:, 2]] = d["dynamical_matrices"]
    # D(n) = sum_R Phi(R) exp(+2 pi i n.R / N)  ->  Phi(R) = (1/N^3) sum_n D(n) exp(-2 pi i n.R / N) = fftn over n
    Phi = np.fft.fftn(D, axes=(0, 1, 2)) / N ** 3
    # cartesian lattice vectors of the cell: rows of inv(reciprocal_lattice)^T (reciprocal_lattice without 2 pi, rows = b_i)
    A = np.linalg.inv(d["reciprocal_lattice"]).T
    R0 = np.array(np.meshgrid(*[np.arange(N)] * 3, indexing="ij")).reshape(3, -1).T
    Rs, Ps, Ws = [], [], []
    shifts = np.array(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij")).reshape(3, -1).T * N
    for r in R0:
        cand = r + shifts; dist = np.linalg.norm(cand @ A, axis=1); m = dist < dist.min() + 1e-6
        for c in cand[m]:
            Rs.append(c); Ps.append(Phi[r[0], r[1], r[2]]); Ws.append(1.0 / m.sum())
    Rs, Ps, Ws = np.array(Rs), np.array(Ps), np.array(Ws)
    keep = np.abs(Ps).max(axis=(1, 2)) > 1e-9 * np.abs(Ps).max()        # drop the numerical-noise tail (beyond 3 cells |Phi| < 3e-12 max|Phi|)
    return Rs[keep], Ps[keep], Ws[keep]


def dyn(R, P, W, qf):
    ph = np.exp(2j * np.pi * qf @ R.T) * W
    D = np.einsum("qr,rab->qab", ph, P)
    return 0.5 * (D + D.conj().transpose(0, 2, 1))


def main():
    d = load(sys.argv[1]); R, P, W = real_space(d)
    print(f"{sys.argv[1]}: {len(R)} lattice vectors with |Phi| > 1e-9 max|Phi| (largest |R| {np.abs(R).max()} cells); "
          f"imaginary part max {np.abs(P.imag).max():.1e}")
    if sys.argv[2] == "--check":
        ref = load(sys.argv[3]); Di = dyn(R, P, W, ref["q_positions"])
        err = np.abs(Di - ref["dynamical_matrices"]).max(); scale = np.abs(ref["dynamical_matrices"]).max()
        f = lambda D: np.sort(np.sqrt(np.abs(np.linalg.eigvalsh(D))), axis=1) * 4.135667696 * 15.633302
        print(f"check vs {sys.argv[3]} (mesh {ref['mesh']}): max |D_interp - D_ref| = {err:.2e} (max |D| {scale:.2e}); "
              f"max |omega diff| = {np.abs(f(Di) - f(ref['dynamical_matrices'])).max():.2e} meV")
        return
    M, out = int(sys.argv[2]), sys.argv[3]
    g = np.array(np.meshgrid(*[np.arange(M)] * 3, indexing="ij")).reshape(3, -1).T[:, ::-1]      # x index fastest
    qf = g / M; qf = np.where(qf > 0.5 + 1e-12, qf - 1.0, qf)
    Dm = np.concatenate([dyn(R, P, W, qf[s:s + 20000]) for s in range(0, len(qf), 20000)])
    with h5py.File(out, "w") as f:
        f["mesh"] = np.array([M, M, M], dtype=np.int32); f["nqpoint"] = np.int64(M ** 3); f["natom"] = np.int64(1)
        for k in ("reciprocal_lattice", "atom_masses", "mag_moments"):
            f[k] = d[k]
        f["q_positions"] = qf; f.create_dataset("dynamical_matrices", data=Dm, compression="gzip")
    print(f"-> {out}: {M}^3 = {M ** 3} q-points")


if __name__ == "__main__":
    main()
