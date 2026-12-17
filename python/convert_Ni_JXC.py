"""
Convert the SPR-KKR fcc Ni exchange (XCPLTEN) and spin-lattice coupling (isotropic + DMI) output in Inputs/fccNi/fcc_Ni_SLC_JXC/
into SpinPhony input files.

    python3 python/convert_Ni_JXC.py [--M 0.6] [--S_code 0.3] [--out_dir Inputs/fccNi]

Source conventions (SPR-KKR, unit spin vectors e_i, sums over all ordered pairs i != j):
    H_ex  = - sum_{i!=j} J_ij e_i . e_j                                         Ni_JXC_XCPLTEN_Jij.dat: J_xx, J_yy, J_xy, J_yx in meV, R_ij in units of a
    H_slc = - sum [ J_ij,k^mu (e_i . e_j) + D_ij,k^mu . (e_i x e_j) ] u_k^mu        SLC-J_DMI-uk{x,y,z}.dat: meV per bohr (SPR-KKR atomic units), R in units of a
Paper Hamiltonian: H = -(1/S^2) sum J S_i.S_j - (1/S^2) sum J^{ab,mu}_{ij,k} S_i^a S_j^b u_k^mu with S_i = S e_i, i.e. the SAME J and J^{ab,mu};
    magnon energy eps(k) = (2/S) sum_j J_0j [1 - cos(k.R_0j)],   vertices ~ J~^{ab,mu} / S.
SpinPhony conventions (spin S_code = |mag_moment|/2 of the mesh file; the cluster Ni meshes carry 0.6 mu_B -> S_code = 0.3):
    eps(k) = S_code sum_j J_code [1 - cos]        ->  J_code   = 2 J / (S S_code)
    vertex ~ J~_code / S_code                     ->  SLC_code = J^{ab,mu} S_code / S      (the code divides the file values by 0.529177 -> meV/A)
with the physical spin S = M/2 (M = spin moment in mu_B, default 0.6). With S_code = S the SLC values are passed through unchanged
and J_code = 2 J / S^2. Both maps are linear, so dispersion and all vertices
(conserving, static J^zz term, relativistic) equal those of the paper Hamiltonian with spin S.
Tensor of the SLC term: J^{ab} = J delta_ab + eps_{gab} D_g, i.e. J^xy = D_z, J^yx = -D_z, J^yz = D_x, J^zy = -D_x, J^zx = D_y, J^xz = -D_y.
Jij: SpinPhony uses the isotropic part only, J = (J_xx + J_yy)/2 (|J_xx - J_yy| <= 0.021 meV, J_xy = J_yx in the source).
"""
import argparse, os
import numpy as np

SRC = "Inputs/fccNi/fcc_Ni_SLC_JXC"


def numeric_rows(path):
    rows = []
    for line in open(path):
        p = line.split()
        if not p or line.lstrip().startswith("#"):
            continue
        try:
            rows.append([float(x) for x in p])
        except ValueError:
            continue                                # header lines
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=float, default=0.6, help="Ni spin moment in mu_B (physical S = M/2)")
    ap.add_argument("--S_code", type=float, default=0.3, help="|mag_moment|/2 of the mesh file used with these inputs")
    ap.add_argument("--out_dir", default="Inputs/fccNi")
    a = ap.parse_args()
    S = a.M / 2.0
    fJ, fS = 2.0 / (S * a.S_code), a.S_code / S

    d = numeric_rows(os.path.join(SRC, "Ni_JXC_XCPLTEN_Jij.dat"))
    assert d.shape[1] == 10 and np.all(d[:, :2] == 1), d.shape
    J = 0.5 * (d[:, 6] + d[:, 7])
    out_j = os.path.join(a.out_dir, "Ni_JXC_Jij.csv")
    with open(out_j, "w") as f:
        f.write("x,y,z,J,IT,JT\n")
        for r, j in zip(d[:, 2:5], J):
            f.write(f"{r[0]:.3f},{r[1]:.3f},{r[2]:.3f},{j * fJ:.10g},1,1\n")
    print(f"{out_j}: {len(d)} bonds, NN J = {J[0]:.4f} meV (source) -> {J[0] * fJ:.4f} (code), sum_j J_0j = {J.sum():.3f} meV")

    for ax in "xyz":
        s = numeric_rows(os.path.join(SRC, f"SLC-J_DMI-uk{ax}.dat"))
        assert s.shape[1] == 15 and np.all(s[:, :3] == 1), s.shape
        out = os.path.join(a.out_dir, f"Ni_JXC_SLC_{ax}.csv")
        with open(out, "w") as f:
            f.write("x_ij,y_ij,z_ij,x_ik,y_ik,z_ik,J_xx,J_xy,J_xz,J_yx,J_yy,J_yz,J_zx,J_zy,J_zz,type_i,type_j,type_k\n")
            for r in s:
                Ji, Dx, Dy, Dz = r[11] * fS, r[12] * fS, r[13] * fS, r[14] * fS
                T = [Ji, Dz, -Dy, -Dz, Ji, Dx, Dy, -Dx, Ji]
                f.write(",".join(f"{v + 0.0:.3f}" for v in r[3:6]) + "," + ",".join(f"{v + 0.0:.3f}" for v in r[7:10]) + ","
                        + ",".join(f"{v + 0.0:.8g}" for v in T) + ",1,1,1\n")
        print(f"{out}: {len(s)} rows, max |J| {np.abs(s[:, 11]).max():.4f}, max |D| {np.abs(s[:, 12:15]).max():.4f} meV/bohr (source), scale {fS:.4f}")
    print(f"M = {a.M} mu_B (S = {S}), S_code = {a.S_code}: J_code = {fJ:.4f} J,  SLC_code = {fS:.4f} SLC")


if __name__ == "__main__":
    main()
