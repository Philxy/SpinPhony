"""
Add the SYMMETRIC off-diagonal part of the nearest-neighbour SLC tensor of Inputs/fccNi/fcc_Ni_SLC_JXC/fccNi_slc_offdiag_old.dat
(copy of EuOLifetimes/Inputs/fccNi_slc_ux.dat; the same numbers as the off-diagonals of the old inputs Nix.dat / SLCTensor/Ni_x_old.dat,
units meV/bohr like their isotropic part) to the converted SPR-KKR files Inputs/fccNi/Ni_JXC_SLC_{x,y,z}.csv
-> Inputs/fccNi/Ni_JXC_SLC_sym_{x,y,z}.csv.
  * the source rows are J_ij,k=j^{ab, mu} (blocks 'uj_mu', columns Jxy Jyx Jxz Jzx Jyz Jzy) for the 12 NN bonds;
    they are NOT symmetric: J^ab = S^ab + A^ab with |S| <= 0.0073 and |A| <= 0.034. Only S^ab = (J^ab + J^ba)/2 is added
    (the antisymmetric/DMI part is already in the SPR-KKR files, from the new calculation).
  * k = j rows get +S, k = i rows get -S (acoustic sum rule sum_k J_ij,k = 0, as the isotropic part of the new data).
  * S_code = S (convention A, python/convert_Ni_JXC.py): SLC values are passed unchanged.
    python3 python/add_Ni_sym_offdiag.py
"""
import numpy as np

SRC = "Inputs/fccNi/fcc_Ni_SLC_JXC/fccNi_slc_offdiag_old.dat"
IDX = {"xy": (0, 1), "yx": (1, 0), "xz": (0, 2), "zx": (2, 0), "yz": (1, 2), "zy": (2, 1)}
COLS = ["xy", "yx", "xz", "zx", "yz", "zy"]

blocks, cur = {}, None
for l in open(SRC):
    for ax in "xyz":
        if l.strip().startswith("#") and f"uj_{ax}" in l:
            cur = ax; blocks[ax] = []
    p = l.split()
    if cur and len(p) == 9 and not l.strip().startswith("#"):
        blocks[cur].append([float(v) for v in p])

for ax in "xyz":
    b = np.array(blocks[ax]); assert b.shape == (12, 9), b.shape
    S = {}
    for row in b:
        T = np.zeros((3, 3))
        for c, v in zip(COLS, row[3:]):
            T[IDX[c]] = v
        S[tuple(np.round(row[:3], 3) + 0.0)] = 0.5 * (T + T.T)            # symmetric part, diagonal stays 0
    head = open(f"Inputs/fccNi/Ni_JXC_SLC_{ax}.csv").readline()
    d = np.loadtxt(f"Inputs/fccNi/Ni_JXC_SLC_{ax}.csv", delimiter=",", skiprows=1)
    nj = ni = 0
    for r in d:
        key = tuple(np.round(r[:3], 3) + 0.0)
        if key not in S:
            continue
        rik = r[3:6]
        if np.allclose(rik, r[:3]):
            r[6:15] += S[key].ravel(); nj += 1
        elif np.allclose(rik, 0):
            r[6:15] -= S[key].ravel(); ni += 1
    assert nj == 12 and ni == 12, (nj, ni)
    out = f"Inputs/fccNi/Ni_JXC_SLC_sym_{ax}.csv"
    with open(out, "w") as f:
        f.write(head)
        for r in d:
            f.write(",".join(f"{v + 0.0:.3f}" for v in r[:6]) + "," + ",".join(f"{v + 0.0:.8g}" for v in r[6:15]) + ",1,1,1\n")
    print(f"{out}: {len(d)} rows, symmetric part added to {nj} k=j and {ni} k=i rows, max |S| = {max(np.abs(s).max() for s in S.values()):.5f}")
