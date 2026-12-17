"""
Independent verification of the four-magnon RTA rates (python/magmag_gpu.py, theory/magmag.txt).

  python python/verify_magmag.py conv   [--mesh 8]                       # (3) J/S convention + prefactor: from-scratch reference
  python python/verify_magmag.py fd     [--mesh Inputs/bccFe/combined_band_12x12x12.h5]   # (4) linearised full collision integral
  python python/verify_magmag.py harris [--grids 48 64 96] [--kTJS 0.1 0.15 0.2 0.3]     # (1) simple-cubic NN vs Harris et al.
  python python/verify_magmag.py tscan  [--mesh Inputs/bccFe/grid_40x40x40.h5] [--T 100 300 600 1000]   # (2) gamma_mm(T), bcc Fe

(3) conv   bcc Fe on a small grid. The reference is written from theory/magmag.txt alone, in ITS convention:
           H = -sum_{i != j} (J^p_ij / S^2) S_i.S_j, eps_k = (2/S) sum_j J^p_0j (1 - cos k.R_j),
           V_12;34 = [J~1 + J~2 + J~3 + J~4 - 2 J~(k1-k3) - 2 J~(k1-k4)] / (N S^2)   (J~ = J~^p, Eq. Vmm_single),
           gamma_1 = (pi/hbar) sum_{2,3} |V|^2 [n2 (n3 + n4 + 1) - n3 n4] delta(e1 + e2 - e3 - e4).
           The code's J (Jij file, H = -1/2 sum_{i != j} J_ij S_i.S_j) maps to J^p = S^2 J / 2. J~^p is built here directly from the
           bond list (not from the code's tables). Fixed Gaussian width (base smearing 0, min_sigma = sigma) and the bare vertex, so the
           comparison is exact (same delta function, same exclusions: all four modes distinct, no Gamma, eps >= e_cut).
(4) fd     the event list of the dynamics (full collision integral, python/magmag_gpu.py mm_time_step_shared): all modes at n_BE(T),
           one mode k0 shifted by dn; -[ndot_k0(n + dn e_k0) - ndot_k0(n)] / dn must equal gamma_k0 of the RTA target kernel
           (the collision integral is linear in each single occupation, so the finite difference is exact up to rounding).
(1) harris simple-cubic nearest-neighbour ferromagnet, H = -J sum_<ij> S_i.S_j (each bond once; code J), eps_k = 2JS(3 - sum cos k_a a)
           ~ JS (ka)^2. Low-T, small-k asymptote (formula as given in the verification notes, after Harris et al., PRB 3, 961 (1971)):
               gamma_H = 1/(24 pi^3 S^2) (eps_k / hbar) (ka)^2 (k_B T / JS)^2 ln^2(k_B T / eps_k)
           Reported: gamma/gamma_H along [100] for every grid and T, the local exponents d ln gamma / d ln T (prediction at small k:
           2 + 2/ln(k_B T/eps_k); at eps_k >> k_B T: 5/2) and d ln gamma / d ln k, and the 1/S^2 scaling at fixed JS (exactly 4 for S 1 -> 2).
(2) tscan  bcc Fe RTA rates at several T (irreducible wedge), csv per T for python/plot_magmag_verify.py.
"""
import argparse
import itertools
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import magmag_gpu as mmg                                     # noqa: E402
from test_magmag import make_stub, load_full                 # noqa: E402

HBAR, KB = mmg.HBAR, mmg.KB


# ================================================================================================== (3) convention
def paper_reference(cd, S, lattice_constant, n_occ, targets, sigma, e_cut, gamma_idx):
    """gamma_1 from theory/magmag.txt (single sublattice) with J~^p built from the bond list; fixed Gaussian sigma"""
    N = cd.N
    g = cd.q_grid
    mesh = cd.mesh
    B = cd.reciprocal_lattice * 2 * np.pi
    kc = (g / mesh) @ B                                                       # any image: J~ is periodic for snapped bonds
    bonds = cd.jij_interactions[:, 0:3] * lattice_constant
    Jp = S ** 2 * cd.jij_interactions[:, 3] / 2.0                              # J^p = S^2 J_code / 2
    Jt = (np.cos(kc @ bonds.T) * Jp).sum(axis=1)                              # J~^p(k) (real: centrosymmetric)
    eps = (2.0 / S) * (Jp.sum() - Jt)                                          # eps_k = (2/S) sum J^p (1 - cos)
    kid = lambda v: cd.grid_map[tuple((v % mesh).T)]
    act = (eps >= e_cut) & (np.arange(N) != gamma_idx)
    norm = mmg.GAUSS_NORM / sigma
    out = np.zeros(len(targets))
    i2 = np.arange(N)
    for t, i1 in enumerate(targets):
        acc = 0.0
        for i3 in range(N):
            i4 = kid(g[i1] + g[i2] - g[i3])
            d13 = kid(g[i1] - g[i3])
            d14 = kid(g[i1] - g[i4])
            V = (Jt[i1] + Jt[i2] + Jt[i3] + Jt[i4] - 2 * Jt[d13] - 2 * Jt[d14]) / (N * S ** 2)
            dE = eps[i1] + eps[i2] - eps[i3] - eps[i4]
            ok = act[i1] & act[i2] & act[i3] & act[i4] & (i2 != i1) & (i3 != i1) & (i3 != i2) & (i4 != i1) & (i4 != i2) & (i4 != i3)
            ok &= np.abs(dE) < 2 * sigma
            n2, n3, n4 = n_occ[i2], n_occ[i3], n_occ[i4]
            w = norm * np.exp(-0.5 * dE ** 2 / sigma ** 2)
            acc += np.sum((V ** 2 * w * (n2 * (n3 + n4 + 1) - n3 * n4))[ok])
        out[t] = (math.pi / HBAR) * acc
    return out, eps


def run_conv(a):
    cd = make_stub(a.mesh_n, "Inputs/bccFe/Fe_Jij_scaled.csv", "Inputs/bccFe/combined_band_12x12x12.h5", 2.8665, 0.0)
    gi = int(cd.grid_map[0, 0, 0])
    S = float(np.abs(cd.mag_moments[cd.mag_indices[0]]) / 2)
    for sigma in a.sigmas:
        mm = mmg.MagMag(cd, 2.8665, basis="bare", base_smearing=0.0, min_sigma=sigma, e_cut=0.2, gamma_idx=gi, vertex="bare", verbose=False)
        n = mmg.bose(mm.eps, a.T)
        n[mm.act == 0] = 0.0
        rng = np.random.default_rng(3)
        tg = rng.choice(np.nonzero(mm.act[:, 0])[0], a.ntargets, replace=False)
        g_code, _ = mm.rates(n, targets=tg, verbose=False)
        g_ref, eps_ref = paper_reference(cd, S, 2.8665, n[:, 0], tg, sigma, 0.2, gi)
        de = np.max(np.abs(eps_ref - mm.eps[:, 0]))
        rel = np.abs(g_code[:, 0] / g_ref - 1)
        print(f" (3) {a.mesh_n}^3 bcc Fe, S = {S}, T = {a.T} K, fixed sigma {sigma} meV, bare vertex: eps(paper convention) vs code: "
              f"max |d eps| = {de:.2e} meV;  gamma_code / gamma_paper - 1: max {rel.max():.2e} over {len(tg)} modes "
              f"(gamma = {np.array2string(g_ref[:4], precision=4)} ... ps^-1)")
        mm2 = mmg.MagMag(cd, 2.8665, basis="bare", base_smearing=0.0, min_sigma=sigma, e_cut=0.2, gamma_idx=gi, vertex="onshell", verbose=False)
        g_on, _ = mm2.rates(n, targets=tg, verbose=False)
        print(f"     on-shell vertex (default) / bare vertex: median {np.median(g_on[:, 0] / g_code[:, 0]):.4f}, "
              f"range {np.min(g_on[:, 0] / g_code[:, 0]):.4f} - {np.max(g_on[:, 0] / g_code[:, 0]):.4f} (equal on the shell; differ by O(sigma))")


# ================================================================================================== (4) finite difference
def run_fd(a):
    cd, m, sim = load_full(a.config, "bccFe", a.mesh)
    gi = int(cd.grid_map[0, 0, 0])
    mm = mmg.MagMag(cd, m["lattice_constant"], basis="bare", base_smearing=sim["smearing"], min_sigma=sim.get("min_sigma", 0.001),
                    e_cut=0.2, gamma_idx=gi, vertex="onshell", exact_excl=a.exact_excl)
    from numba import cuda
    n = mmg.bose(mm.eps, a.T)
    n[mm.act == 0] = 0.0
    mm.scan_events(buffer_gb=60.0)
    rng = np.random.default_rng(5)
    act = np.nonzero(mm.act[:, 0])[0]
    order = act[np.argsort(mm.eps[act, 0])]
    tg = np.unique(np.concatenate([order[:3], order[len(order) // 2: len(order) // 2 + 2], order[-3:], rng.choice(act, a.ntargets, replace=False)]))
    g_rta, _ = mm.rates(n, targets=tg, verbose=False)

    def ndot(nn):
        d_n = cuda.to_device(np.ascontiguousarray(nn))
        d_dn = cuda.to_device(np.zeros(mm.N * mm.B))
        mm.time_step(d_n, d_dn)
        cuda.synchronize()
        return d_dn.copy_to_host()

    base = ndot(n)
    print(f" (4) {tuple(cd.mesh)} bcc Fe, T = {a.T} K, {mm.events[3]:,} events; -d(ndot_k0)/d(n_k0) from the full collision integral vs "
          f"gamma_RTA (target kernel)")
    print(f"      {'k0':>6s} {'eps (meV)':>10s} {'gamma_RTA':>12s} " + " ".join(f"{'dn=' + format(d, '.0e'):>22s}" for d in a.dn))
    worst = 0.0
    for j, k0 in enumerate(tg):
        row = []
        for d in a.dn:
            nn = n.copy()
            nn[k0, 0] += d
            fd = -(ndot(nn)[k0] - base[k0]) / d
            r = fd / g_rta[j, 0] - 1
            worst = max(worst, abs(r)) if d == a.dn[-1] else worst
            row.append(f"{fd:.10e} ({r:+.1e})")
        print(f"      {k0:6d} {mm.eps[k0, 0]:10.3f} {g_rta[j, 0]:12.6e} " + " ".join(f"{x:>22s}" for x in row))
    print(f"      max |FD / gamma_RTA - 1| at dn = {a.dn[-1]:g}: {worst:.2e}")


# ================================================================================================== (1) Harris
def sc_stub(n, J, S, outdir, J2=0.0):
    import h5py
    os.makedirs(outdir, exist_ok=True)
    h5 = os.path.join(outdir, "sc_template.h5")
    with h5py.File(h5, "w") as f:
        f["reciprocal_lattice"] = np.eye(3)                                    # a = 1 (length unit), rows b_i / 2 pi
        f["mag_moments"] = np.array([2.0 * S])
        f["natom"] = 1
    jf = os.path.join(outdir, f"sc_J{J:g}.csv")
    with open(jf, "w") as fh:
        fh.write("x,y,z,J,IT,JT\n")
        for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            fh.write(f"{v[0]},{v[1]},{v[2]},{J},1,1\n")
        if J2:                                                                 # 12 next-nearest neighbours (1,1,0): breaks separability
            for v in itertools.product((-1, 0, 1), repeat=3):
                if sum(abs(c) for c in v) == 2:
                    fh.write(f"{v[0]},{v[1]},{v[2]},{J2},1,1\n")
    return make_stub(n, jf, h5, 1.0, 0.0)


def harris(eps, ka, kT, JS, S):
    return 1.0 / (24 * math.pi ** 3 * S ** 2) * (eps / HBAR) * ka ** 2 * (kT / JS) ** 2 * np.log(kT / eps) ** 2


def run_harris(a):
    J, S = a.J, 1.0
    JS = (J + 4.0 * a.J2) * S          # spin-wave stiffness D/a^2 (eps -> D k^2): Harris formula with JS -> D/a^2
    print(f" (1) sc lattice J = {J} meV, J2 = {a.J2} meV, S = {S}: D/a^2 = {JS} meV; exact_excl = {a.exact_excl} meV", flush=True)
    rows = []
    res = {}
    for n in a.grids:
        cd = sc_stub(n, J, S, a.out, a.J2)
        gi = int(cd.grid_map[0, 0, 0])
        jmax = n // 2 if n <= 64 else min(n // 2, a.jmax_big)
        line = np.array([int(cd.grid_map[j, 0, 0]) for j in range(1, jmax + 1)])
        for base in a.smear:
            mm = mmg.MagMag(cd, 1.0, basis="bare", base_smearing=base, min_sigma=a.min_sigma, e_cut=1e-6, gamma_idx=gi, vertex="onshell",
                            verbose=False, exact_excl=a.exact_excl)
            e = mm.eps[line, 0]
            ka = 2 * math.pi * np.arange(1, jmax + 1) / n
            for x in a.kTJS:
                T = x * JS / KB
                nn = mmg.bose(mm.eps, T)
                nn[mm.act == 0] = 0.0
                t0 = time.time()
                g, _ = mm.rates(nn, targets=line, verbose=False)
                g = g[:, 0]
                gH = harris(e, ka, x * JS, JS, S)
                res[(n, base, x)] = (ka, e, g, gH)
                for j in range(jmax):
                    rows.append((n, base, x, T, j + 1, ka[j], e[j], g[j], gH[j]))
                print(f" (1) sc NN, {n}^3, base smearing {base}, k_BT/JS = {x}: ka = {ka[0]:.3f} .. {ka[-1]:.3f}; "
                      f"gamma/gamma_H at ka = {', '.join(f'{ka[j]:.3f}: {g[j] / gH[j]:.3f}' for j in range(min(6, jmax)) if e[j] < x * JS)}"
                      f"  ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(a.out, exist_ok=True)
    np.savetxt(os.path.join(a.out, "harris_sc.csv"), np.array(rows), delimiter=",", fmt="%.10g",
               header="grid,base_smearing,kT_over_JS,T_K,j,ka,eps_meV,gamma_ps-1,gamma_harris_ps-1", comments="")
    # local exponents in T at fixed k (main grid, first base smearing)
    n0, b0 = a.grids[min(1, len(a.grids) - 1)], a.smear[0]
    xs = sorted(a.kTJS)
    print(f" (1) local exponent d ln gamma / d ln T on {n0}^3 (prediction: 2 + 2/ln(k_BT/eps) for eps << k_BT, 5/2 for eps >> k_BT)")
    ka, e = res[(n0, b0, xs[0])][0], res[(n0, b0, xs[0])][1]
    for j in list(range(min(4, len(ka)))) + [len(ka) // 2, len(ka) - 1]:
        s = []
        for x1, x2 in zip(xs[:-1], xs[1:]):
            g1, g2 = res[(n0, b0, x1)][2][j], res[(n0, b0, x2)][2][j]
            p = math.log(g2 / g1) / math.log(x2 / x1)
            xm = math.sqrt(x1 * x2) * JS
            pred = 2 + 2 / math.log(xm / e[j]) if e[j] < xm else float("nan")
            s.append(f"[{x1}-{x2}] {p:.3f} (pred {pred:.3f})")
        print(f"     ka = {ka[j]:.3f} (eps/JS = {e[j] / JS:.4f}): " + "  ".join(s))
    # 1/S^2 at fixed JS
    nS = a.grids[0]
    out = []
    for S2 in (1.0, 2.0):
        cd = sc_stub(nS, J / S2, S2, os.path.join(a.out, f"S{S2:g}"), a.J2 / S2)
        gi = int(cd.grid_map[0, 0, 0])
        mm = mmg.MagMag(cd, 1.0, basis="bare", base_smearing=a.smear[0], min_sigma=a.min_sigma, e_cut=1e-6, gamma_idx=gi, verbose=False,
                        exact_excl=a.exact_excl)
        line = np.array([int(cd.grid_map[j, 0, 0]) for j in range(1, nS // 2 + 1)])
        nn = mmg.bose(mm.eps, 0.2 * JS / KB)
        nn[mm.act == 0] = 0.0
        out.append(mm.rates(nn, targets=line, verbose=False)[0][:, 0])
    r = out[0] / out[1]
    print(f" (1) 1/S^2 scaling at fixed JS ({nS}^3, k_BT = 0.2 JS): gamma(S=1)/gamma(S=2) = {r.min():.12f} .. {r.max():.12f} (exactly 4 expected)")


# ================================================================================================== (2) T scan
def run_tscan(a):
    cd, m, sim = load_full(a.config, "bccFe", a.mesh)
    gi = int(cd.grid_map[0, 0, 0])
    mm = mmg.MagMag(cd, m["lattice_constant"], basis="bare", base_smearing=sim["smearing"], min_sigma=sim.get("min_sigma", 0.001),
                    e_cut=0.2, gamma_idx=gi, vertex="onshell", exact_excl=a.exact_excl)
    qf = cd.q_grid / cd.mesh
    os.makedirs(a.out, exist_ok=True)
    for T in a.T:
        n = mmg.bose(mm.eps, T)
        n[mm.act == 0] = 0.0
        t0 = time.time()
        g, jd = mm.rates(n, targets="ibz")
        f = os.path.join(a.out, f"magmag_rates_T{T:g}.csv")
        with open(f, "w") as fh:
            fh.write(f"# four-magnon RTA rates bcc Fe, T = {T} K, mesh {tuple(cd.mesh)}, smearing {sim['smearing']}, vertex onshell\n")
            fh.write("q_idx,qx,qy,qz,branch,energy_meV,gamma_mm_ps-1\n")
            for k in range(cd.N):
                fh.write(f"{k},{qf[k, 0]:.6f},{qf[k, 1]:.6f},{qf[k, 2]:.6f},0,{mm.eps[k, 0]:.6f},{g[k, 0]:.6e}\n")
        act = mm.act[:, 0] == 1
        print(f" (2) T = {T:6.0f} K: gamma_mm mean {g[act, 0].mean():.4e}, max {g[act, 0].max():.4e} ps^-1  ({time.time() - t0:.0f} s) -> {f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["conv", "fd", "harris", "tscan"])
    ap.add_argument("--config", default="config.toml")
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--mesh_n", type=int, default=8)
    ap.add_argument("--T", type=float, nargs="+", default=None)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[3.0, 10.0])
    ap.add_argument("--ntargets", type=int, default=6)
    ap.add_argument("--dn", type=float, nargs="+", default=[1e-6, 1e-3])
    ap.add_argument("--grids", type=int, nargs="+", default=[48, 64, 96])
    ap.add_argument("--kTJS", type=float, nargs="+", default=[0.1, 0.15, 0.2, 0.3])
    ap.add_argument("--smear", type=float, nargs="+", default=[0.15])
    ap.add_argument("--min_sigma", type=float, default=1e-4)
    ap.add_argument("--J", type=float, default=10.0)
    ap.add_argument("--jmax_big", type=int, default=10)
    ap.add_argument("--J2", type=float, default=0.0, help="harris: NNN coupling (meV); D/a^2 = S (J + 4 J2)")
    ap.add_argument("--exact_excl", type=float, default=0.0, help="drop exactly resonant events |dE| < this (meV), diagnostic")
    ap.add_argument("--out", default="Outputs/magmag_dev/verify")
    a = ap.parse_args()
    if a.check == "conv":
        a.T = (a.T or [300.0])[0]
        run_conv(a)
    elif a.check == "fd":
        a.T = (a.T or [300.0])[0]
        run_fd(a)
    elif a.check == "harris":
        run_harris(a)
    else:
        a.T = a.T or [100.0, 300.0, 600.0, 1000.0]
        run_tscan(a)


if __name__ == "__main__":
    main()
