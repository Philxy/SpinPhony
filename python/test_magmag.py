"""
Tests of the four-magnon kernels (python/magmag_gpu.py, theory/magmag.txt).

  python python/test_magmag.py --stub 4            # magnon-only stub on a 4x4x4 bcc Fe grid (no phonons); works with
                                                   # NUMBA_ENABLE_CUDASIM=1 on a machine without GPU (slow, tiny grids only)
  python python/test_magmag.py --config config.toml --material bccFe --mesh Inputs/bccFe/grid_12x12x12.h5 [--dyn] [--out DIR]

Checks
  A  vertex identities on random quadruples (CPU): Hermiticity |V_12;34| = |V_34;12|, pair symmetry, on-shell form == bare
     form when J~1 + J~2 = J~3 + J~4, Goldstone limit N V(0,k2;k3,k4) = (e3 + e4 - e2 - gap) / 2S
  B  GPU target kernel vs brute-force numpy reference (a few targets, small grids)
  C  irreducible-wedge rates vs all-target rates (symmetry unfolding)
  D  event list: RTA rates from the events == target kernel; n_BE(T, mu) stationarity; number conservation
  E  (--dyn) magnon-magnon-only time evolution from a non-thermal distribution: N conserved, entropy increasing, relaxation to
     n_BE(T*, mu*) with (T*, mu*) fixed by the conserved N and E
Writes <out>/magmag_rates.csv (RTA rates at --T) and <out>/magmag_test_dyn.csv (with --dyn).
"""
import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import magmag_gpu as mmg                                     # noqa: E402


# ------------------------------------------------------------------------------------------------------------- data
def make_stub(mesh_n, jij_file, template_h5, lattice_constant, anisotropy, snap=True):
    """magnon-only CrystalDataSoA on an arbitrary Gamma-centred mesh (cell / moments from template_h5)"""
    import h5py
    import SpinPhony as SP
    cd = SP.CrystalDataSoA.__new__(SP.CrystalDataSoA)
    cd.jij_interactions = np.loadtxt(jij_file, delimiter=",", skiprows=1)
    with h5py.File(template_h5, "r") as f:
        cd.reciprocal_lattice = f["reciprocal_lattice"][:]
        cd.mag_moments = f["mag_moments"][:]
        cd.l_atoms = int(f["natom"][()])
    cd.snap_bonds = snap
    if snap:
        cd.jij_interactions[:, 0:3] = cd._snap_to_lattice(cd.jij_interactions[:, 0:3], lattice_constant, "Jij")
    cd.mesh = np.array([mesh_n] * 3, dtype=np.int64)
    cd.N = mesh_n ** 3
    cd.mag_indices = np.where(np.abs(cd.mag_moments) > 1e-2)[0]
    cd.n_mag_branches = len(cd.mag_indices)
    g = np.array([(i, j, k) for i in range(mesh_n) for j in range(mesh_n) for k in range(mesh_n)], dtype=np.int32)
    cd.q_grid = g
    cd.grid_map = np.zeros((mesh_n,) * 3, dtype=np.int32)
    cd.grid_map[g[:, 0], g[:, 1], g[:, 2]] = np.arange(cd.N)
    cd.w_mag = np.zeros((cd.N, cd.n_mag_branches))
    cd._compute_magnon_dispersions(K_anisotropy=anisotropy, lattice_constant=lattice_constant)
    f = cd.q_grid / cd.mesh
    cd.q_grid_cart = (f - np.round(f)) @ (cd.reciprocal_lattice * 2 * np.pi)
    return cd


def load_full(config, material, mesh_override, snap=True):
    import tomllib
    import SpinPhony as SP
    with open(config, "rb") as fh:
        cfg = tomllib.load(fh)
    m = cfg["materials"][material]
    cd = SP.CrystalDataSoA(mesh_override or m["mesh"], m["jij"], slc_files=m["slc_files"], lattice_constant=m["lattice_constant"],
                           anisotropy=m["anisotropy"], snap_bonds=snap)
    return cd, m, cfg["simulation"]


# ------------------------------------------------------------------------------------------------------------- A
def check_vertex(mm, rng, n_test=4000):
    cd = mm.cd
    g, mesh, N = cd.q_grid, mm.mesh, mm.N
    kid = lambda v: cd.grid_map[tuple((v % mesh).T)]
    i1, i2, i3 = rng.integers(0, N, (3, n_test))
    i4 = kid(g[i1] + g[i2] - g[i3])

    def v2(a, b, c, d, onshell):
        d13 = kid(g[a] - g[c]); d23 = kid(g[b] - g[c])
        J = mm.Jt[:, 0, 0].real
        D = 2 * J[d13] + 2 * J[d23]
        if onshell:
            return np.abs((2 * (J[c] + J[d]) - D) * (2 * (J[a] + J[b]) - D)) / 4
        return (0.5 * (J[a] + J[b] + J[c] + J[d] - D)) ** 2

    if mm.nsub == 1:
        hb = np.max(np.abs(v2(i1, i2, i3, i4, 0) - v2(i3, i4, i1, i2, 0)))
        ps = np.max(np.abs(v2(i1, i2, i3, i4, 0) - v2(i2, i1, i4, i3, 0)))
        ho = np.max(np.abs(v2(i1, i2, i3, i4, 1) - v2(i3, i4, i1, i2, 1)))
        print(f" A  vertex: max | |V_12;34|^2 - |V_34;12|^2 | = {hb:.2e} (bare), {ho:.2e} (on-shell);  pair symmetry {ps:.2e}  (meV^2)")
        # on-shell == bare where the bare energies are conserved
        e = mm.eps[:, 0]
        dE = e[i1] + e[i2] - e[i3] - e[i4]
        J = mm.Jt[:, 0, 0].real
        # W_B - W_A = 2 (J1 + J2 - J3 - J4) = -2 dE / S  (the constant gap cancels)
        dEiso = dE
        WA = 2 * (J[i3] + J[i4]) - 2 * J[kid(g[i1] - g[i3])] - 2 * J[kid(g[i2] - g[i3])]
        WB = 2 * (J[i1] + J[i2]) - 2 * J[kid(g[i1] - g[i3])] - 2 * J[kid(g[i2] - g[i3])]
        print(f"    W_B - W_A + 2 dE / S : max {np.max(np.abs(WB - WA + 2 * dEiso / mm.S)):.2e} meV  (0: on the shell W_A = W_B = 2 v_bare)")
        # Goldstone: k1 = Gamma
        G = int(cd.grid_map[0, 0, 0])
        j2, j3 = rng.integers(0, N, (2, n_test))
        j4 = kid(g[j2] - g[j3])
        vb = 0.5 * (J[G] + J[j2] + J[j3] + J[j4] - 2 * J[kid(g[G] - g[j3])] - 2 * J[kid(g[j2] - g[j3])])
        pred = (e[j3] + e[j4] - e[j2] - mm.K_shift) / (2 * mm.S)
        print(f" A  Goldstone: max | N V(0,k2;k3,k4) - (e3 + e4 - e2 - 2SK)/2S | = {np.max(np.abs(vb - pred)):.2e} meV "
              f"(scale {np.max(np.abs(pred)):.1f} meV); on-shell form at k1 = 0: max |v| = "
              f"{np.sqrt(np.max(v2(np.full(n_test, G), j2, j3, j4, 1))):.2e} meV")


# ------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", type=int, default=0)
    ap.add_argument("--config", default="config.toml")
    ap.add_argument("--material", default="bccFe")
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--T", type=float, default=300.0)
    ap.add_argument("--smearing", type=float, default=None)
    ap.add_argument("--min_sigma", type=float, default=None)
    ap.add_argument("--vertex", default="onshell", choices=["onshell", "bare"])
    ap.add_argument("--basis", default="bare", choices=["bare", "hybrid"])
    ap.add_argument("--ref_targets", type=int, default=3, help="targets for the brute-force CPU reference (0 = skip)")
    ap.add_argument("--no_all", action="store_true", help="skip the all-target run (symmetry check C)")
    ap.add_argument("--dyn", action="store_true")
    ap.add_argument("--bench", type=int, default=0, help="time N steps of the shared-memory vs the legacy (global-atomic) time-step kernel and compare dn/dt")
    ap.add_argument("--dyn_time", type=float, default=20.0, help="ps")
    ap.add_argument("--dyn_steps", type=int, default=4000)
    ap.add_argument("--out", default="Outputs/magmag_test")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(7)

    if a.stub:
        cd = make_stub(a.stub, "Inputs/bccFe/Fe_Jij_scaled.csv", "Inputs/bccFe/grid_12x12x12.h5", 2.8665, 0.005)
        lat, smear, msig = 2.8665, 0.15, 0.001
    else:
        cd, m, sim = load_full(a.config, a.material, a.mesh)
        lat, smear, msig = m["lattice_constant"], sim["smearing"], sim.get("min_sigma", 0.5)
    smear = a.smearing if a.smearing is not None else smear
    msig = a.min_sigma if a.min_sigma is not None else msig
    gamma_idx = int(cd.grid_map[0, 0, 0])
    print(f"grid {tuple(cd.mesh)}  N = {cd.N}  smearing {smear}  min_sigma {msig} meV  T = {a.T} K  vertex {a.vertex}")
    mm = mmg.MagMag(cd, lat, basis=a.basis, base_smearing=smear, min_sigma=msig, e_cut=0.2, gamma_idx=gamma_idx, vertex=a.vertex)

    if a.basis == "bare":
        check_vertex(mm, rng)

    n_eq = mmg.bose(mm.eps, a.T)
    n_eq[mm.act == 0] = 0.0

    # B: CPU reference
    if a.ref_targets > 0:
        tg = rng.choice(np.nonzero(mm.act.any(axis=1))[0], a.ref_targets, replace=False)
        t0 = time.time()
        g_gpu, _ = mm.rates(n_eq, targets=tg, verbose=False)
        t1 = time.time()
        g_cpu = mmg.reference_rates_cpu(mm, n_eq, tg)
        ok = np.abs(g_cpu) > 0
        rel = np.max(np.abs(g_gpu[ok] - g_cpu[ok]) / np.abs(g_cpu[ok])) if ok.any() else float("nan")
        print(f" B  target kernel vs numpy reference ({len(tg)} k-points): max rel. dev. {rel:.2e}  "
              f"(gamma = {np.round(g_gpu[ok], 6).tolist()} ps^-1; GPU {t1 - t0:.1f} s)")

    # C: IBZ vs all
    t0 = time.time()
    g_ibz, jdos = mm.rates(n_eq, targets="ibz")
    t1 = time.time()
    print(f"    IBZ rates: {t1 - t0:.1f} s")
    if not a.no_all:
        g_all, _ = mm.rates(n_eq, targets="all", verbose=False)
        t2 = time.time()
        ok = (mm.act == 1) & (np.abs(g_all) > 1e-12)
        print(f" C  IBZ-unfolded vs all-target rates: max rel. dev. {np.max(np.abs(g_ibz[ok] - g_all[ok]) / g_all[ok]):.2e} "
              f"({int(ok.sum())} modes; all-target {t2 - t1:.1f} s)")
    act = mm.act == 1
    print(f"    gamma_mm at {a.T} K: mean {g_ibz[act].mean():.4e}, median {np.median(g_ibz[act]):.4e}, max {g_ibz[act].max():.4e} ps^-1; "
          f"min {g_ibz[act].min():.3e}")
    qf = cd.q_grid / cd.mesh
    with open(os.path.join(a.out, "magmag_rates.csv"), "w") as fh:
        fh.write(f"# four-magnon RTA rates, T = {a.T} K, smearing {smear}, min_sigma {msig} meV, vertex {a.vertex}, basis {a.basis}, "
                 f"mesh {tuple(cd.mesh)}\nq_idx,qx,qy,qz,branch,energy_meV,gamma_mm_ps-1,tau_ps,jdos_per_meV,mag_weight\n")
        for k in range(cd.N):
            for b in range(mm.B):
                if not act[k, b]:
                    continue
                gm = g_ibz[k, b]
                fh.write(f"{k},{qf[k, 0]:.6f},{qf[k, 1]:.6f},{qf[k, 2]:.6f},{b},{mm.eps[k, b]:.6f},{gm:.6e},"
                         f"{(1 / gm if gm > 0 else float('inf')):.6e},{jdos[k, b]:.6e},{mm.mag_weight[k, b]:.4f}\n")
    print(f"    -> {a.out}/magmag_rates.csv")

    # D: events
    try:
        mm.scan_events(buffer_gb=60.0)
    except SystemExit as e:
        print(f" D  skipped: {e}")
        return
    gmax, g_ev = mm.startup_checks(a.T, gamma_targets=g_ibz)

    if a.bench:
        from numba import cuda
        n0 = mmg.bose(mm.eps, 2.0 * a.T)
        n0[mm.act == 0] = 0.0
        d_n = cuda.to_device(np.ascontiguousarray(n0))
        res = {}
        for legacy in (True, False):
            d_dn = cuda.to_device(np.zeros(mm.N * mm.B))
            mm.time_step(d_n, d_dn, legacy=legacy)
            cuda.synchronize()
            d_dn = cuda.to_device(np.zeros(mm.N * mm.B))
            t0 = time.time()
            for _ in range(a.bench):
                mm.time_step(d_n, d_dn, legacy=legacy)
            cuda.synchronize()
            res[legacy] = ((time.time() - t0) / a.bench, d_dn.copy_to_host() / a.bench)
        dl, dn = res[True][1], res[False][1]
        t0 = time.time()
        for _ in range(3):
            fl = mm.flux(d_n)
        cuda.synchronize()
        tf = (time.time() - t0) / 3
        # numpy reference of the flux sums from the stored events
        idx = mm.events[0].copy_to_host()[:, :mm.events[3]]
        w = mm.events[1].copy_to_host()[:mm.events[3]]
        nf = n0.ravel()
        ef = mm.eps.ravel()
        na, nb, nc, nd = (nf[idx[q]] for q in range(4))
        R = (2 * np.pi / mmg.HBAR) / mm.N ** 2 * w * ((na + 1) * (nb + 1) * nc * nd - na * nb * (nc + 1) * (nd + 1))
        ref = np.array([0.0, np.sum(R * (ef[idx[0]] + ef[idx[1]] - ef[idx[2]] - ef[idx[3]])), np.sum(np.abs(R)), 0.0]) / mm.N
        print(f" BENCH flux: {tf * 1e3:.1f} ms;  dE/dt {fl[1]:.6e} (numpy {ref[1]:.6e}), sum|R| {fl[2]:.6e} (numpy {ref[2]:.6e}), dN/dt {fl[0]:.2e}, entropy {fl[3]:.3e}")
        print(f" BENCH time step ({mm.events[3]:,} events): legacy {res[True][0] * 1e3:.2f} ms, shared {res[False][0] * 1e3:.2f} ms "
              f"(x{res[True][0] / res[False][0]:.1f});  max|dn_shared - dn_legacy| / max|dn| = {np.abs(dn - dl).max() / np.abs(dl).max():.2e};  "
              f"sum dn: legacy {dl.sum():.2e}, shared {dn.sum():.2e}")

    # E: magmag-only dynamics
    if a.dyn:
        from numba import cuda
        eps = mm.eps
        # non-thermal start: half the modes at 2T/3, the other half at 4T/3 (alternating by energy rank) + mu = 0
        n0 = 0.5 * (mmg.bose(eps, 0.3 * a.T) + mmg.bose(eps, 2.0 * a.T))
        n0[~act] = 0.0
        Ntot0 = n0[act].sum(); E0 = (eps * n0)[act].sum()
        g0max = float(np.max(np.abs(mm.gamma_events(n0))))
        gmax = max(gmax, g0max)
        dt = min(a.dyn_time / a.dyn_steps, 0.05 / max(gmax, 1e-30))
        steps = int(math.ceil(a.dyn_time / dt))
        print(f" E  magnon-magnon-only dynamics: {steps} Euler steps of {dt:.3e} ps (gamma_max {gmax:.3e} ps^-1)")
        Ts, mus = solve_T_mu(eps[act], Ntot0, E0)
        d_n = cuda.to_device(n0)
        d_dn = cuda.to_device(np.zeros(cd.N * mm.B))
        rows = []
        nrec = 60
        rec = set(np.unique(np.round(np.geomspace(1, steps, nrec)).astype(int)).tolist()) | {0}

        def entropy(n):
            n = n[act]
            n = n[n > 0]
            return float(np.sum((n + 1) * np.log1p(n) - n * np.log(n)))

        for s in range(steps + 1):
            if s in rec or s == steps:
                n = d_n.copy_to_host()
                fl = mm.flux(d_n)
                T_fit, mu_fit, res = fit_T_mu(eps[act], n[act])
                nst = mmg.bose(eps, Ts, mus)
                dist = float(np.sum(eps[act] * np.abs(n[act] - nst[act])) / np.sum(eps[act] * nst[act]))
                rows.append((s * dt, n[act].sum() / Ntot0 - 1, (eps * n)[act].sum() / E0 - 1, entropy(n), T_fit, mu_fit, res, fl[0], fl[1], fl[3], dist))
            if s == steps:
                break
            mm.time_step(d_n, d_dn)
            cuda.synchronize()
            from SpinPhony import apply_euler_hybrid
            apply_euler_hybrid[math.ceil(cd.N * mm.B / 256), 256](d_n, d_dn, dt)
        with open(os.path.join(a.out, "magmag_test_dyn.csv"), "w") as fh:
            fh.write("time_ps,dN_rel,dE_rel,entropy,T_fit,mu_fit_meV,fit_resid,dNdt_cell,dEdt_cell,entropy_prod_cell,dist_to_BE_Tstar_mustar\n")
            for r in rows:
                fh.write(",".join(f"{x:.8e}" for x in r) + "\n")
        r0, r1 = rows[0], rows[-1]
        S_series = np.array([r[3] for r in rows])
        print(f"    N drift {r1[1]:+.3e}, E drift {r1[2]:+.3e} (broadening), entropy {r0[3]:.6e} -> {r1[3]:.6e} "
              f"(decreasing steps: {int(np.sum(np.diff(S_series) < -1e-10 * abs(S_series[0])))})")
        print(f"    fit n = n_BE(T, mu): t = 0: T {r0[4]:.2f} K mu {r0[5]:+.3f} meV resid {r0[6]:.2e};  t = {r1[0]:.3g} ps: "
              f"T {r1[4]:.2f} K mu {r1[5]:+.3f} meV resid {r1[6]:.2e}")
        print(f"    prediction from conserved (N, E): T* = {Ts:.2f} K, mu* = {mus:+.3f} meV;  energy-weighted distance of n(t) to "
              f"n_BE(T*, mu*): {r0[10]:.3e} -> {r1[10]:.3e}")
        print(f"    -> {a.out}/magmag_test_dyn.csv")


def fit_T_mu(eps, n):
    if not np.all(np.isfinite(n)) or (n > 1e-8).sum() < 2:
        return float("nan"), float("nan"), float("nan")
    """least-squares fit of n_BE(eps; T, mu) on modes with n > 1e-8: ln(1 + 1/n) = (eps - mu) / kT (linear in eps)"""
    m = n > 1e-8
    y = np.log1p(1.0 / n[m])
    A = np.vstack([eps[m], np.ones(m.sum())]).T
    wts = np.sqrt(n[m])                                      # weight populated modes
    coef, *_ = np.linalg.lstsq(A * wts[:, None], y * wts, rcond=None)
    beta, c = coef
    T = 1.0 / (mmg.KB * beta)
    mu = -c / beta
    resid = float(np.sqrt(np.average((A @ coef - y) ** 2, weights=n[m])))
    return T, mu, resid


def solve_T_mu(eps, N0, E0):
    """(T, mu) of the Bose-Einstein distribution with total number N0 and energy E0 (nested bisection, mu < min eps)"""
    emin = float(eps.min())

    def n_of(T, mu):
        return 1.0 / np.expm1(np.clip((eps - mu) / (mmg.KB * T), 1e-300, 700))

    def mu_of(T):
        lo, hi = emin - 1e4, emin - 1e-12
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if n_of(T, mid).sum() > N0:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    lo, hi = 1.0, 1e5                                         # at fixed N, E grows with T
    for _ in range(100):
        T = math.sqrt(lo * hi)
        if (eps * n_of(T, mu_of(T))).sum() > E0:
            hi = T
        else:
            lo = T
    T = math.sqrt(lo * hi)
    return T, mu_of(T)


if __name__ == "__main__":
    main()
