"""
Four-magnon (magnon-magnon, exchange) scattering for SpinPhony  [--magmag]

Physics: theory/magmag.txt (Appendix "Four-Magnon Scattering"). Isotropic Heisenberg exchange, Holstein-Primakoff to
next-to-leading order in 1/S, golden rule for 2 <-> 2 processes:

    dn_1/dt = pi/hbar sum_{2,3,4} delta_{k1+k2,k3+k4} |V_12;34|^2 F_12;34 delta(e1+e2-e3-e4)
    F_12;34 = (n1+1)(n2+1) n3 n4 - n1 n2 (n3+1)(n4+1)
    gamma_1 = pi/hbar sum_{2,3,4} delta |V|^2 [n2 (n3 + n4 + 1) - n3 n4] delta(...)          (RTA, n = n_BE(T), mu = 0)

Code conventions (CrystalDataSoA._compute_magnon_dispersions): e(k) = S (J~(0) - J~(k)) + 2 S K with the Jij of the csv
(J_code; every bond listed in both directions) and S = |mag_moment| / 2 of the mesh file, the SAME S for every magnetic
sublattice. This is linear spin-wave theory of  H = -1/2 sum_{i != j} J_code S_i . S_j  for spins of length S, i.e. the
paper normalisation J_paper / (S_n S_m) = J_code / 2. In these units the vertex of Eq. (Vmm_bare) carries no explicit S:

    N V~_12;34 = sum_nm [ -1/2 J~_nm(k4-k2) A*_n1 A*_m2 A_n3 A_m4 + 1/4 J~_nm(k4) A*_n1 A*_n2 A_n3 A_m4
                          + 1/4 J~_nm(-k2) A*_n1 A*_m2 A_n3 A_n4 ]
    V_12;34 = V~_12;34 + V~_21;34 + V~_12;43 + V~_21;43           (v = N V is intensive, meV)

(the S dependence of the physical rate enters through J_code = e / S). J~ and the amplitudes A_{n nu}(k) are in the
UNIT-CELL gauge (lattice vectors R_j only), so that A(k + G) = A(k) and umklapp needs no extra phase; the code's magnon
eigenvectors are in the atomic-position gauge and are converted with A_cell = exp(i k.tau_n) A_atomic.
  bare basis   : A = U (eigenvectors of the bare magnon Hamiltonian), modes = magnon bands, energies w_mag.
  hybrid basis : A_{n mu}(k) = particle (normal) magnon block of the magnon-polaron Bogoliubov vectors, modes = all hybrid
                 branches with magnon weight sum_n |A_n mu|^2 >= w_min, energies w_hyb. The anomalous blocks (and with them
                 the number non-conserving quartic terms) are neglected: leading order in the magnon-phonon mixing.

Vertex form ("onshell", default for ONE magnetic sublattice): with J~ real and even,
    v_bare = 1/2 [J~1 + J~2 + J~3 + J~4 - D],  D = J~(k1-k3) + J~(k1-k4) + J~(k2-k3) + J~(k2-k4)
    W_A = 2 (J~3 + J~4) - D,   W_B = 2 (J~1 + J~2) - D,   |v|^2_onshell = |W_A W_B| / 4      (times |A1 A2 A3 A4|^2)
On the energy shell J~1 + J~2 = J~3 + J~4 (the constant anisotropy gap cancels in 2 <-> 2), hence W_A = W_B = 2 v_bare and
|v|^2_onshell = |v_bare|^2 exactly; off the shell (inside the Gaussian width) W_A vanishes identically for k1 -> 0 or k2 -> 0 and
W_B for k3 -> 0 or k4 -> 0, so the broadened delta does not produce the spurious O(sigma^2) Goldstone-mode scattering of the bare
HP vertex (v_bare(k1 = 0) = (e3 + e4 - e2) / 2S, theory/magmag.txt). "bare" uses v_bare (any number of sublattices).

Discretisation: Monkhorst-Pack grid, Kronecker delta exact (k4 = k1 + k2 - k3 folded onto the grid), energy delta = Gaussian
normalised over +-2 sigma (0.4179 / sigma, as all other SpinPhony scans), adaptive width
    sigma = max(base * sqrt(var / 12), min_sigma),  var = h^2 (1/3) sum_{pairs j<l of the 4 modes} |v_j - v_l|^2
(v = grad_k e cartesian, h = (V_BZ / N)^(1/3) the grid spacing; rotation invariant, so the point-group reduction is exact; the other
SpinPhony scans use the per-fractional-axis form sum_a (de/df_a / mesh_a)^2, which depends on the cell shape). This is the Feng-Ruan
two-free-momenta width averaged over the 12 choices of
the fixed and the dependent mode, so the weight of an event is the same for all four participants (needed for exact number
conservation of the event list and for gamma(event list) == gamma(target kernel)). Excluded: modes below e_cut and the Gamma
point, repeated modes (1 = 2, 3 = 4) and the trivial forward events {3,4} = {1,2} (all O(1/N), theory/magmag.txt).

Event list (dynamics, full collision integral): canonical unordered events {a,b}|{c,d} (labels a < b, c < d, a < c, all four
distinct; label = k_idx * B + branch) with w = |v|^2 delta. Each event updates the four populations by
    R = (2 pi / hbar) / N^2  w  F_ab;cd,      dn_a += R, dn_b += R, dn_c -= R, dn_d -= R
(the ordered sum of the theory contains every canonical event twice for each participant: pi/hbar x 2). Magnon number (and S^z)
is conserved to rounding; energy up to the Gaussian broadening (reported by the flux diagnostic).
Linearised (RTA) rates from the same events:  gamma_a += pref w [n_b (n_c+1)(n_d+1) - (n_b+1) n_c n_d],  gamma_c += pref w
[(n_a+1)(n_b+1) n_d - n_a n_b (n_d+1)], and a <-> b, c <-> d.
Target kernel (RTA rates without storing events, any grid size): ordered sum over (k2, k3) for every branch of the target k1,
prefactor (pi / hbar) / N^2. Point-group symmetry (one magnetic sublattice) reduces the targets to the irreducible wedge.
"""
import math

import numpy as np
from numba import cuda, complex128, float64

HBAR = 0.6582119569                  # meV ps
KB = 0.08617333262                   # meV / K
GAUSS_NORM = 0.4179                  # 1 / (sqrt(2 pi) erf(sqrt 2)): Gaussian normalised over +-2 sigma
MAXB = 32                            # max branches per k-point (hybrid CrI3: 26)
MAXS = 4                             # max magnetic sublattices
EV_BYTES = 4 * 4 + 8                 # one stored event: 4 int32 labels + float64 weight


# ======================================================================================================= device helpers
@cuda.jit(device=True, inline=True)
def _kidx(q_grid, grid_map, mesh, i1, s1, i2, s2, i3, s3):
    """grid index of s1 k_i1 + s2 k_i2 + s3 k_i3 (s = -1, 0, +1)"""
    x = (s1 * q_grid[i1, 0] + s2 * q_grid[i2, 0] + s3 * q_grid[i3, 0]) % mesh[0]
    y = (s1 * q_grid[i1, 1] + s2 * q_grid[i2, 1] + s3 * q_grid[i3, 1]) % mesh[1]
    z = (s1 * q_grid[i1, 2] + s2 * q_grid[i2, 2] + s3 * q_grid[i3, 2]) % mesh[2]
    return grid_map[x, y, z]


@cuda.jit(device=True, inline=True)
def _sigma(grad, i1, b1, i2, b2, i3, b3, i4, b4, mesh, base, min_sigma):
    var = 0.0
    for al in range(3):
        g1 = grad[i1, b1, al]
        g2 = grad[i2, b2, al]
        g3 = grad[i3, b3, al]
        g4 = grad[i4, b4, al]
        s = ((g1 - g2) ** 2 + (g1 - g3) ** 2 + (g1 - g4) ** 2 + (g2 - g3) ** 2 + (g2 - g4) ** 2 + (g3 - g4) ** 2) / 3.0
        var += s
    sig = base * math.sqrt(var / 12.0)
    return sig if sig > min_sigma else min_sigma


@cuda.jit(device=True, inline=True)
def _jt(Jt, k, n, m, conj):
    v = Jt[k, n, m]
    return v.conjugate() if conj else v


@cuda.jit(device=True)
def _vt(Jt, nsub, iD, cD, iS, iQ, A, ip, bp, iq, bq, ir, br, is_, bs):
    """N V~_{pq;rs}: J~(k_s - k_q) at grid index iD (conjugated if cD), J~(k_s) at iS, J~(-k_q) = conj J~(k_q) at iQ."""
    t = 0.0 + 0.0j
    for n in range(nsub):
        apn = A[ip, n, bp].conjugate()
        aqn = A[iq, n, bq].conjugate()
        arn = A[ir, n, br]
        asn = A[is_, n, bs]
        for m in range(nsub):
            aqm = A[iq, m, bq].conjugate()
            asm = A[is_, m, bs]
            t += -0.5 * _jt(Jt, iD, n, m, cD) * apn * aqm * arn * asm
            t += 0.25 * _jt(Jt, iS, n, m, False) * apn * aqn * arn * asm
            t += 0.25 * _jt(Jt, iQ, n, m, True) * apn * aqm * arn * asn
    return t


@cuda.jit(device=True)
def _v2(Jt, A, nsub, onshell, i1, b1, i2, b2, i3, b3, i4, b4, d13, d23):
    """|v|^2 = |N V_12;34|^2 (meV^2); d13 = index of k1 - k3, d23 = index of k2 - k3."""
    if onshell and nsub == 1:
        # one sublattice: J~ real and even; amplitudes factor out
        J1 = Jt[i1, 0, 0].real
        J2 = Jt[i2, 0, 0].real
        J3 = Jt[i3, 0, 0].real
        J4 = Jt[i4, 0, 0].real
        D = 2.0 * Jt[d13, 0, 0].real + 2.0 * Jt[d23, 0, 0].real
        WA = 2.0 * (J3 + J4) - D
        WB = 2.0 * (J1 + J2) - D
        amp = abs(A[i1, 0, b1] * A[i2, 0, b2] * A[i3, 0, b3] * A[i4, 0, b4])
        return amp * amp * abs(WA * WB) * 0.25
    # general symmetrised vertex; k4-k2 = k1-k3, k4-k1 = k2-k3, k3-k2 = -(k2-k3), k3-k1 = -(k1-k3)
    v = _vt(Jt, nsub, d13, False, i4, i2, A, i1, b1, i2, b2, i3, b3, i4, b4)        # V~_12;34
    v += _vt(Jt, nsub, d23, False, i4, i1, A, i2, b2, i1, b1, i3, b3, i4, b4)       # V~_21;34
    v += _vt(Jt, nsub, d23, True, i3, i2, A, i1, b1, i2, b2, i4, b4, i3, b3)        # V~_12;43
    v += _vt(Jt, nsub, d13, True, i3, i1, A, i2, b2, i1, b1, i4, b4, i3, b3)        # V~_21;43
    return v.real * v.real + v.imag * v.imag


# ======================================================================================================= kernels
@cuda.jit
def mm_rates_targets(targets, q_grid, grid_map, mesh, eps, act, grad, A, Jt, nsub, onshell, base, min_sigma, de_excl,
                     n_occ, gamma_out, nres_out):
    """thread = (target t, grid k3); loops over grid k2. gamma_out[t, b1] += pi/(hbar N^2) sum |v|^2 delta [n2(n3+n4+1) - n3 n4]."""
    t, i3 = cuda.grid(2)
    N = q_grid.shape[0]
    if t >= targets.shape[0] or i3 >= N:
        return
    i1 = targets[t]
    B = eps.shape[1]
    g = cuda.local.array(MAXB, dtype=float64)
    nr = cuda.local.array(MAXB, dtype=float64)
    for b in range(B):
        g[b] = 0.0
        nr[b] = 0.0
    d13 = _kidx(q_grid, grid_map, mesh, i1, 1, i3, -1, i3, 0)
    for i2 in range(N):
        i4 = _kidx(q_grid, grid_map, mesh, i1, 1, i2, 1, i3, -1)
        d23 = _kidx(q_grid, grid_map, mesh, i2, 1, i3, -1, i3, 0)
        for b1 in range(B):
            if act[i1, b1] == 0:
                continue
            e1 = eps[i1, b1]
            for b2 in range(B):
                if act[i2, b2] == 0 or (i2 == i1 and b2 == b1):
                    continue
                e2 = eps[i2, b2]
                n2 = n_occ[i2, b2]
                for b3 in range(B):
                    if act[i3, b3] == 0 or (i3 == i1 and b3 == b1) or (i3 == i2 and b3 == b2):
                        continue
                    e3 = eps[i3, b3]
                    for b4 in range(B):
                        if act[i4, b4] == 0 or (i4 == i1 and b4 == b1) or (i4 == i2 and b4 == b2) or (i4 == i3 and b4 == b3):
                            continue
                        dE = e1 + e2 - e3 - eps[i4, b4]
                        sig = _sigma(grad, i1, b1, i2, b2, i3, b3, i4, b4, mesh, base, min_sigma)
                        if abs(dE) >= 2.0 * sig or abs(dE) < de_excl:
                            continue
                        w = _v2(Jt, A, nsub, onshell, i1, b1, i2, b2, i3, b3, i4, b4, d13, d23) \
                            * (GAUSS_NORM / sig) * math.exp(-0.5 * dE * dE / (sig * sig))
                        n3 = n_occ[i3, b3]
                        n4 = n_occ[i4, b4]
                        g[b1] += w * (n2 * (n3 + n4 + 1.0) - n3 * n4)
                        nr[b1] += (GAUSS_NORM / sig) * math.exp(-0.5 * dE * dE / (sig * sig))
    pref = (math.pi / HBAR) / (float(N) * float(N))
    for b in range(B):
        if g[b] != 0.0:
            cuda.atomic.add(gamma_out, (t, b), pref * g[b])
        if nr[b] != 0.0:
            cuda.atomic.add(nres_out, (t, b), nr[b] / (float(N) * float(N)))


@cuda.jit
def mm_scan_events(q_grid, grid_map, mesh, eps, act, grad, A, Jt, nsub, onshell, base, min_sigma, store,
                   idx_out, w_out, count):
    """thread = (k1, k2) with k1 <= k2; loop over k3 with k3 <= k4. Canonical events a < b, c < d, a < c, all distinct."""
    i1, i2 = cuda.grid(2)
    N = q_grid.shape[0]
    if i1 >= N or i2 >= N or i1 > i2:
        return
    B = eps.shape[1]
    for i3 in range(N):
        i4 = _kidx(q_grid, grid_map, mesh, i1, 1, i2, 1, i3, -1)
        if i3 > i4:
            continue
        d13 = -1
        for b1 in range(B):
            if act[i1, b1] == 0:
                continue
            a = i1 * B + b1
            for b2 in range(B):
                if act[i2, b2] == 0:
                    continue
                bb = i2 * B + b2
                if bb <= a:
                    continue
                for b3 in range(B):
                    if act[i3, b3] == 0:
                        continue
                    c = i3 * B + b3
                    if c <= a or c == bb:
                        continue
                    for b4 in range(B):
                        if act[i4, b4] == 0:
                            continue
                        d = i4 * B + b4
                        if d <= c or d == bb:
                            continue
                        dE = eps[i1, b1] + eps[i2, b2] - eps[i3, b3] - eps[i4, b4]
                        sig = _sigma(grad, i1, b1, i2, b2, i3, b3, i4, b4, mesh, base, min_sigma)
                        if abs(dE) >= 2.0 * sig:
                            continue
                        if store == 0:
                            cuda.atomic.add(count, 0, 1)
                            continue
                        if d13 < 0:
                            d13 = _kidx(q_grid, grid_map, mesh, i1, 1, i3, -1, i3, 0)
                        d23 = _kidx(q_grid, grid_map, mesh, i2, 1, i3, -1, i3, 0)
                        w = _v2(Jt, A, nsub, onshell, i1, b1, i2, b2, i3, b3, i4, b4, d13, d23) \
                            * (GAUSS_NORM / sig) * math.exp(-0.5 * dE * dE / (sig * sig))
                        if w > 0.0:
                            ci = cuda.atomic.add(count, 0, 1)
                            if ci < w_out.shape[0]:
                                idx_out[0, ci] = a
                                idx_out[1, ci] = bb
                                idx_out[2, ci] = c
                                idx_out[3, ci] = d
                                w_out[ci] = w


@cuda.jit
def mm_time_step(idx_in, w_in, count, n_occ, dn_flat, N_points):
    """full collision integral: R = 2pi/(hbar N^2) w F_ab;cd;  dn_a += R, dn_b += R, dn_c -= R, dn_d -= R"""
    i = cuda.grid(1)
    if i >= count[0] or i >= w_in.shape[0]:
        return
    B = n_occ.shape[1]
    a = idx_in[0, i]
    b = idx_in[1, i]
    c = idx_in[2, i]
    d = idx_in[3, i]
    na = n_occ[a // B, a % B]
    nb = n_occ[b // B, b % B]
    nc = n_occ[c // B, c % B]
    nd = n_occ[d // B, d % B]
    F = (na + 1.0) * (nb + 1.0) * nc * nd - na * nb * (nc + 1.0) * (nd + 1.0)
    R = (2.0 * math.pi / HBAR) / (float(N_points) * float(N_points)) * w_in[i] * F
    cuda.atomic.add(dn_flat, a, R)
    cuda.atomic.add(dn_flat, b, R)
    cuda.atomic.add(dn_flat, c, -R)
    cuda.atomic.add(dn_flat, d, -R)


SH_CHUNK = 4096                                   # float64 entries of the block-local accumulator (32 KB of shared memory)


@cuda.jit
def mm_time_step_shared(idx_in, w_in, count, n_occ, dn_flat, N_points, lo, hi):
    """same collision integral as mm_time_step, but every block accumulates the contributions to the modes lo <= m < hi
    (hi - lo <= SH_CHUNK) in shared memory over a grid-stride loop and flushes them once: the global float64 atomics on a few
    thousand addresses (heavy contention) are replaced by shared-memory atomics; called once per chunk of modes"""
    sh = cuda.shared.array(SH_CHUNK, float64)
    tid = cuda.threadIdx.x
    nt = cuda.blockDim.x
    for j in range(tid, SH_CHUNK, nt):
        sh[j] = 0.0
    cuda.syncthreads()
    B = n_occ.shape[1]
    pref = (2.0 * math.pi / HBAR) / (float(N_points) * float(N_points))
    n = min(count[0], w_in.shape[0])
    for i in range(cuda.grid(1), n, cuda.gridsize(1)):
        a = idx_in[0, i]
        b = idx_in[1, i]
        c = idx_in[2, i]
        d = idx_in[3, i]
        ia = lo <= a < hi
        ib = lo <= b < hi
        ic = lo <= c < hi
        id_ = lo <= d < hi
        if not (ia or ib or ic or id_):
            continue
        na = n_occ[a // B, a % B]
        nb = n_occ[b // B, b % B]
        nc = n_occ[c // B, c % B]
        nd = n_occ[d // B, d % B]
        R = pref * w_in[i] * ((na + 1.0) * (nb + 1.0) * nc * nd - na * nb * (nc + 1.0) * (nd + 1.0))
        if ia:
            cuda.atomic.add(sh, a - lo, R)
        if ib:
            cuda.atomic.add(sh, b - lo, R)
        if ic:
            cuda.atomic.add(sh, c - lo, -R)
        if id_:
            cuda.atomic.add(sh, d - lo, -R)
    cuda.syncthreads()
    for j in range(tid, hi - lo, nt):
        v = sh[j]
        if v != 0.0:
            cuda.atomic.add(dn_flat, lo + j, v)


@cuda.jit
def mm_gamma_events(idx_in, w_in, count, n_occ, gamma_flat, N_points):
    """linearised (RTA) rates of all modes from the very events the dynamics integrates"""
    i = cuda.grid(1)
    if i >= count[0] or i >= w_in.shape[0]:
        return
    B = n_occ.shape[1]
    a = idx_in[0, i]
    b = idx_in[1, i]
    c = idx_in[2, i]
    d = idx_in[3, i]
    na = n_occ[a // B, a % B]
    nb = n_occ[b // B, b % B]
    nc = n_occ[c // B, c % B]
    nd = n_occ[d // B, d % B]
    p = (2.0 * math.pi / HBAR) / (float(N_points) * float(N_points)) * w_in[i]
    cuda.atomic.add(gamma_flat, a, p * (nb * (nc + 1.0) * (nd + 1.0) - (nb + 1.0) * nc * nd))
    cuda.atomic.add(gamma_flat, b, p * (na * (nc + 1.0) * (nd + 1.0) - (na + 1.0) * nc * nd))
    cuda.atomic.add(gamma_flat, c, p * ((na + 1.0) * (nb + 1.0) * nd - na * nb * (nd + 1.0)))
    cuda.atomic.add(gamma_flat, d, p * ((na + 1.0) * (nb + 1.0) * nc - na * nb * (nc + 1.0)))


FLUX_THREADS = 256


@cuda.jit
def mm_flux(idx_in, w_in, count, n_occ, eps_flat, acc, N_points):
    """acc[0] += sum dn (= 0: number), acc[1] += dE_tot/dt (broadening only), acc[2] += sum |R| (scale),
    acc[3] += entropy production sum R ln[(n_a+1)(n_b+1) n_c n_d / (n_a n_b (n_c+1)(n_d+1))] >= 0.
    Grid-stride loop with per-thread sums, shared-memory tree reduction, one global atomic per block and quantity
    (launch with FLUX_THREADS threads per block)."""
    sh = cuda.shared.array((4, FLUX_THREADS), float64)
    tid = cuda.threadIdx.x
    B = n_occ.shape[1]
    pref = (2.0 * math.pi / HBAR) / (float(N_points) * float(N_points))
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    n = min(count[0], w_in.shape[0])
    for i in range(cuda.grid(1), n, cuda.gridsize(1)):
        a = idx_in[0, i]
        b = idx_in[1, i]
        c = idx_in[2, i]
        d = idx_in[3, i]
        na = n_occ[a // B, a % B]
        nb = n_occ[b // B, b % B]
        nc = n_occ[c // B, c % B]
        nd = n_occ[d // B, d % B]
        R = pref * w_in[i] * ((na + 1.0) * (nb + 1.0) * nc * nd - na * nb * (nc + 1.0) * (nd + 1.0))
        s0 += R + R - R - R
        s1 += R * (eps_flat[a] + eps_flat[b] - eps_flat[c] - eps_flat[d])
        s2 += abs(R)
        if na > 0.0 and nb > 0.0 and nc > 0.0 and nd > 0.0:
            s3 += R * (math.log((na + 1.0) * (nb + 1.0) * nc * nd) - math.log(na * nb * (nc + 1.0) * (nd + 1.0)))
    sh[0, tid] = s0
    sh[1, tid] = s1
    sh[2, tid] = s2
    sh[3, tid] = s3
    cuda.syncthreads()
    step = FLUX_THREADS // 2
    while step > 0:
        if tid < step:
            for q in range(4):
                sh[q, tid] += sh[q, tid + step]
        cuda.syncthreads()
        step //= 2
    if tid == 0:
        for q in range(4):
            cuda.atomic.add(acc, q, sh[q, 0])


# ======================================================================================================= host side
def cubic_point_ops():
    """the 48 orthogonal signed-permutation matrices (O_h in cartesian axes)"""
    import itertools
    ops = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            for i in range(3):
                R[i, perm[i]] = signs[i]
            ops.append(R)
    return ops


class MagMag:
    """Tables on the device, symmetry reduction, RTA rates and the canonical event list."""

    def __init__(self, cd, lattice_constant, basis="bare", base_smearing=0.15, min_sigma=0.001, e_cut=0.2, gamma_idx=0,
                 vertex="onshell", w_min=1e-3, verbose=True,
                 allow_aperiodic=False, exact_excl=0.0):
        self.cd = cd
        self.basis = basis
        self.base = float(base_smearing)
        self.min_sigma = float(min_sigma)
        # diagnostic only (RTA rates, python/verify_magmag.py): drop events with |dE| < exact_excl meV. Separable dispersions
        # (simple-cubic NN) have exactly resonant lattice events (component swaps) that carry weight 1/sigma; default 0 = off
        self.exact_excl = float(exact_excl)
        self.e_cut = float(e_cut)
        self.N = int(cd.N)
        self.mesh = np.asarray(cd.mesh, dtype=np.int32)
        nsub = int(cd.n_mag_branches)
        if nsub > MAXS:
            raise SystemExit(f"--magmag: {nsub} magnetic sublattices > MAXS = {MAXS}")
        self.nsub = nsub
        if vertex == "onshell" and nsub > 1:
            print(" -> magmag: the on-shell vertex form is defined for one magnetic sublattice; using the bare HP vertex.")
            vertex = "bare"
        self.vertex = vertex
        # periodicity of the dispersion on the mesh: the theory folds k4 = k1 + k2 - k3 by G and uses J~(-q) = J~(q)*
        if cd.l_atoms == 1:
            bm = cd._bond_lattice_mismatch(cd.jij_interactions[:, 0:3], lattice_constant)
            if bm > 1e-3 and not allow_aperiodic:
                raise SystemExit(f"--magmag: the Jij bond vectors x lattice_constant deviate by up to {bm:.3f} (fractional) from lattice "
                                 f"vectors of the mesh cell, so e(k) is not periodic on the mesh (e(k + G) != e(k)) and umklapp / k -> -k "
                                 f"are inconsistent. Run with --snap_bonds (SpinPhony switches it on automatically with --magmag).")
        moments = cd.mag_moments[cd.mag_indices]
        self.S = float(np.abs(moments[0]) / 2.0)

        # ---- J~_nm(k) in the unit-cell gauge on the grid (k = 2 pi B^T q/mesh: any representative, R_j is a lattice vector)
        bi, bj, br, bJ = cd._mag_bonds(lattice_constant)
        tau, _ = cd.compute_mag_tau(lattice_constant)
        Rlat = br - (tau[bj] - tau[bi])                      # cartesian lattice vectors
        Bm = cd.reciprocal_lattice * 2.0 * np.pi             # rows: reciprocal vectors (1 / length of lattice_constant units)
        kc = (cd.q_grid / self.mesh) @ Bm
        ph = kc @ Rlat.T
        Jt = np.zeros((self.N, nsub, nsub), dtype=np.complex128)
        e = np.exp(1j * ph) * bJ
        for b in range(len(bJ)):
            Jt[:, bi[b], bj[b]] += e[:, b]
        self.Jt = Jt
        self.tau = tau

        # ---- modes: energies, gradients, amplitudes (unit-cell gauge), active mask
        kcart_vertex = cd.q_grid_cart                        # momentum at which the code's eigenvectors were computed
        gauge = np.exp(1j * kcart_vertex @ tau.T)            # (N, nsub): A_cell = exp(i k.tau_n) A_atomic
        if basis == "bare":
            self.eps = np.ascontiguousarray(cd.w_mag, dtype=np.float64)
            self.grad = np.ascontiguousarray(cd.grad_f_mag, dtype=np.float64)
            U, _inf = cd.compute_bare_magnon_U(kcart_vertex, cd.w_mag, 0.0, lattice_constant)
            self.A = np.ascontiguousarray(U * gauge[:, :, None])
            self.mag_weight = np.sum(np.abs(self.A) ** 2, axis=1)
            act = self.eps >= self.e_cut
        elif basis == "hybrid":
            nph = cd.phon_branches
            nb = nph + nsub
            self.eps = np.ascontiguousarray(cd.w_hyb, dtype=np.float64)
            self.grad = np.ascontiguousarray(cd.grad_f_hyb, dtype=np.float64)
            Aat = cd.Qmatrix[:, nph:nph + nsub, :nb]
            self.A = np.ascontiguousarray(Aat * gauge[:, :, None])
            self.mag_weight = np.sum(np.abs(self.A) ** 2, axis=1)
            act = (self.eps >= self.e_cut) & (self.mag_weight >= w_min)
        else:
            raise ValueError(basis)
        # adaptive width from CARTESIAN gradients times the grid spacing h = (V_BZ / N)^(1/3): invariant under the point group (the
        # code's per-fractional-axis form sum_a (g_a / mesh_a)^2 depends on the non-orthogonal cell and breaks the symmetry reduction)
        Bm_ = cd.reciprocal_lattice * 2.0 * np.pi
        self.h_k = float(abs(np.linalg.det(Bm_)) / self.N) ** (1.0 / 3.0)
        self.grad_frac = self.grad
        self.grad = np.ascontiguousarray((self.grad_frac @ np.linalg.inv(Bm_).T) * self.h_k)
        if self.eps.shape[1] > MAXB:
            raise SystemExit(f"--magmag: {self.eps.shape[1]} branches > MAXB = {MAXB}")
        act[gamma_idx, :] = False
        self.act = np.ascontiguousarray(act.astype(np.int8))
        self.B = self.eps.shape[1]

        # ---- consistency: the bare LSWT energies of the J~ table must reproduce w_mag (same S, K) ----
        J0 = Jt[int(gamma_idx)]
        if nsub == 1:
            e_chk = self.S * (J0[0, 0].real - Jt[:, 0, 0].real)
            K_shift = float(np.median(cd.w_mag[:, 0] - e_chk))
            dev = float(np.max(np.abs(cd.w_mag[:, 0] - e_chk - K_shift)))
        else:
            e_chk = np.zeros((self.N, nsub))
            sum0 = J0.sum(axis=1).real
            for k in range(self.N):
                Dm = self.S * (np.diag(sum0) - Jt[k])
                e_chk[k] = np.linalg.eigvalsh(Dm)
            K_shift = float(np.median(np.sort(cd.w_mag, axis=1) - e_chk))
            dev = float(np.max(np.abs(np.sort(cd.w_mag, axis=1) - e_chk - K_shift)))
        self.K_shift = K_shift
        if verbose:
            print(f" -> magmag [{basis} basis, vertex '{self.vertex}']: S = {self.S:.4f}, {nsub} magnetic sublattice(s), {self.B} branches; "
                  f"active modes {int(self.act.sum()):,} of {self.act.size:,} (e >= {self.e_cut} meV, Gamma excluded"
                  + (f", magnon weight >= {w_min}" if basis == "hybrid" else "") + ")")
            print(f"    J~ table vs w_mag: S (J~(0) - J~(k)) + {K_shift:.4f} meV reproduces the bare magnon energies to {dev:.2e} meV "
                  f"(2 S K = {K_shift:.4f} meV gap)")
            if dev > 1e-3:
                print("    WARNING: the J~ table does not reproduce the code's magnon energies - check the gauge / bond list.")
        self.d = dict(q_grid=cuda.to_device(np.ascontiguousarray(cd.q_grid.astype(np.int32))),
                      grid_map=cuda.to_device(np.ascontiguousarray(cd.grid_map.astype(np.int32))),
                      mesh=cuda.to_device(self.mesh),
                      eps=cuda.to_device(self.eps), act=cuda.to_device(self.act), grad=cuda.to_device(self.grad),
                      A=cuda.to_device(self.A), Jt=cuda.to_device(np.ascontiguousarray(Jt)))
        self.d_eps_flat = cuda.to_device(np.ascontiguousarray(self.eps.reshape(-1)))
        self.onshell = 1 if self.vertex == "onshell" else 0
        self.events = None

    # ------------------------------------------------------------------------------------------------ symmetry
    def symmetry_orbits(self, tol=1e-6):
        """grid point -> representative (smallest index of its orbit) under the cartesian O_h operations that map the grid onto
        itself and leave e(k) and J~(k) invariant (one magnetic sublattice only; otherwise identity)."""
        cd = self.cd
        rep = np.arange(self.N)
        if self.nsub != 1:
            return rep, 1
        Bm = cd.reciprocal_lattice * 2.0 * np.pi
        Binv = np.linalg.inv(Bm)
        g = cd.q_grid.astype(np.int64)
        mesh = self.mesh.astype(np.int64)
        scale_J = max(1e-12, float(np.abs(self.Jt).max()))
        ops = []
        for R in cubic_point_ops():
            M = Bm @ R.T @ Binv                                  # f' = f M  (row vectors)
            if np.max(np.abs(M - np.round(M))) > 1e-6:
                continue
            M = np.round(M).astype(np.int64)
            # g'_j = sum_i g_i M_ij mesh_j / mesh_i must be integer
            Mg = M * mesh[None, :] / mesh[:, None]
            if np.max(np.abs(Mg - np.round(Mg))) > 1e-9:
                continue
            Mg = np.round(Mg).astype(np.int64)
            gp = (g @ Mg) % mesh
            img = cd.grid_map[gp[:, 0], gp[:, 1], gp[:, 2]]
            if np.max(np.abs(self.eps[img] - self.eps)) > tol * max(1.0, np.abs(self.eps).max()):
                continue
            if np.max(np.abs(self.Jt[img] - self.Jt)) > tol * scale_J:
                continue
            ops.append(img)
        # orbits by iterated minimum (ops form a group: one pass suffices, iterate for safety)
        for _ in range(3):
            for img in ops:
                rep = np.minimum(rep, rep[img])
            rep = rep[rep]
        return rep, len(ops)

    # ------------------------------------------------------------------------------------------------ RTA rates (targets)
    def rates(self, n_occ, targets="ibz", t_chunk=None, verbose=True):
        """RTA rates gamma[k, branch] (ps^-1) of every grid mode for the occupations n_occ (N, B), e.g. n_BE(T).
        targets: 'ibz' (irreducible wedge, unfolded), 'all', or an int array of grid indices (rates returned for those only).
        Also returns the joint density of states per mode (sum of delta weights / N^2, 1/meV)."""
        if isinstance(targets, str):
            if targets == "ibz":
                rep, nops = self.symmetry_orbits()
                tlist = np.unique(rep)
                if verbose:
                    print(f"    magmag RTA: {nops} point operations leave the grid, e(k) and J~(k) invariant -> {len(tlist):,} "
                          f"irreducible of {self.N:,} k-points")
            elif targets == "all":
                rep = np.arange(self.N)
                tlist = rep
            else:
                raise ValueError(targets)
        else:
            tlist = np.asarray(targets, dtype=np.int64)
            rep = None
        tlist = tlist.astype(np.int32)
        d_n = cuda.to_device(np.ascontiguousarray(n_occ, dtype=np.float64))
        nT = len(tlist)
        gam = np.zeros((nT, self.B))
        jd = np.zeros((nT, self.B))
        thr = (1, 128)
        if t_chunk is None:
            t_chunk = max(1, int(2e7 // self.N))        # ~2e7 threads per launch (watchdog / progress)
        for t0 in range(0, nT, t_chunk):
            t1 = min(nT, t0 + t_chunk)
            d_t = cuda.to_device(tlist[t0:t1])
            d_g = cuda.to_device(np.zeros((t1 - t0, self.B)))
            d_j = cuda.to_device(np.zeros((t1 - t0, self.B)))
            blocks = (math.ceil((t1 - t0) / thr[0]), math.ceil(self.N / thr[1]))
            mm_rates_targets[blocks, thr](d_t, self.d["q_grid"], self.d["grid_map"], self.d["mesh"], self.d["eps"], self.d["act"],
                                          self.d["grad"], self.d["A"], self.d["Jt"], self.nsub, self.onshell, self.base,
                                          self.min_sigma, self.exact_excl, d_n, d_g, d_j)
            cuda.synchronize()
            gam[t0:t1] = d_g.copy_to_host()
            jd[t0:t1] = d_j.copy_to_host()
            if verbose and nT > t_chunk:
                print(f"      targets {t1:,}/{nT:,}", flush=True)
        if rep is None:
            return gam, jd
        full = np.zeros((self.N, self.B))
        fj = np.zeros((self.N, self.B))
        pos = {int(k): i for i, k in enumerate(tlist)}
        idx = np.array([pos[int(r)] for r in rep])
        full[:] = gam[idx]
        fj[:] = jd[idx]
        return full, fj

    # ------------------------------------------------------------------------------------------------ event list
    def scan_events(self, buffer_gb=40.0, verbose=True):
        thr = (16, 16)
        blocks = (math.ceil(self.N / thr[0]), math.ceil(self.N / thr[1]))
        d_cnt = cuda.to_device(np.zeros(1, dtype=np.int64))
        dummy_i = cuda.device_array((4, 1), dtype=np.int32)
        dummy_w = cuda.device_array(1, dtype=np.float64)
        args = (self.d["q_grid"], self.d["grid_map"], self.d["mesh"], self.d["eps"], self.d["act"], self.d["grad"], self.d["A"],
                self.d["Jt"], self.nsub, self.onshell, self.base, self.min_sigma)
        mm_scan_events[blocks, thr](*args, 0, dummy_i, dummy_w, d_cnt)
        cuda.synchronize()
        n_up = int(d_cnt.copy_to_host()[0])
        need = n_up * EV_BYTES / 1e9
        if verbose:
            print(f" -> magmag events: {n_up:,} energy-resonant canonical events (upper bound), {need:.2f} GB", flush=True)
        if need > buffer_gb:
            raise SystemExit(f"--magmag: the four-magnon event list needs {need:.1f} GB > --magmag_buffer_gb {buffer_gb}; use a smaller mesh "
                             f"for the dynamics (the RTA rates need no event list) or raise the limit.")
        n_alloc = max(1, n_up)
        d_idx = cuda.device_array((4, n_alloc), dtype=np.int32)
        d_w = cuda.device_array(n_alloc, dtype=np.float64)
        d_cnt = cuda.to_device(np.zeros(1, dtype=np.int64))
        mm_scan_events[blocks, thr](*args, 1, d_idx, d_w, d_cnt)
        cuda.synchronize()
        n = int(d_cnt.copy_to_host()[0])
        if n > n_alloc:
            raise SystemExit(f"--magmag: event overflow {n} > {n_alloc} (count and store passes disagree) - bug")
        self.events = (d_idx[:, :max(n, 1)], d_w[:max(n, 1)], d_cnt, n)
        if verbose:
            print(f"    stored {n:,} events with a non-zero vertex", flush=True)
        return self.events

    def time_step(self, d_n, d_dn_flat, threads=256, legacy=False):
        """adds the four-magnon collision integral dn/dt to d_dn_flat (flat index q * B + band)"""
        d_idx, d_w, d_cnt, n = self.events
        if n <= 0:
            return
        if legacy:
            mm_time_step[math.ceil(n / threads), threads](d_idx, d_w, d_cnt, d_n, d_dn_flat, self.N)
            return
        if not hasattr(self, "_ts_blocks"):
            try:
                sms = cuda.get_current_device().MULTIPROCESSOR_COUNT
            except AttributeError:                                            # CUDA simulator
                sms = 2
            self._ts_blocks = int(min(math.ceil(n / threads), 8 * sms))
        M = self.N * self.B
        for lo in range(0, M, SH_CHUNK):
            mm_time_step_shared[self._ts_blocks, threads](d_idx, d_w, d_cnt, d_n, d_dn_flat, self.N, lo, min(M, lo + SH_CHUNK))

    def gamma_events(self, n_occ, threads=256):
        d_idx, d_w, d_cnt, n = self.events
        d_n = cuda.to_device(np.ascontiguousarray(n_occ, dtype=np.float64))
        d_g = cuda.to_device(np.zeros(self.N * self.B))
        if n > 0:
            mm_gamma_events[math.ceil(n / threads), threads](d_idx, d_w, d_cnt, d_n, d_g, self.N)
            cuda.synchronize()
        return d_g.copy_to_host().reshape(self.N, self.B)

    def flux(self, d_n, threads=256):
        """dN/dt (0 to rounding), dE/dt (broadening), sum |R|, entropy production; per unit cell (divided by N)"""
        d_idx, d_w, d_cnt, n = self.events
        d_acc = cuda.to_device(np.zeros(4))
        if n > 0:
            try:
                sms = cuda.get_current_device().MULTIPROCESSOR_COUNT
            except AttributeError:                                            # CUDA simulator
                sms = 2
            mm_flux[int(min(math.ceil(n / FLUX_THREADS), 8 * sms)), FLUX_THREADS](d_idx, d_w, d_cnt, d_n, self.d_eps_flat, d_acc, self.N)
            cuda.synchronize()
        return d_acc.copy_to_host() / self.N

    def startup_checks(self, T, gamma_targets=None, threads=256, label=""):
        """(i) RTA rates of the event list vs the target kernel; (ii) stationarity of n_BE(T, mu) for mu = 0 and mu < 0;
        (iii) number conservation; returns gamma_max for the time-step check."""
        n_eq = bose(self.eps, T)
        n_eq[self.act == 0] = 0.0
        g_ev = self.gamma_events(n_eq)
        print(f" magmag start-up checks{label} (T = {T} K):")
        if gamma_targets is not None:
            ok = (self.act == 1) & (np.abs(gamma_targets) > 1e-12)
            if ok.any():
                r = g_ev[ok] / gamma_targets[ok]
                print(f"   (i)  RTA rates, event list / target kernel: median {np.median(r):.12f}, min {r.min():.12f}, max {r.max():.12f} "
                      f"(1 to rounding: same events, same weights)")
        for mu in (0.0, -0.3 * KB * T):
            n_mu = bose(self.eps, T, mu)
            n_mu[self.act == 0] = 0.0
            d_n = cuda.to_device(n_mu)
            d_dn = cuda.to_device(np.zeros(self.N * self.B))
            self.time_step(d_n, d_dn, threads)
            cuda.synchronize()
            dn = d_dn.copy_to_host().reshape(self.N, self.B)
            fl = self.flux(d_n, threads)
            scale = float(np.sum(g_ev * n_eq * (n_eq + 1.0)))           # typical single-mode relaxation flux
            print(f"   (ii) n_BE(T, mu = {mu:+.3f} meV): sum|dn/dt| / sum gamma n(n+1) = {np.abs(dn).sum() / max(scale, 1e-300):.3e} "
                  f"(-> 0 with sigma; exact delta: 0);  dN/dt = {dn.sum():+.3e} /ps (rounding), dE/dt = {fl[1]:+.3e} meV/ps/cell "
                  f"(broadening), entropy production {fl[3]:+.3e} /ps/cell")
        gmax = float(np.max(g_ev)) if g_ev.size else 0.0
        return gmax, g_ev


def bose(eps, T, mu=0.0):
    out = np.zeros_like(eps, dtype=np.float64)
    if T <= 0:
        return out
    x = (eps - mu) / (KB * T)
    m = (eps > 0) & (x > 1e-12) & (x < 700)
    out[m] = 1.0 / np.expm1(x[m])
    return out


# ======================================================================================================= CPU reference
def reference_rates_cpu(mm, n_occ, targets, onshell=None):
    """Brute-force numpy reference of mm_rates_targets for small grids (tests): same exclusions, sigma and vertex."""
    cd = mm.cd
    N, B = mm.N, mm.B
    mesh = mm.mesh
    g = cd.q_grid
    onshell = mm.onshell if onshell is None else onshell

    def kid(v):
        v = v % mesh
        return cd.grid_map[v[..., 0], v[..., 1], v[..., 2]]

    def vt(D, cD, S_, Q, p, q, r, s):
        t = 0j
        for n in range(mm.nsub):
            for m in range(mm.nsub):
                JD = mm.Jt[D, n, m].conjugate() if cD else mm.Jt[D, n, m]
                t += -0.5 * JD * np.conj(mm.A[p[0], n, p[1]]) * np.conj(mm.A[q[0], m, q[1]]) * mm.A[r[0], n, r[1]] * mm.A[s[0], m, s[1]]
                t += 0.25 * mm.Jt[S_, n, m] * np.conj(mm.A[p[0], n, p[1]]) * np.conj(mm.A[q[0], n, q[1]]) * mm.A[r[0], n, r[1]] * mm.A[s[0], m, s[1]]
                t += 0.25 * mm.Jt[Q, n, m].conjugate() * np.conj(mm.A[p[0], n, p[1]]) * np.conj(mm.A[q[0], m, q[1]]) * mm.A[r[0], n, r[1]] * mm.A[s[0], n, s[1]]
        return t

    def v2(m1, m2, m3, m4, d13, d23):
        (i1, b1), (i2, b2), (i3, b3), (i4, b4) = m1, m2, m3, m4
        if onshell and mm.nsub == 1:
            J = lambda i: mm.Jt[i, 0, 0].real
            D = 2 * J(d13) + 2 * J(d23)
            WA = 2 * (J(i3) + J(i4)) - D
            WB = 2 * (J(i1) + J(i2)) - D
            amp = abs(mm.A[i1, 0, b1] * mm.A[i2, 0, b2] * mm.A[i3, 0, b3] * mm.A[i4, 0, b4])
            return amp ** 2 * abs(WA * WB) / 4
        v = vt(d13, False, i4, i2, m1, m2, m3, m4) + vt(d23, False, i4, i1, m2, m1, m3, m4) \
            + vt(d23, True, i3, i2, m1, m2, m4, m3) + vt(d13, True, i3, i1, m2, m1, m4, m3)
        return abs(v) ** 2

    out = np.zeros((len(targets), B))
    for t, i1 in enumerate(targets):
        for i3 in range(N):
            d13 = kid(g[i1] - g[i3])
            for i2 in range(N):
                i4 = kid(g[i1] + g[i2] - g[i3])
                d23 = kid(g[i2] - g[i3])
                for b1 in range(B):
                    if not mm.act[i1, b1]:
                        continue
                    for b2 in range(B):
                        if not mm.act[i2, b2] or (i2, b2) == (i1, b1):
                            continue
                        for b3 in range(B):
                            if not mm.act[i3, b3] or (i3, b3) in ((i1, b1), (i2, b2)):
                                continue
                            for b4 in range(B):
                                if not mm.act[i4, b4] or (i4, b4) in ((i1, b1), (i2, b2), (i3, b3)):
                                    continue
                                dE = mm.eps[i1, b1] + mm.eps[i2, b2] - mm.eps[i3, b3] - mm.eps[i4, b4]
                                gs = [mm.grad[i, b] for i, b in ((i1, b1), (i2, b2), (i3, b3), (i4, b4))]
                                var = 0.0
                                for al in range(3):
                                    s = sum((gs[j][al] - gs[l][al]) ** 2 for j in range(4) for l in range(j + 1, 4)) / 3.0
                                    var += s
                                sig = max(mm.base * math.sqrt(var / 12.0), mm.min_sigma)
                                if abs(dE) >= 2 * sig:
                                    continue
                                w = v2((i1, b1), (i2, b2), (i3, b3), (i4, b4), d13, d23) * GAUSS_NORM / sig * math.exp(-0.5 * dE * dE / sig ** 2)
                                n2, n3, n4 = n_occ[i2, b2], n_occ[i3, b3], n_occ[i4, b4]
                                out[t, b1] += w * (n2 * (n3 + n4 + 1) - n3 * n4)
    return out * (math.pi / HBAR) / N ** 2
