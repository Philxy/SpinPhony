"""
Exact energy conservation of the broadened collision integrals of the bare dynamics (SpinPhony.py --conserve_energy).

Why: with a Gaussian of width sigma in place of delta(E_in - E_out), events with an energy mismatch Delta != 0 contribute R * Delta to
dE_tot/dt. For a near-thermal state the occupation factor of an event is ~ (exp(beta Delta) - 1), i.e. R and Delta have the same sign,
so sum R Delta > 0: the total energy grows steadily (~ beta <Delta^2> ~ sigma^2), also in equilibrium. The explicit Euler step is not
involved (it conserves every linear invariant of the right-hand side exactly).

What: for every scattering process separately, the time derivative dn/dt computed from the events is replaced by its projection onto
the energy-conserving subspace (and, where the process conserves it, the magnon-number-conserving subspace) in the metric of the
entropy Hessian, 1/w_i with w_i = n_i (n_i + 1):

    minimise  sum_i (delta_i)^2 / w_i   subject to  sum_i eps_i (dn_i + delta_i) = 0  [and  sum_mag delta_i = 0]
    =>        delta_i = (lambda_E eps_i + lambda_N[magnons]) n_i (n_i + 1)

The correction is an infinitesimal change of a common temperature (lambda_E) and of the magnon chemical potential (lambda_N), the
discrete analogue of the conservative projection of Gamba & Tharkabhushanam (J. Comput. Phys. 228, 2012 (2009)). Its size is the
energy error of the broadened integral and vanishes with sigma -> 0, N_k -> infinity; it is logged (energy_projection.csv) as the
diagnostic of the discretisation error. The physical number change of the relativistic channels is kept (the correction itself does
not change N_mag).

Groups (each conserves its own energy):
  "mp"   magnon-phonon, conserving + relativistic   magnons and phonons, one lambda_E, lambda_N on the magnons (sum delta_mag = 0)
  "pp"   three-phonon                               phonons only, lambda_E
  "mm"   four-magnon                                magnons only, lambda_E and lambda_N
Modes below e_min (excluded from scattering) and the Gamma point (n = 0) get no correction.
"""
import math

import numpy as np
from numba import cuda, float64

RED_THREADS = 256


@cuda.jit
def cons_sums(n, eps, dn, emin, out, row):
    """out[row] += (sum eps dn, sum w eps^2, sum w eps, sum w, sum dn) over the modes with eps >= emin, w = n (n + 1)"""
    sh = cuda.shared.array((5, RED_THREADS), float64)
    tid = cuda.threadIdx.x
    B = n.shape[1]
    M = dn.shape[0]
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    s4 = 0.0
    for i in range(cuda.grid(1), M, cuda.gridsize(1)):
        e = eps[i // B, i % B]
        d = dn[i]
        s0 += e * d
        s4 += d
        if e >= emin:
            nn = n[i // B, i % B]
            w = nn * (nn + 1.0)
            s1 += w * e * e
            s2 += w * e
            s3 += w
    sh[0, tid] = s0
    sh[1, tid] = s1
    sh[2, tid] = s2
    sh[3, tid] = s3
    sh[4, tid] = s4
    cuda.syncthreads()
    step = RED_THREADS // 2
    while step > 0:
        if tid < step:
            for q in range(5):
                sh[q, tid] += sh[q, tid + step]
        cuda.syncthreads()
        step //= 2
    if tid == 0:
        for q in range(5):
            cuda.atomic.add(out, (row, q), sh[q, 0])


@cuda.jit
def cons_apply(n, eps, dn, emin, lam_e, lam_n, dst, add):
    """dn_i += (lam_e eps_i + lam_n) n_i (n_i + 1) (eps_i >= emin); add == 1: dst += dn, dn = 0 (side buffer of a process)"""
    i = cuda.grid(1)
    if i >= dn.shape[0]:
        return
    B = n.shape[1]
    e = eps[i // B, i % B]
    v = dn[i]
    if e >= emin:
        nn = n[i // B, i % B]
        v += (lam_e * e + lam_n) * nn * (nn + 1.0)
    if add == 1:
        dst[i] += v
        dn[i] = 0.0
    else:
        dn[i] = v


class EnergyProjector:
    """per-step exact energy conservation of the bare dynamics (see the module docstring)"""

    def __init__(self, d_eps_mag, d_eps_phon, n_mag_modes, n_phon_modes, N_points, emin, has_pp, has_mm, threads=256):
        self.em, self.ep = d_eps_mag, d_eps_phon
        self.Mm, self.Mp = int(n_mag_modes), int(n_phon_modes)
        self.N = N_points
        self.emin = float(emin)
        self.t = threads
        try:
            sms = cuda.get_current_device().MULTIPROCESSOR_COUNT
        except AttributeError:                                                # CUDA simulator
            sms = 2
        self.red_blocks = lambda M: int(max(1, min(math.ceil(M / RED_THREADS), 4 * sms)))
        self.d_out = cuda.device_array((4, 5), dtype=np.float64)
        self.d_dn_pp = cuda.to_device(np.zeros(self.Mp)) if has_pp else None
        self.d_dn_mm = cuda.to_device(np.zeros(self.Mm)) if has_mm else None
        self.last = None                                                      # raw dE/dt per process (meV/ps per cell) and the m->p power

    def _solve2(self, a11, a12, a22, r1, r2):
        det = a11 * a22 - a12 * a12
        if not np.isfinite(det) or abs(det) <= 1e-300 * max(1.0, abs(a11 * a22)):
            return (r1 / a11 if a11 > 0 else 0.0), 0.0
        return (r1 * a22 - a12 * r2) / det, (a11 * r2 - a12 * r1) / det

    def apply(self, d_n_mag, d_n_phon, d_dn_mag, d_dn_phon):
        """call after all collision kernels wrote their dn/dt (mp into d_dn_mag/d_dn_phon, three-phonon into self.d_dn_pp,
        four-magnon into self.d_dn_mm) and before the Euler update; leaves the projected total in d_dn_mag/d_dn_phon"""
        self.d_out[:] = 0.0
        bm, bp = self.red_blocks(self.Mm), self.red_blocks(self.Mp)
        cons_sums[bm, RED_THREADS](d_n_mag, self.em, d_dn_mag, self.emin, self.d_out, 0)
        cons_sums[bp, RED_THREADS](d_n_phon, self.ep, d_dn_phon, self.emin, self.d_out, 1)
        if self.d_dn_pp is not None:
            cons_sums[bp, RED_THREADS](d_n_phon, self.ep, self.d_dn_pp, self.emin, self.d_out, 2)
        if self.d_dn_mm is not None:
            cons_sums[bm, RED_THREADS](d_n_mag, self.em, self.d_dn_mm, self.emin, self.d_out, 3)
        o = self.d_out.copy_to_host()
        # mp: one lambda_E for magnons and phonons, lambda_N on the magnons with sum delta_mag = 0
        S = o[0, 0] + o[1, 0]
        le_mp, ln_mp = self._solve2(o[0, 1] + o[1, 1], o[0, 2], o[0, 3], -S, 0.0)
        le_pp = -o[2, 0] / o[2, 1] if (self.d_dn_pp is not None and o[2, 1] > 0) else 0.0
        le_mm, ln_mm = self._solve2(o[3, 1], o[3, 2], o[3, 3], -o[3, 0], 0.0) if self.d_dn_mm is not None else (0.0, 0.0)
        gm, gp = math.ceil(self.Mm / self.t), math.ceil(self.Mp / self.t)
        cons_apply[gm, self.t](d_n_mag, self.em, d_dn_mag, self.emin, le_mp, ln_mp, d_dn_mag, 0)
        cons_apply[gp, self.t](d_n_phon, self.ep, d_dn_phon, self.emin, le_mp, 0.0, d_dn_phon, 0)
        if self.d_dn_pp is not None:
            cons_apply[gp, self.t](d_n_phon, self.ep, self.d_dn_pp, self.emin, le_pp, 0.0, d_dn_phon, 1)
        if self.d_dn_mm is not None:
            cons_apply[gm, self.t](d_n_mag, self.em, self.d_dn_mm, self.emin, le_mm, ln_mm, d_dn_mag, 1)
        N = float(self.N)
        self.last = (S / N, o[2, 0] / N, o[3, 0] / N, o[0, 0] / N, o[0, 4] / N)  # raw dE/dt: mp, pp, mm; dE_mag/dt by mp; dN_mag/dt by mp

    def verify(self, d_n_mag, d_n_phon, d_dn_mag, d_dn_phon):
        """sum eps dn and sum dn of the projected total (diagnostic, per cell)"""
        self.d_out[:] = 0.0
        cons_sums[self.red_blocks(self.Mm), RED_THREADS](d_n_mag, self.em, d_dn_mag, self.emin, self.d_out, 0)
        cons_sums[self.red_blocks(self.Mp), RED_THREADS](d_n_phon, self.ep, d_dn_phon, self.emin, self.d_out, 1)
        o = self.d_out.copy_to_host()
        return (o[0, 0] + o[1, 0]) / self.N, o[0, 4] / self.N
