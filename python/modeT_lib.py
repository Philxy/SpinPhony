"""
Helpers for the mode-resolved temperatures of the bare dynamics (occupation_snapshots_bare.npz): snapshots at exact times, mode temperatures
T = E / (k_B ln(1 + 1/n)) (effective temperature for mu = 0), and the smooth interpolation of the magnon band and its temperature on the
Gamma-H-N-Gamma-P-H path of the cubic bcc zone. Used by python/plot_dynamics_triple.py (same algorithms as python/plot_mode_temperatures.py).
"""
import os
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import map_coordinates, gaussian_filter1d

KB = 0.08617333262


def load(run):
    z = np.load(os.path.join(run, "occupation_snapshots_bare.npz"))
    return {k: z[k] for k in z.files}


def mode_T(E, n):
    with np.errstate(divide="ignore", invalid="ignore"):
        T = E / (KB * np.log1p(1.0 / n))
    T[(n <= 0) | ~np.isfinite(T)] = np.nan
    return T


def resample(z, times):
    """occupations at exactly the requested times (monotone cubic interpolation of ln n between the log-spaced snapshots)"""
    ts = z["time_ps"]
    want = np.array(sorted(set(float(min(max(t, ts.min()), ts.max())) for t in times)))
    new = dict(z)
    for key in ("n_mag", "n_phon"):
        arr = z[key].astype(np.float64)
        f = PchipInterpolator(ts, np.log(np.maximum(arr, 1e-30)), axis=0)
        res = np.exp(f(want))
        res[:, (arr.max(axis=0) <= 0)] = 0.0
        for k, t in enumerate(want):
            j = int(np.argmin(np.abs(ts - t)))
            if abs(ts[j] - t) < 1e-9:
                res[k] = arr[j]
        new[key] = res.astype(np.float32)
    new["time_ps"] = want
    return new


def pick(z, times):
    t = z["time_ps"]
    out = []
    for x in times:
        i = int(np.argmin(np.abs(t - x)))
        if i not in out:
            out.append(i)
    return out


def magnon_T(z, i, ecut=0.2):
    """mode temperatures of all magnon modes at snapshot i (NaN for Gamma and modes below ecut) and the keep mask"""
    Em = z["w_mag"][:, 0]
    gi = int(z["gamma_idx"])
    keep = (Em > ecut) & (np.arange(len(Em)) != gi)
    T = mode_T(Em, z["n_mag"][i][:, 0].astype(float))
    T[~keep] = np.nan
    return T, keep


class BandPath:
    """dense Gamma-H-N-Gamma-P-H path: cubic interpolation of E and (smoothed, linear) interpolation of 1/T from the periodic grid"""

    def __init__(self, z, npath=160, ecut=0.2):
        self.mesh = z["mesh"].astype(float)
        self.gi = int(z["gamma_idx"])
        self.qgrid = z["q_grid"].astype(int)
        B = z["reciprocal_lattice"]
        V = abs(np.linalg.det(np.linalg.inv(B).T))
        alen = (2.0 * V) ** (1.0 / 3.0)
        Ainv = np.linalg.inv(B)
        G0, H_, N_, P_ = np.zeros(3), np.array([1.0, 0, 0]), np.array([0.5, 0.5, 0]), np.array([0.5, 0.5, 0.5])
        path = [("$\\Gamma$", G0, "H", H_), ("H", H_, "N", N_), ("N", N_, "$\\Gamma$", G0), ("$\\Gamma$", G0, "P", P_), ("P", P_, "H", H_)]
        self.xs_l, frac_l, self.ticks, x0 = [], [], [(0.0, "$\\Gamma$")], 0.0
        for na, A_, nb, B_ in path:
            seg = np.linalg.norm(B_ - A_)
            t = np.linspace(0.0, 1.0, npath)
            frac_l.append(((A_[None] + t[:, None] * (B_ - A_)[None]) / alen) @ Ainv)
            self.xs_l.append(x0 + t * seg)
            x0 += seg
            self.ticks.append((x0, nb))
        self.x0 = x0
        self.xs = np.concatenate(self.xs_l)
        self.coords = (np.concatenate(frac_l) * self.mesh[None]).T

    def _cube(self, v):
        cube = np.zeros(tuple(self.mesh.astype(int)))
        cube[self.qgrid[:, 0], self.qgrid[:, 1], self.qgrid[:, 2]] = v
        return cube

    def _fill_gamma(self, v):
        v = v.copy()
        g = self.qgrid[self.gi]
        nb = []
        for ax_ in range(3):
            for sgn in (1, -1):
                c = g.copy(); c[ax_] = (c[ax_] + sgn) % int(self.mesh[ax_])
                nb.append(v[np.where((self.qgrid == c).all(1))[0][0]])
        v[self.gi] = np.nanmean(nb)
        return v

    def on_path(self, v, order=3):
        return map_coordinates(self._cube(v), self.coords, order=order, mode="grid-wrap")

    def energy(self, E):
        return self.on_path(E, order=3)

    def temperature(self, Tgrid, order=1, smooth=0.07):
        inv = self.on_path(self._fill_gamma(1.0 / Tgrid), order=order)
        if smooth > 0:
            out = np.empty_like(inv)
            lo = 0
            for xs_seg in self.xs_l:
                hi = lo + len(xs_seg)
                seg_len = xs_seg[-1] - xs_seg[0]
                out[lo:hi] = gaussian_filter1d(inv[lo:hi], smooth / seg_len * (len(xs_seg) - 1), mode="nearest")
                lo = hi
            inv = out
        T = 1.0 / np.maximum(inv, 1e-9)
        ok = np.isfinite(Tgrid)
        return np.clip(T, Tgrid[ok].min(), Tgrid[ok].max())


def phonon_T(z, i, ecut=0.2):
    """energies and mode temperatures of all phonon modes (all branches, flattened) at snapshot i; Gamma and modes below ecut dropped"""
    Ep = z["w_phon"]
    gi = int(z["gamma_idx"])
    keep = (Ep > ecut) & (np.arange(Ep.shape[0]) != gi)[:, None]
    T = np.stack([mode_T(Ep[:, b], z["n_phon"][i][:, b].astype(float)) for b in range(Ep.shape[1])], 1)
    ok = keep & np.isfinite(T)
    return Ep[ok], T[ok]
