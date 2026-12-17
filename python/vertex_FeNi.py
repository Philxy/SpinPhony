"""
Number-conserving magnon-phonon vertex |V^{+-}|^2 of bcc Fe and fcc Ni, recomputed in numpy from the SpinPhony kernel formula
(calc_vertex_V_path_c, one magnetic atom):
    V(kp, q, lam) = sum_mu sqrt(hbar^2 / 2 M w_lam(q)) e_mu(q, lam) [ W_dyn - W_stat ],
    W_dyn  = ( J~xx + J~yy - i J~xy + i J~yx )(p = kp - q, q) / S,      W_stat = (2/S) J~zz(0, q),
    J~ab(p, q) = sum_entries J^{ab,mu} exp(i p.r_ij + i q.r_ik)     (SLC file values / 0.529177 -> meV/A, r x lattice constant)
Channels exactly as phase_1_scan_path (non-legacy): a magnon Q on the 40^3 grid scatters into grid magnon k by
    emission    Q -> k + ph(Q-k):  dE = e_Q - e_k - w(Q-k),  bracket 1 + n_ph + n_k
    absorption  Q + ph(k-Q) -> k:  dE = e_Q - e_k + w(k-Q),  bracket n_ph - n_k,          vertex V(kp = Q, q = Q - k) in both,
adaptive Gaussian (s = 0.2, cut 2 sigma, 0.4179/sigma), gamma = (2 pi / hbar N) sum |V|^2 delta bracket.
Decomposition per magnon:  gamma = (2 pi / hbar N) <|V|^2>_shell * Phi,   Phi = sum delta * bracket (thermal phase space),
<|V|^2>_shell = sum |V|^2 delta bracket / Phi  (on-shell, occupation-weighted mean squared vertex).
Also the BZ mean <|V|^2>_BZ over random (Q, k, lam) without energy conservation.
Inputs: the production 300 K runs (magnon/phonon energies from their path_lifetimes.csv: the same grid), SLC files and meshes of the runs.
    python3 python/vertex_FeNi.py [--nQ 40] [--ni_mesh <cluster copy of combined_40x40x40_fccNi.h5 (moment 0.6)>]
"""
import argparse, os, re, sys
import h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

HBAR, DALTON, BOHR, KB = 0.6582119569, 0.10364269, 0.529177210903, 0.08617333262
MAT = {"bccFe": dict(run="Outputs/convergence_rel/conv_remag_Fe_20261208/bccFe_N40_s0.2", mesh="Inputs/bccFe/grid_40x40x40.h5", a=2.8665, S=1.1,
                     slc=[f"Outputs/paper_JXC/vertex_inputs/Fe_full_tensor_ij-uk_{c}_displacement.csv" for c in "xyz"]),
       "fccNi": dict(run="Outputs/convergence_rel/Tscan_rel_JXC_20261207/fccNi_JXC_N40_s0.2_T300K", mesh=None, a=3.524, S=0.3,
                     slc=[f"Inputs/fccNi/Ni_JXC_SLC_{c}.csv" for c in "xyz"])}
COL = {"bccFe": "#1D4E89", "fccNi": "#C85A32"}; LAB = {"bccFe": "Fe", "fccNi": "Ni"}
T, SMEAR, EMIN, OUT = 300.0, 0.2, 0.2, "Outputs/paper_JXC"


def bose(E):
    return 1.0 / np.expm1(np.maximum(E, 1e-9) / (KB * T))


class Mat:
    def __init__(self, name, ni_mesh):
        c = MAT[name]; self.name, self.S = name, c["S"]
        mesh = c["mesh"] or ni_mesh
        with h5py.File(mesh) as f:
            D, qf, B, self.M = f["dynamical_matrices"][:], f["q_positions"][:], f["reciprocal_lattice"][:], float(f["atom_masses"][0])
            mom = float(f["mag_moments"][0])
        assert abs(mom / 2 - self.S) < 1e-6, f"{mesh}: moment {mom} -> S = {mom / 2}, expected {self.S}"
        self.N = 40; self.nq = len(qf)
        g = np.round(qf * self.N).astype(int) % self.N; self.grid = g
        self.map = np.empty((self.N,) * 3, int); self.map[g[:, 0], g[:, 1], g[:, 2]] = np.arange(self.nq)
        fc = g / self.N; fc = fc - np.round(fc); self.qc = fc @ (B * 2 * np.pi)          # centred Cartesian grid (A^-1), as q_grid_cart
        ev, vec = np.linalg.eigh(D)
        self.w = np.sign(ev) * np.sqrt(np.abs(ev)) * 4.135667696 * 15.633302               # meV, as SpinPhony
        self.e = np.transpose(vec, (0, 2, 1))                                              # [q, branch, mu]
        r = pd.read_csv(os.path.join(c["run"], "path_lifetimes.csv"), comment="#", usecols=["q_idx", "qx", "qy", "qz", "particle", "branch", "energy_meV", "gamma_exch_ps-1"])
        mg = r[r.particle == "magnon"].sort_values("q_idx"); ph = r[r.particle == "phonon"].sort_values(["q_idx", "branch"])
        gi = np.round(mg[["qx", "qy", "qz"]].to_numpy() * self.N).astype(int) % self.N
        idx = self.map[gi[:, 0], gi[:, 1], gi[:, 2]]
        self.eps = np.empty(self.nq); self.eps[idx] = mg.energy_meV.to_numpy(); self.gam = np.empty(self.nq); self.gam[idx] = mg["gamma_exch_ps-1"].to_numpy()
        wcsv = np.empty((self.nq, 3)); wcsv[idx] = ph.energy_meV.to_numpy().reshape(-1, 3)
        print(f"{name}: phonon energies vs run csv: max |dw| = {np.abs(np.sort(self.w, 1) - np.sort(wcsv, 1)).max():.2e} meV")
        def grad(E):
            out = []
            for ax in range(3):
                s = np.zeros(3, int); s[ax] = 1
                out.append((E[self.map[tuple(((g + s) % self.N).T)]] - E[self.map[tuple(((g - s) % self.N).T)]]) / 2.0)   # energy per grid step
            return np.stack(out, -1)
        self.gm, self.gp = grad(self.eps), grad(self.w)
        rows = []
        for mu, f in enumerate(c["slc"]):
            d = pd.read_csv(f); J = d[[f"J_{a}{b}" for a in "xyz" for b in "xyz"]].to_numpy().reshape(-1, 3, 3) / BOHR
            rows.append(dict(mu=np.full(len(d), mu), rij=d[["x_ij", "y_ij", "z_ij"]].to_numpy() * c["a"], rik=d[["x_ik", "y_ik", "z_ik"]].to_numpy() * c["a"],
                             cd=J[:, 0, 0] + J[:, 1, 1] - 1j * J[:, 0, 1] + 1j * J[:, 1, 0], cz=J[:, 2, 2]))
        self.slc = rows

    def vertex(self, kp, q, qidx, lam):
        """|V|^2 for arrays kp (n,3), q (n,3) Cartesian, phonon grid index qidx (n,), branch lam (n,)"""
        p = kp - q; amp = np.sqrt(HBAR ** 2 / (2 * self.M * DALTON * np.maximum(self.w[qidx, lam], 1e-3)))
        V = np.zeros(len(kp), complex)
        for s in self.slc:
            W = np.zeros(len(kp), complex)
            for c0 in range(0, len(s["cd"]), 20000):
                sl = slice(c0, c0 + 20000)
                ph = np.exp(1j * (p @ s["rij"][sl].T + q @ s["rik"][sl].T)); pq = np.exp(1j * (q @ s["rik"][sl].T))
                W += ph @ s["cd"][sl] / self.S - (2.0 / self.S) * (pq @ s["cz"][sl])
            V += amp * self.e[qidx, lam, s["mu"][0]] * W
        V[self.w[qidx, lam] < 0.1] = 0.0
        return np.abs(V) ** 2

    def channels(self, Q):
        """on-shell channels of grid magnon Q: arrays k, phonon index, lam, delta weight, bracket"""
        gQ, out = self.grid[Q], []
        for sgn, name in ((+1, "em"), (-1, "abs")):
            gph = (sgn * (gQ - self.grid)) % self.N; iph = self.map[gph[:, 0], gph[:, 1], gph[:, 2]]          # em: Q-k, abs: k-Q
            for lam in range(3):
                w = self.w[iph, lam]; dE = self.eps[Q] - self.eps - sgn * w
                sig = np.maximum(SMEAR * np.sqrt((((-self.gm + self.gp[iph, lam]) ** 2).sum(1)) / 12.0), 1e-5)
                m = (np.abs(dE) < 2 * sig) & (self.eps >= EMIN) & (w >= EMIN) & (self.eps[Q] >= EMIN)
                k = np.nonzero(m)[0]
                br = (1 + bose(w[k]) + bose(self.eps[k])) if sgn > 0 else (bose(w[k]) - bose(self.eps[k]))
                out.append(pd.DataFrame(dict(k=k, iph=iph[k], lam=lam, delta=0.4179 / sig[k] * np.exp(-0.5 * (dE[k] / sig[k]) ** 2), br=br)))
        return pd.concat(out, ignore_index=True)

    def rate(self, Q):
        ch = self.channels(Q)
        if len(ch) == 0:
            return dict(Q=Q, E=self.eps[Q], gamma=0.0, gamma_code=self.gam[Q], Phi=0.0, V2=np.nan, nch=0)
        kp = np.repeat(self.qc[Q][None], len(ch), 0); q = self.qc[Q][None] - self.qc[ch.k.to_numpy()]
        V2 = self.vertex(kp, q, ch.iph.to_numpy(), ch.lam.to_numpy())
        w = ch.delta.to_numpy() * ch.br.to_numpy(); pref = 2 * np.pi / HBAR / self.nq
        return dict(Q=Q, E=self.eps[Q], gamma=pref * (V2 * w).sum(), gamma_code=self.gam[Q], Phi=pref * w.sum(), V2=(V2 * w).sum() / w.sum(), nch=len(ch))

    def bz_mean(self, n, rng):
        Q = rng.integers(0, self.nq, n); k = rng.integers(0, self.nq, n); lam = rng.integers(0, 3, n)
        gph = (self.grid[Q] - self.grid[k]) % self.N; iph = self.map[gph[:, 0], gph[:, 1], gph[:, 2]]
        return self.vertex(self.qc[Q], self.qc[Q] - self.qc[k], iph, lam), self.eps[Q], self.w[iph, lam]


def main():
    if "--replot" in sys.argv:
        t = pd.read_csv(f"{OUT}/vertex_FeNi_300K.csv"); b = pd.read_csv(f"{OUT}/vertex_FeNi_BZsample.csv")
        plot(t, {m: (g.V2.to_numpy(float), g.E_mag.to_numpy(float), g.w_ph.to_numpy(float)) for m, g in b.groupby("material")}); return
    ap = argparse.ArgumentParser(); ap.add_argument("--replot", action="store_true"); ap.add_argument("--nQ", type=int, default=40); ap.add_argument("--nbz", type=int, default=20000)
    ap.add_argument("--ni_mesh", default="Outputs/paper_JXC/vertex_inputs/combined_40x40x40_fccNi.h5"); a = ap.parse_args()
    rng = np.random.default_rng(1); res, bz = [], {}
    for name in MAT:
        m = Mat(name, a.ni_mesh)
        Es = np.geomspace(2, 300, a.nQ)                                                     # magnons spread over the thermal range
        picks = sorted({int(np.argmin(np.abs(m.eps - E) + 1e3 * (m.eps < EMIN))) for E in Es})
        for Q in picks:
            r = m.rate(Q); r["material"] = name; res.append(r)
            print(f"{name} Q={Q:6d} E={r['E']:7.2f} meV  gamma={r['gamma']:.4g}  code={r['gamma_code']:.4g}  ratio={r['gamma'] / r['gamma_code'] if r['gamma_code'] else np.nan:.3f}  "
                  f"Phi={r['Phi']:.3g}  <V2>={r['V2']:.3g}  nch={r['nch']}", flush=True)
        bz[name] = m.bz_mean(a.nbz, rng)
    t = pd.DataFrame(res); t.to_csv(f"{OUT}/vertex_FeNi_300K.csv", index=False)
    pd.DataFrame([dict(material=k, V2=v[0], E_mag=v[1], w_ph=v[2]) for k, v in bz.items()]).explode(["V2", "E_mag", "w_ph"]).to_csv(f"{OUT}/vertex_FeNi_BZsample.csv", index=False)
    for name, (V2, E, w) in bz.items():
        print(f"{name}: BZ mean |V|^2 = {V2.mean():.4g} meV^2, median {np.median(V2):.4g}; mean |V|^2 * omega = {(V2 * w).mean():.4g} meV^3")
    plot(t, bz)


def plot(t, bz):
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 4, figsize=(7.0, 2.1), layout="constrained")
    for name in MAT:
        d = t[(t.material == name) & (t.nch > 0)].sort_values("E"); kw = dict(color=COL[name], marker="o", ms=2.5, lw=0.9, label=LAB[name])
        ax[0].plot(d.E, d.gamma_code, **kw); ax[0].plot(d.E, d.gamma, ls="none", marker="x", ms=3, color=COL[name])
        ax[1].plot(d.E, d.V2, **kw); ax[2].plot(d.E, d.Phi, **kw)
        V2 = bz[name][0]; V2 = V2[V2 > 0]; h = np.geomspace(1e-4, 3e3, 36)
        ax[3].hist(V2, h, histtype="step", color=COL[name], weights=np.full(len(V2), 1.0 / len(V2)), label=LAB[name])
        ax[3].axvline(V2.mean(), color=COL[name], ls=":", lw=0.8)
    for x in ax[:3]:
        x.set_xscale("log"); x.set_yscale("log"); x.set_xlabel("Magnon energy (meV)")
    ax[0].set_ylabel(r"$\gamma_\mathrm{m}$ (ps$^{-1}$)"); ax[1].set_ylabel(r"$\langle|V|^2\rangle_\mathrm{shell}$ (meV$^2$)")
    ax[2].set_ylabel(r"$\Phi = \frac{2\pi}{\hbar N}\sum\delta\,F$ (ps$^{-1}$ meV$^{-2}$)"); ax[3].set_xscale("log")
    ax[3].set_xlabel(r"$|V|^2$, random channels (meV$^2$)"); ax[3].set_ylabel("Fraction per bin"); ax[3].legend(frameon=False, loc="upper left")
    ax[0].legend(frameon=False, title="line: code, x: numpy", title_fontsize=6)
    for x, l in zip(ax, "abcd"):
        x.set_title(f"({l})", loc="left", fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/vertex_FeNi.{ext}", dpi=300)


if __name__ == "__main__":
    main()
