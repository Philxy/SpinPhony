"""
Ab-initio two-temperature model (magnons <-> phonons) of bcc Fe and fcc Ni. Separate script, not part of SpinPhony.py.

    python python/twotemp_2TM.py [--material bccFe fccNi] [--Tm0 600] [--Tp0 300] [--t_end 1000] [--models exact diagTm diagMean]
                                 [--no_lin] [--refresh] [--out_dir Outputs/twotemp]

Equations (energies per primitive cell, time in ps; every quantity comes from the SAME N = 40 full-BZ runs as the production G_mp):
    C_m(T_m) dT_m/dt = - P(T_m,T_p),      C_p(T_p) dT_p/dt = + P(T_m,T_p)
    C_x(T)  = (1/N_q) sum_modes  E dN_BE(E;T)/dT       (magnons: 1 branch, phonons: 3 branches; evaluated at the CURRENT temperature at every step)
    P(T_m,T_p) = (1/N_q) sum_{phonon rows} E gamma(T_m) [N_BE(E;T_m) - N_BE(E;T_p)]     (heat flow magnons -> phonons, Eq. F9 times T_m - T_p)
    gamma_ql(T) = magnon-phonon rate (exchange + relativistic) of every phonon row, PCHIP-interpolated in T mode by mode from the T scan.
Coupling models (--models): exact = P above, i.e. G_mp(T_m,T_p) = P/(T_m-T_p);  diagTm = G_mp(T_m,T_m)(T_m-T_p) (as the old C++ code);  diagMean = G_mp(Tbar,Tbar)(T_m-T_p).
Integration: scipy LSODA, rtol 1e-10. gamma(T) is interpolated by PCHIP in ln gamma vs ln T (--interp lin: PCHIP in gamma vs T). Energy U_m(T_m)+U_p(T_p) is conserved by construction and reported (max deviation in the log).
Linear-response time  tau(T) = C_m C_p / [G_mp (C_m + C_p)]  (and C_m/G_mp), evaluated at the production temperatures; validated by
simulating a small initial offset (--lin_dT, default 1 K) around every T and fitting the exponential decay of T_m - T_p.

Input (read once, cached as compressed npz in <out_dir>/inputs/): path_lifetimes.csv of the production T scan (same folders/files as
python/export_Gmp_vs_T.py: Fe Tscan_rel_20261112 + Tscan_rel_low, Ni Tscan_rel_NEW + Tscan_rel_low; N = 40, sigma = 0.2 meV, T <= T_C): mode energies
(T independent) and gamma(T). On the cluster: Outputs/convergence_rel/<folder>/<material>_N40_s0.2_T<T>K/path_lifetimes.csv (md5 identical to the local files).
Outputs (<out_dir>): evolution_<mat>_<model>.csv, tau_vs_T_<mat>.csv, summary.txt, twotemp_evolution.png/pdf, twotemp_tau_vs_T.png/pdf.
Caveat: harmonic magnon gas (N_BE) with T-independent magnon energies; for Ni the start T_m = 600 K is already 0.96 T_C.
"""
import argparse, glob, hashlib, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_Gmp_rel_paper as P
from export_Gmp_vs_T import SRC, RUN

MEV_J = 1.602176634e-22
NAME = {"bccFe": "bcc Fe", "fccNi": "fcc Ni"}
S_PHYS = {"fccNi": 0.3}      # physical Ni spin (0.6 mu_B / 2); the mesh file carries 2.0 mu_B as a convention. Fe: 1.1 from the mesh file


def nbe(E, T):
    return 1.0 / np.expm1(np.minimum(E / (P.KB * T), 700.0))


# ---------------------------------------------------------------- inputs
def load_inputs(m, root, cache_dir, refresh=False):
    f = os.path.join(cache_dir, f"{m}_N40_s0.2_modes.npz")
    if os.path.exists(f) and not refresh:
        d = dict(np.load(f, allow_pickle=False))
        if "gamma_exch" in d: return d
    T, G, GE, src, md5, Em, Ep, S = [], [], [], [], [], None, None, np.nan
    for s in SRC[m]:
        for d in sorted(glob.glob(os.path.join(root, s, f"{RUN[m]}_N40_s0.2_T*K"))):
            csv = os.path.join(d, "path_lifetimes.csv")
            if not os.path.exists(csv): continue
            p = P.read_params(os.path.join(d, "params.txt")); t = float(p["T"])
            if t > P.TC[m] or t in T: continue
            df = pd.read_csv(csv, comment="#")
            mg = df[df.particle == "magnon"].sort_values("q_idx"); ph = df[df.particle == "phonon"].sort_values(["q_idx", "branch"])
            em, ep = mg.energy_meV.to_numpy(float), ph.energy_meV.to_numpy(float)
            if Em is None:
                Em, Ep, nq = em, ep, df.q_idx.nunique()
                try:
                    import h5py; S = float(np.abs(h5py.File(p["mesh"], "r")["mag_moments"][:]).max() / 2.0)
                except Exception as e: print("spin moment not read:", e)
            elif max(np.abs(em - Em).max(), np.abs(ep - Ep).max()) > 1e-6: raise SystemExit(f"mode energies differ in {d}")
            T.append(t); G.append(np.nan_to_num(P.rate(ph, "mp"))); GE.append(np.nan_to_num(P.rate(ph, "exch"))); src.append(os.path.join(s, os.path.basename(d))); md5.append(hashlib.md5(open(csv, "rb").read()).hexdigest())
    o = np.argsort(T); d = dict(T=np.array(T)[o], gamma=np.array(G)[o], gamma_exch=np.array(GE)[o], Em=Em, Ep=Ep, nq=np.array(nq), S=np.array(S), src=np.array(src)[o], md5=np.array(md5)[o])
    os.makedirs(cache_dir, exist_ok=True); np.savez_compressed(f, **d)
    with open(os.path.join(cache_dir, f"{m}_provenance.txt"), "w") as fh:
        fh.write(f"{m}: N=40 sigma=0.2 meV, N_q={nq}, T <= T_C; md5 of path_lifetimes.csv, source folder (relative to Outputs/convergence_rel)\n")
        for t, a, b in zip(d["T"], d["src"], d["md5"]): fh.write(f"{t:7.1f} K  {b}  {a}\n")
    return d


class Mat:
    def __init__(self, m, d, channel="mp", interp="loglog", S=None):
        self.m, self.nq, self.S_mesh = m, float(d["nq"]), float(d["S"]); self.S = float(S) if S else self.S_mesh
        self.Om = P.VOL[m]; self.kC = MEV_J / (self.Om * P.ANG3)                  # meV per cell -> J m^-3
        self.kP = P.MEV_PER_PS_TO_W / (self.Om * P.ANG3)                           # meV ps^-1 per cell -> W m^-3
        em, ep = d["Em"], d["Ep"]; self.Em, kp = em[em > P.E_MIN], ep > P.E_MIN; self.Ep = ep[kp]
        self.T = d["T"]; self.Tmin, self.Tmax = self.T.min(), self.T.max()
        g = d["gamma_exch" if channel == "exch" else "gamma"][:, kp]; self.interp, self.ng = interp, g.shape[1]
        self.pos = (g > 0).all(axis=0) if interp == "loglog" else np.zeros(self.ng, bool)      # modes with gamma > 0 at every scan T: PCHIP in ln gamma vs ln T
        self.gl = PchipInterpolator(np.log(self.T), np.log(g[:, self.pos]), axis=0) if self.pos.any() else None
        self.gi = PchipInterpolator(self.T, g[:, ~self.pos], axis=0) if (~self.pos).any() else None          # all other modes: PCHIP in gamma vs T

    # thermodynamics, meV per cell and per K
    def C(self, E, T): return (E * P.dn_dT(E, T)).sum() / self.nq
    def U(self, E, T): return (E * nbe(E, T)).sum() / self.nq
    def Cm(self, T): return self.C(self.Em, T)
    def Cp(self, T): return self.C(self.Ep, T)
    def Um(self, T): return self.U(self.Em, T)
    def Up(self, T): return self.U(self.Ep, T)
    def nmag(self, T): return nbe(self.Em, T).sum() / self.nq
    def gam(self, Tm):
        if not (self.Tmin - 1e-9 <= Tm <= self.Tmax + 1e-9): print(f"  warning: T_m = {Tm:.1f} K outside the gamma scan [{self.Tmin:g}, {self.Tmax:g}] K, clipped")
        T = np.clip(Tm, self.Tmin, self.Tmax); out = np.empty(self.ng)
        if self.gl is not None: out[self.pos] = np.exp(self.gl(np.log(T)))
        if self.gi is not None: out[~self.pos] = np.clip(self.gi(T), 0.0, None)
        return out

    def G(self, T):                                                                # linear-response G_mp(T) in meV ps^-1 K^-1 per cell
        return (self.Ep * self.gam(T) * P.dn_dT(self.Ep, T)).sum() / self.nq

    def power(self, Tm, Tp, model):                                                # meV ps^-1 per cell, magnons -> phonons
        d = Tm - Tp
        if model == "exact":
            return (self.Ep * self.gam(Tm) * (nbe(self.Ep, Tm) - nbe(self.Ep, Tp))).sum() / self.nq      # no 0/0 at Tm = Tp; G_mp = P/(Tm-Tp)
        return self.G(Tm if model == "diagTm" else 0.5 * (Tm + Tp)) * d


def tau_lin(M, T):
    cm, cp, g = M.Cm(T), M.Cp(T), M.G(T)
    return cm * cp / (g * (cm + cp)), cm / g, cm * M.kC, cp * M.kC, g * M.kP


def evolve(M, Tm0, Tp0, t_end, model, t_out):
    f = lambda t, y: [-M.power(y[0], y[1], model) / M.Cm(y[0]), M.power(y[0], y[1], model) / M.Cp(y[1])]
    s = solve_ivp(f, (0, t_end), [Tm0, Tp0], method="LSODA", t_eval=t_out, rtol=1e-10, atol=1e-10)
    if not s.success: raise SystemExit(s.message)
    return s.t, s.y[0], s.y[1], s.nfev


def table(M, model, t, Tm, Tp):
    rows = []
    n0 = M.nmag(Tm[0]); U0 = M.Um(Tm[0]) + M.Up(Tp[0])
    for ti, a, b in zip(t, Tm, Tp):
        cm, cp, d = M.Cm(a), M.Cp(b), a - b; P_ = M.power(a, b, model)
        g = P_ / d if abs(d) > 1e-6 else (M.G(a) if model != "diagMean" else M.G(0.5 * (a + b)))
        n = M.nmag(a)
        rows.append(dict(t_ps=ti, Tm_K=a, Tp_K=b, dT_K=d, Cm_J_m3K=cm * M.kC, Cp_J_m3K=cp * M.kC, Gmp_eff_W_m3K=g * M.kP, P_W_m3=P_ * M.kP,
                         tau_inst_ps=cm * cp / (g * (cm + cp)) if g > 0 else np.nan, Um_J_m3=M.Um(a) * M.kC, Up_J_m3=M.Up(b) * M.kC,
                         dEtot_rel=(M.Um(a) + M.Up(b) - U0) / (abs(M.Um(Tm[0]) - M.Um(Tm[-1])) + 1e-300), n_mag_per_cell=n, M_over_M0=1.0 - n / M.S, dM_over_M0=(n0 - n) / M.S))
    return pd.DataFrame(rows)


def tail_tau(t, dT, lo=1e-7, hi_frac=0.05):
    k = (np.abs(dT) < hi_frac * abs(dT[0])) & (np.abs(dT) > lo)
    if k.sum() < 5: return np.nan
    return -1.0 / np.polyfit(t[k], np.log(np.abs(dT[k])), 1)[0]


def e_fold(t, dT, f):
    i = np.argmax(np.abs(dT) <= f * abs(dT[0]));  return t[i] if np.abs(dT[i]) <= f * abs(dT[0]) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--material", nargs="+", default=["bccFe", "fccNi"]); ap.add_argument("--root", default="Outputs/convergence_rel"); ap.add_argument("--out_dir", default="Outputs/twotemp")
    ap.add_argument("--Tm0", type=float, default=600.0); ap.add_argument("--Tp0", type=float, default=300.0); ap.add_argument("--t_end", type=float, default=1000.0, help="ps")
    ap.add_argument("--models", nargs="+", default=["exact", "diagTm", "diagMean"]); ap.add_argument("--no_lin", action="store_true"); ap.add_argument("--lin_rel", type=float, default=1e-3, help="relative initial offset of the linear-response validation runs (Tm = T(1-lin_rel), at the lowest scan T: T(1+lin_rel))"); ap.add_argument("--S", type=float, default=None, help="spin S for the magnetization estimate (default: |moment|/2 of the mesh file; Ni: 0.3 = 0.6 mu_B/2)"); ap.add_argument("--interp", choices=("loglog", "lin"), default="loglog", help="interpolation of gamma(T) between the scan temperatures")
    ap.add_argument("--channel", choices=("mp", "exch"), default="mp", help="exch: magnon-number-conserving rate only (as in the bare Boltzmann dynamics without --relativistic); output files get the suffix _exch"); ap.add_argument("--refresh", action="store_true", help="re-read the csv inputs instead of the npz cache")
    a = ap.parse_args(); P.style(); os.makedirs(a.out_dir, exist_ok=True)
    t_out = np.unique(np.concatenate([np.linspace(0, a.t_end, 2001), np.geomspace(0.05, a.t_end, 150)]))
    res, taus, log = {}, {}, []
    for m in a.material:
        sfx = "" if a.channel == "mp" else "_exch"; M = Mat(m, load_inputs(m, a.root, os.path.join(a.out_dir, "inputs"), a.refresh), a.channel, a.interp, a.S or S_PHYS.get(m)); res[m] = {}
        Utot = M.Um(a.Tm0) + M.Up(a.Tp0); Tf = brentq(lambda T: M.Um(T) + M.Up(T) - Utot, a.Tp0, a.Tm0)
        ln = [f"\n=== {NAME[m]}: N_q = {M.nq:.0f}, scan T = {M.T.tolist()}, S = {M.S:g} (mesh file: {M.S_mesh:g}), gamma(T) interpolation: {a.interp}", f"T_m0 = {a.Tm0:g} K, T_p0 = {a.Tp0:g} K -> equilibrium T_f = {Tf:.3f} K (energy conservation)",
              f"C_m(T_m0) = {M.Cm(a.Tm0)*M.kC:.4g}, C_p(T_p0) = {M.Cp(a.Tp0)*M.kC:.4g} J m^-3 K^-1 ; G_mp(T_p0) = {M.G(a.Tp0)*M.kP:.4g}, G_mp(T_m0) = {M.G(a.Tm0)*M.kP:.4g} W m^-3 K^-1"]
        # check against the production table
        pt = pd.read_csv("Outputs/Gmp_vs_T_production.csv"); pt = pt[pt.material == m].set_index("T_K")
        dev = max(abs(M.G(t) * M.kP / pt.Gmp_W_m3K[t] - 1) for t in M.T); ln.append(f"G_mp from the loaded gamma vs Outputs/Gmp_vs_T_production.csv at the scan temperatures: max rel. deviation {dev:.2e}")
        for mod in a.models:
            t, Tm, Tp, nf = evolve(M, a.Tm0, a.Tp0, a.t_end, mod, t_out); df = table(M, mod, t, Tm, Tp); df.to_csv(os.path.join(a.out_dir, f"evolution_{m}_{mod}{sfx}.csv"), index=False, float_format="%.8g")
            res[m][mod] = df; dT = df.dT_K.to_numpy()
            ln.append(f"[{mod}] {nf} rhs evaluations; t(1/e) = {e_fold(t, dT, np.exp(-1)):.2f} ps, t(1%) = {e_fold(t, dT, 0.01):.1f} ps; tail e-fold tau = {tail_tau(t, dT):.2f} ps; "
                      f"at {t[-1]:g} ps: T_m = {Tm[-1]:.4f} K, T_p = {Tp[-1]:.4f} K (T_f = {Tf:.4f}); max |dE_tot| / E_transferred = {np.abs(df.dEtot_rel).max():.1e}; Delta M/M0 (end) = {100*df.dM_over_M0.iloc[-1]:.2f} %")
        tl = tau_lin(M, Tf); ln.append(f"linear response at T_f: tau = Cm Cp/(G (Cm+Cp)) = {tl[0]:.2f} ps, C_m/G = {tl[1]:.2f} ps  (C_m = {tl[2]:.4g}, C_p = {tl[3]:.4g} J m^-3 K^-1, G = {tl[4]:.4g} W m^-3 K^-1)")
        res[m]["Tf"] = Tf; res[m]["tau_Tf"] = tl[0]
        # tau(T) at the production temperatures + simulated validation
        rows = []
        for T in M.T:
            tau, tm, cm, cp, g = tau_lin(M, T); r = dict(T_K=T, T_over_Tc=T / P.TC[m], Cm_J_m3K=cm, Cp_J_m3K=cp, Gmp_W_m3K=g, tau_ps=tau, Cm_over_G_ps=tm)
            if not a.no_lin:
                dTl = a.lin_rel * T * (1.0 if T == M.Tmin else -1.0)
                t_e = np.linspace(0, 14 * tau, 1401); tt, Tm_, Tp_, _ = evolve(M, T + dTl, T, 14 * tau, "exact", t_e); r["tau_sim_ps"] = tail_tau(tt, Tm_ - Tp_, lo=1e-4 * abs(dTl), hi_frac=0.5)
            rows.append(r)
        td = pd.DataFrame(rows); td.to_csv(os.path.join(a.out_dir, f"tau_vs_T_{m}{sfx}.csv"), index=False, float_format="%.6g"); taus[m] = td
        ln.append(td.to_string(index=False, float_format=lambda x: f"{x:.4g}")); log += ln; print("\n".join(ln))
    open(os.path.join(a.out_dir, f"summary{'' if a.channel == 'mp' else '_exch'}.txt"), "w").write("\n".join(log) + "\n")
    # -------- figures
    col = {"exact": "#1f77b4", "diagTm": "#d95f02", "diagMean": "#2ca02c"}; mats = [m for m in a.material if m in res]
    fig, axs = plt.subplots(len(mats), 2, figsize=(7.2, 2.9 * len(mats)), squeeze=False)
    for r, m in enumerate(mats):
        ax = axs[r, 0]; e = res[m].get("exact", next(v for k, v in res[m].items() if k != "Tf"))
        ax.plot(e.t_ps, e.Tm_K, color="#c0392b", label=r"$T_m$"); ax.plot(e.t_ps, e.Tp_K, color="#2E4A7D", label=r"$T_p$"); ax.axhline(res[m]["Tf"], color="0.5", ls=":", lw=0.8)
        ax.set_xlim(0, a.t_end); ax.set_ylabel("Temperature (K)"); ax.legend(frameon=False, loc="center left"); ax.set_title(NAME[m], fontsize=8)
        ax = axs[r, 1]
        for mod in a.models:
            if mod in res[m]: ax.plot(res[m][mod].t_ps, np.abs(res[m][mod].dT_K), color=col[mod], label={"exact": r"$G_{mp}(T_m,T_p)$", "diagTm": r"$G_{mp}(T_m,T_m)$", "diagMean": r"$G_{mp}(\bar T,\bar T)$"}[mod], lw=1.1)
        tl = res[m]["tau_Tf"]; d0 = a.Tm0 - a.Tp0; tt = np.linspace(0, a.t_end, 400)
        ax.plot(tt, d0 * np.exp(-tt / tl) * (np.abs(res[m]["exact"].dT_K).iloc[np.argmin(abs(res[m]["exact"].t_ps - 6 * tl))] / (d0 * np.exp(-6)) if "exact" in res[m] else 1), "k--", lw=0.7, label=rf"$e^{{-t/\tau}}$, $\tau={tl:.0f}$ ps")
        ax.set_yscale("log"); ax.set_ylim(1e-6, 2 * d0); ax.set_xlim(0, a.t_end); ax.set_ylabel(r"$T_m-T_p$ (K)"); ax.legend(frameon=False, fontsize=6, loc="upper right")
        for k in (0, 1): axs[r, k].text(0.03, 0.05 if k == 1 else 0.95, f"({'abcd'[2*r+k]})", transform=axs[r, k].transAxes, fontweight="bold", va="bottom" if k == 1 else "top")
    for k in (0, 1): axs[-1, k].set_xlabel(r"$t$ (ps)")
    fig.suptitle(rf"$T_m(0)={a.Tm0:g}$ K, $T_p(0)={a.Tp0:g}$ K, $N=40$, $\sigma=0.2$ meV", fontsize=8); fig.tight_layout(); P.save(fig, a.out_dir, "twotemp_evolution" + sfx)
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6)); mc = {"bccFe": "#1f77b4", "fccNi": "#d95f02"}
    for m in mats:
        td = taus[m]
        axs[0].plot(td.T_K, td.Cm_J_m3K, "o-", color=mc[m], ms=3, label=NAME[m] + r" $C_m$"); axs[0].plot(td.T_K, td.Cp_J_m3K, "s--", color=mc[m], ms=3, mfc="none", label=NAME[m] + r" $C_p$")
        axs[1].plot(td.T_K, td.Gmp_W_m3K, "o-", color=mc[m], ms=3, label=NAME[m])
        axs[2].plot(td.T_K, td.tau_ps, "o-", color=mc[m], ms=3, label=NAME[m] + r" $\tau$"); axs[2].plot(td.T_K, td.Cm_over_G_ps, ":", color=mc[m], lw=1, label=NAME[m] + r" $C_m/G_{mp}$")
        if "tau_sim_ps" in td: axs[2].plot(td.T_K, td.tau_sim_ps, "x", color="k", ms=4, label="simulation" if m == mats[0] else None)
    for ax, yl in zip(axs, (r"$C$ (J m$^{-3}$ K$^{-1}$)", r"$G_{mp}$ (W m$^{-3}$ K$^{-1}$)", r"$\tau$ (ps)")): ax.set_yscale("log"); ax.set_xlabel(r"$T$ (K)"); ax.set_ylabel(yl)
    for ax, l in zip(axs, "abc"): ax.text(0.03, 0.95, f"({l})", transform=ax.transAxes, fontweight="bold", va="top")
    axs[0].legend(frameon=False, fontsize=5.5, loc="lower right"); axs[2].legend(frameon=False, fontsize=5.5, loc="upper right"); fig.tight_layout(); P.save(fig, a.out_dir, "twotemp_tau_vs_T" + sfx)


if __name__ == "__main__":
    main()
