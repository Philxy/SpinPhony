"""
Timescale of the magnetization recovery of bcc Fe through the relativistic (magnon-number changing) channel, from the 1 ns Boltzmann run, WITHOUT assuming an exponential.

    python python/remag_timescale.py [--run Outputs/dynamics_1ns_rel/N40_s0.1_on] [--prod Outputs/convergence_rel/Tscan_rel_20261112]

State of the magnons at time t: Bose distribution (T*, mu*) with the number N(t) and energy of the run (observables_dynamics.txt: T_mag_fit_K, mu_mag_meV).
  deficit      D(t)  = N(t) - N_eq(T*(t))      N_eq: same modes, same T*, mu = 0   (number the magnons would have if the number relaxed at fixed T*)
  tau_inst(t)  = D(t) / (-dN/dt)               local relaxation time of the magnon number (dN/dt: collision integral of the run, column dNmag_rate_cell)
  chi(t)       = dN/dmu at (T*, mu*) ;  L(t) = -dN/dt / mu*  (Onsager coefficient) ;  tau_L = chi / L   (linear response, small mu)
If tau_inst(t) is constant the recovery is exponential; if it drifts, quote the value at the time (state) you need.
Independent check from equilibrium rates: RTA, Gamma_N = sum_k gamma_rel,k chi_k / sum_k chi_k, chi_k = n(n+1)/kT, over the magnon rows of path_lifetimes.csv of the production
T-scan (T = 300 K, 400 K; the relativistic rate of the magnon rows).
"""
import argparse, os, glob
import numpy as np, pandas as pd

KB = 0.08617333262
ap = argparse.ArgumentParser()
ap.add_argument("--run", default="Outputs/dynamics_1ns_rel/N40_s0.1_on"); ap.add_argument("--prod", default="Outputs/convergence_rel/Tscan_rel_20261112")
a = ap.parse_args()
o = pd.read_csv(os.path.join(a.run, "observables_dynamics.txt"), sep="\t"); wm = np.loadtxt(os.path.join(a.run, "w_mag_grid.csv"), delimiter=",", ndmin=2).ravel()[1:]; wm = wm[wm > 1e-3]
nq = 64000
def N_of(T, mu): return (1 / np.expm1((wm - mu) / (KB * T))).sum()
def chi_of(T, mu): n = 1 / np.expm1((wm - mu) / (KB * T)); return (n * (n + 1)).sum() / (KB * T)
print("N_mag(0) from modes at 600 K:", N_of(600, 0), " observables:", o.N_mag.iloc[0], " modes used:", len(wm))
# unit check of the rate column: per cell per ps?
i = np.argmin(abs(o.Time_ps - 500)); dnum = np.gradient(o.N_mag.values, o.Time_ps.values)[i] / nq
print(f"t=500: dN/dt numerical per cell {dnum:.3e} ps^-1 ; column dNmag_rate_cell {o.dNmag_rate_cell.iloc[i]:.3e}")
rows = []
for t in (1, 5, 10, 20, 50, 100, 200, 300, 500, 700, 1000):
    r = o.iloc[np.argmin(abs(o.Time_ps - t))]; T, mu = r.T_mag_fit_K, r.mu_mag_meV
    D = N_of(T, mu) - N_of(T, 0.0); rate = -r.dNmag_rate_cell * nq        # magnons lost per ps (total)
    chi = chi_of(T, mu); L = rate / mu if mu > 0 else np.nan
    rows.append(dict(t=r.Time_ps, T=T, mu=mu, D=D, dN_dt=-rate, tau_inst=D / (-r.dNmag_rate_cell * nq) if rate != 0 else np.nan, chi=chi, tau_L=chi / L if L else np.nan, N_rel_change_pct=100 * (r.N_mag / o.N_mag.iloc[0] - 1)))
df = pd.DataFrame(rows); pd.set_option("display.width", 200); print(df.round(4).to_string(index=False))
Tf = 311.71
print(f"\nN(T_f={Tf} K, mu=0) = {N_of(Tf,0):.1f}  vs N(1 ns) = {o.N_mag.iloc[-1]:.1f}  vs N(0) = {o.N_mag.iloc[0]:.1f}:  remaining deficit {o.N_mag.iloc[-1]-N_of(Tf,0):.1f}  ({100*(o.N_mag.iloc[-1]-N_of(Tf,0))/(o.N_mag.iloc[0]-N_of(Tf,0)):.1f} % of the initial one)")
for T in (300, 400):
    f = os.path.join(a.prod, f"bccFe_N40_s0.2_T{T}K", "path_lifetimes.csv")
    if not os.path.exists(f): print("missing", f); continue
    d = pd.read_csv(f, comment="#"); m = d[(d.particle == "magnon") & (d.energy_meV > 1e-3)]
    n = 1 / np.expm1(m.energy_meV.values / (KB * T)); chi = n * (n + 1); g = m["gamma_rel_ps-1"].values; ge = m["gamma_exch_ps-1"].values
    print(f"T={T} K production, magnon rows ({len(m)}): <gamma_rel>_chi = {np.sum(g*chi)/np.sum(chi):.3e} ps^-1 -> tau_RTA = {np.sum(chi)/np.sum(g*chi):.3e} ps ;  <gamma_exch>_chi = {np.sum(ge*chi)/np.sum(chi):.3e} ps^-1")

# ---- figure: tau_inst(t) and the deficit
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ts = o.Time_ps.values[1::4]; tau, Dd = [], []
for k in range(1, len(o), 4):
    r = o.iloc[k]; T, mu = r.T_mag_fit_K, r.mu_mag_meV; D = N_of(T, mu) - N_of(T, 0.0); tau.append(D / (-r.dNmag_rate_cell * nq)); Dd.append(D)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6)); ax[0].plot(ts, np.array(tau) / 1e3); ax[0].set_ylim(0, 40); ax[0].set_xlabel("t (ps)"); ax[0].set_ylabel(r"$\tau_{\rm inst}=D/(-dN/dt)$ (ns)")
ax[1].plot(ts, np.array(Dd) / nq); ax[1].set_xlabel("t (ps)"); ax[1].set_ylabel("deficit D / N_q"); fig.tight_layout(); os.makedirs("Outputs/paper", exist_ok=True); fig.savefig("Outputs/paper/remag_tau_inst.png", dpi=200)
print("tau_inst median over t>50 ps: %.1f ns, 5-95%%: %s" % (np.median(np.array(tau)[ts > 50]) / 1e3, np.percentile(np.array(tau)[ts > 50] / 1e3, [5, 95]).round(1)))
