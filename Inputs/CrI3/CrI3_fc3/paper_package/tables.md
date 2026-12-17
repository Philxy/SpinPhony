## 3. Summary tables

**Table 1: error budget**

| Source | Metric | Effect |
|---|---|---|
| SCF tolerance (EDIFF 1e-7 vs 1e-8, structure 1) | rms $\Delta F$ = 2.1e-5 eV/Å (max 7.6e-5) | 0.3% of rms $\Phi_3$ force (6.6e-3 eV/Å); control did not reach 1e-8 within 200 steps |
| Electronic k-mesh, 8-atom proxy ($4^3$ vs $6^3$) | $\Delta\Phi_3$ / $\kappa$ | 0.07% / 0.1% |
| Electronic k-mesh, 64-atom rattled cell ($2^3$ vs best of $3^3$, $4\times4\times2$) | rms $\Delta F$ | 0.24% of rms F (0.25 meV/Å); $3^3$: 0.04% |
| fc$_3$ cutoff (4.5 vs 5.0 Å, $N=30$) | $\kappa_{xx}$, 100/200/300 K | -0.6 / -0.5 / -0.4 % |
| Structure sampling ($N=24\to30$, 5.0 Å) | $\kappa_{xx}$, 100/200/300 K | -1.0 / -1.1 / -1.1 % |
| Unexplained anharmonic force (held-out) | $E$ at 5.0 Å | 0.065 (training 0.046) |
| $q$-mesh ($16^3\to20^3$) | $\kappa_{xx}$ / $\kappa_{zz}$ at 100 K | +1.8% / -0.2% |
| $q$-mesh extrapolation, $\kappa_\infty-A/N^p$ (100 K) | $\kappa_{xx}$: $p=0.98$; $\kappa_{zz}$: $p=3.8$ | $\kappa_{xx}$ +6.8%, $\kappa_{zz}$ +0.6% relative to $20^3$ |
| Natural-abundance isotopes ($16^3$) | $\kappa_{xx}$, 100 K | -0.2% |
| LBTE vs RTA ($8^3$ / $12^3$) | $\kappa_{xx}$ / $\kappa_{zz}$, 100--300 K | +4.3 to +4.8% / +2.1 to +2.5% / +4.2 to +4.8% / +2.9 to +3.3% |

Not assessed: sensitivity to LASPH (unset, default .FALSE.), ENCUT (400 eV), Hubbard $U$, exchange-correlation functional and displacement amplitude at 64 atoms; four-phonon, spin-phonon, boundary and defect scattering; magnetic-temperature dependence of the force constants.

**Table 2: cutoff ladder and learning curve** (parameters and errors from the 24-structure fits; $\kappa_{xx}$ in W/mK at 100 K on the $8^3$ mesh)

| fc$_3$ cutoff (Å) | fc$_3$ params | $E$ train | $E$ held-out | $\kappa_{xx}$ $N$=12 | $N$=18 | $N$=24 | $N$=30 |
|---|---|---|---|---|---|---|---|
| 4.0 | 150 | 0.082 | 0.094 | -- | -- | -- | -- |
| 4.25 | 387 | 0.052 | 0.067 | -- | -- | -- | -- |
| 4.5 | 450 | 0.050 | 0.067 | 9.95 | 10.23 | 10.74 | 10.66 |
| 5.0 | 684 | 0.046 | 0.065 | 9.57 | 10.44 | 10.83 | 10.73 |
| 5.75 | 1259 | 0.037 | 0.060 | 6.35 | 9.06 | 9.62 | 9.90 |
| 6.0 | 1493 | 0.036 | 0.063 | -- | -- | -- | -- |

**Table 3: final results at 5.0 Å (30 structures)**, lifetimes: median [16-84 percentile] over all modes at the $20^3$ mesh, acoustic below and optical above 2 THz. LBTE/RTA ratios are for the mesh indicated.

| T (K) | $\kappa_{xx}$ RTA $20^3$ | $\kappa_{zz}$ RTA $20^3$ | LBTE/RTA $8^3$ (xx / zz) | LBTE/RTA $12^3$ (xx / zz) | median $\tau$ acoustic (ps) | median $\tau$ optical (ps) |
|---|---|---|---|---|---|---|
| 100 | 11.93 | 3.74 | 1.048 / 1.025 | 1.048 / 1.033 | 53.2 [41.7--72.1] | 23.0 [9.1--38.6] |
| 200 | 5.77 | 1.79 | 1.043 / 1.021 | 1.043 / 1.030 | 25.4 [20.1--33.9] | 11.3 [4.8--18.6] |
| 300 | 3.82 | 1.18 | 1.043 / 1.021 | 1.042 / 1.029 | 16.8 [13.3--22.3] | 7.5 [3.3--12.3] |

**Table 4: $q$-mesh convergence of RTA $\kappa$ (W/mK), 5.0 Å**

| T (K) | component | 8³ | 12³ | 16³ | 20³ | extrapolated κ∞ (free p) |
|---|---|---|---|---|---|---|
| 100 | xx | 10.728 | 11.397 | 11.719 | 11.931 | 12.747 |
| 100 | zz | 3.363 | 3.673 | 3.750 | 3.742 | 3.764 |
| 200 | xx | 5.185 | 5.507 | 5.672 | 5.768 | 6.170 |
| 200 | zz | 1.607 | 1.756 | 1.796 | 1.792 | 1.804 |
| 300 | xx | 3.432 | 3.645 | 3.756 | 3.818 | 4.083 |
| 300 | zz | 1.061 | 1.160 | 1.187 | 1.184 | 1.192 |

