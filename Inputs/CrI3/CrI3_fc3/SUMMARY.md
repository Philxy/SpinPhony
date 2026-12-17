# CrI3 (R-3, bulk, FM, SOC, PBE+U=3 eV Cr-d, D3) - fc2/fc3 production summary

## Files (this directory)
- fc2_cut{4.5,5.0}.hdf5 : 64x64x3x3 real-space fc2 (64-atom supercell), eV/A^2
- fc3_cut{4.5,5.0}.hdf5 : 64x64x64x3x3x3 fc3, eV/A^3 (3.5% / 2.4% nonzero; 5.0 A is the recommended set)
- kappa-m{12,16,20}x3.hdf5 : RTA, tetrahedron, 5.0 A fc3; mode-resolved frequency, gamma (HWHM, THz), group_velocity, mode_kappa
  Lifetime convention: tau[ps] = 1/(4*pi*gamma[THz]); FWHM = 2*gamma.
- lifetimes.py : statistics below. Provenance code: ../common.py, ../final_kappa.py, ../learn.py, ../prod.py

## Pipeline
- Unit cell: exactly symmetrized R-3 CrI3 (8 atoms, from relaxed CONTCAR); supercell 64 atoms (2x2x2 of the rhombohedral cell, keeps 6 of 6 point ops).
- VASP 5.4.4 ncl, SOC, FM, PBE+U (Cr-d 3 eV) + D3; k-mesh Gamma-centred 2x2x2; EDIFF 1e-7, NELM 150.
- 30 random-displacement structures, 0.03 A amplitude; undisplaced reference F0 subtracted from every force set.
- symfc fit (phono3py 4.10.0 / symfc 1.8.0), cutoff = 5.0 A (pair cutoff in fc3), all 30 structures. (Cutoff chosen after 24/6 train/test split.)

## Validation / convergence
- SCF: all 30 structures + F0 converged below NELM (34-110 steps). Struct. 1 at EDIFF 1e-7 vs 1e-8 control: rms dF 2.1e-5, max 7.6e-5 eV/A = 0.3% of the rms Phi3 force (6.6e-3 eV/A). (Control itself stagnated at ~1e-7 eV after 200 steps.)
- k-mesh: 8-atom proxy fc3 changes 0.07% (4x4x4 vs 6x6x6), kappa 0.1%; 64-atom 2x2x2 force error vs 4x4x2: 0.24% of rms F.
- Held-out force prediction (6 structures): E = rms(F-F2-F3)/rms(F-F2) = 0.065 at 5.0 A (0.067 at 4.5, 0.060 at 5.75, 0.094 at 4.0 A). Remaining ~6% likely higher-order terms; not isolated.
- Learning curve (kappa_xx 100 K, 8^3): 4.5/5.0 A converged to ~1% between N=24 and 30. 5.75 A still rising (9.07, 9.62, 9.90 for N=18,24,30), 8% below 5.0 A, interpreted (not proven) as under-sampling noise.
- q-mesh (RTA, 5.0 A): kappa_xx +1.8% for 16^3 -> 20^3 at 100 K. Free fit kappa_inf - A/N^p gives p = 0.98 (about 1/N, not 1/N^2): extrapolated kappa_xx is a further ~+6.8% above 20^3 (fixed p=2: +2.3%). Treat in-plane RTA as converged to ~7%, not 1-3%. kappa_zz: p ~ 3.7, +0.6%.
- Isotope scattering (natural abundance): -0.2%, negligible.
- Phi2: no imaginary modes on 12^3 mesh (min 0.08 THz, max 7.03 THz). Acoustic velocities (km/s): along x 1.04/1.81/2.92, y 1.09/1.77/2.93, z 1.11/1.11/2.16.

## kappa_RTA (5.0 A, 20^3 q-mesh, tetrahedron), W/mK
| T (K) | kappa_xx=yy | kappa_zz |
|---|---|---|
| 100 | 11.93 | 3.74 |
| 200 | 5.77 | 1.79 |
| 300 | 3.82 | 1.18 |

## LBTE vs RTA (same fc3, tetrahedron; job 5316536 = 8^3, job 5316537 = 12^3, 5 h 32 min; RTA from the LBTE objects reproduces kappa-m121212.hdf5)
| T (K) | mesh | kappa_xx RTA | kappa_xx LBTE | ratio | kappa_zz RTA | kappa_zz LBTE | ratio |
|---|---|---|---|---|---|---|---|
| 100 | 8^3 | 10.728 | 11.248 | 1.049 | 3.363 | 3.447 | 1.025 |
| 200 | 8^3 | 5.185 | 5.410 | 1.043 | 1.607 | 1.641 | 1.021 |
| 300 | 8^3 | 3.432 | 3.578 | 1.043 | 1.061 | 1.083 | 1.021 |
| 100 | 12^3 | 11.397 | 11.940 | 1.048 | 3.673 | 3.793 | 1.033 |
| 200 | 12^3 | 5.507 | 5.743 | 1.043 | 1.756 | 1.808 | 1.030 |
| 300 | 12^3 | 3.645 | 3.798 | 1.042 | 1.160 | 1.194 | 1.029 |
- LBTE raises kappa by +4.2 to +4.8% in-plane and +2.9 to +3.3% out-of-plane (12^3). In-plane ratio is mesh independent (8^3 vs 12^3 within 0.1 points); out-of-plane ratio rose by ~0.8 points from 8^3 to 12^3, so +3% is probably a lower bound for kappa_zz. The RTA-LBTE gap is small: RTA is adequate for kappa at the ~5% level (the mechanism was not analysed).
- Estimated LBTE kappa at 20^3 (RTA 20^3 x 12^3 ratio; an estimate, not a converged LBTE run, and no q-mesh extrapolation): kappa_xx 12.5 / 6.0 / 4.0 W/mK, kappa_zz 3.86 / 1.84 / 1.22 W/mK at 100 / 200 / 300 K. With the ~7% remaining in-plane q-mesh error the in-plane value could be ~13 W/mK at 100 K.
- This concerns kappa only. It does not show that RTA lifetimes are adequate for other uses (e.g. Gilbert damping). Mode-resolved RTA vs LBTE lifetimes were not compared.
Not compared to experiment.

## Linewidths / lifetimes (20^3 RTA, 5.0 A), q-weighted medians [16-84 percentile]
| T | branches | FWHM (meV) | tau (ps) |
|---|---|---|---|
| 100 K | acoustic (<2 THz) | 0.012 [0.009-0.016] | 53 [42-72] |
| 100 K | optical (>2 THz) | 0.029 [0.017-0.073] | 23 [9-39] |
| 300 K | acoustic | 0.039 [0.029-0.049] | 16.8 [13-22] |
| 300 K | optical | 0.088 [0.054-0.202] | 7.5 [3.3-12] |
Gamma-point acoustic modes (3) have gamma=0 and are excluded.
