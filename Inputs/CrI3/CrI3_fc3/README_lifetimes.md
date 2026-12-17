# CrI3 phonon-phonon lifetimes on the full Brillouin-zone grid (FM regime, T <= 60 K)

Files: CrI3_lifetimes_fullBZ.csv (192000 rows = 8000 q x 24 branches), CrI3_lifetimes_fullBZ.hdf5, CrI3_primitive_cell.txt.

## What was computed
- Bulk CrI3, rhombohedral R-3 (low-T phase), ferromagnetic, PBE+U (3 eV Cr-d) + D3 + spin-orbit coupling, VASP 5.4.4.
- fc2/fc3: 64-atom supercell, 30 random displacements (0.03 A), symfc fit, 5.0 A cutoff (prod/fc2_cut5.0.hdf5, fc3_cut5.0.hdf5).
- Lifetimes: phono3py 4.10, single-mode relaxation-time approximation, 20x20x20 Gamma-centred q-mesh, tetrahedron method.
- Temperatures: 5, 10, 20, 30, 40, 50, 60 K.

## Columns (CSV)
q_index (0..7999, order of the grid below), qa/qb/qc_frac (fractional coords w.r.t. reciprocal vectors of the primitive cell, in [-0.5,0.5)),
qx/qy/qz_1perA (Cartesian, 1/Angstrom, no 2pi factor omitted: q = frac @ b, b = 2 pi inv(L)^T, L in CrI3_primitive_cell.txt),
branch (0..23, sorted by frequency at each q; NOT a symmetry-labelled branch - bands can cross),
freq_THz, energy_meV (= 4.1357 * freq_THz),
fwhm_meV_T*: full linewidth (FWHM) = 2*gamma, tau_ps_T*: lifetime = hbar/FWHM = 1/(4 pi gamma[THz]) in ps (phonon-phonon only),
tau_ps_iso_T*: same including natural-abundance isotope scattering.
Empty/nan lifetime: the 3 acoustic modes at q=0 (gamma=0, undefined).
HDF5: gamma_HWHM_THz_noiso/iso with shape (T, q, branch) in the same grid order, frequency_THz (q, branch).

## Provenance of the full grid
Computed on the 1342 symmetry-inequivalent q-points and expanded to all 8000 by the 6 point-group operations (+ time reversal). The mapping was verified: frequencies computed directly on all 8000 points from fc2 agree with the mapped ones to 3e-14 THz, and multiplicities equal phono3py weights.

## Limits - please read
- Only intrinsic three-phonon scattering (+ isotopes). NO spin-phonon coupling, boundary, defect or four-phonon scattering. At 5-60 K these rates are tiny (acoustic tau ~ 100 ps to >1000 ps; a few modes near Gamma reach 1e5-1e6 ps), so real lifetimes will usually be limited by other mechanisms. Treat these as an upper bound on intrinsic lifetimes.
- Lifetimes below ~0.2 THz close to Gamma at T<=10 K are numerically delicate (tetrahedron + 20^3 mesh); do not over-interpret them.
- Fixed ferromagnetic moments; no magnetic-temperature dependence of the force constants.
- Estimated uncertainty of the Phi3 behind these numbers: about 1% from the structure sampling, 2-3% from the q-mesh for kappa; lifetimes themselves were not independently validated. Compared with a published bulk-HT dataset (Cui et al., PRB 114, 094424) at 300 K, ours agree below 1 THz and are 2-3x longer above 1 THz.
- Our kappa (RTA, this fc3): 300 K in-plane 3.8, out-of-plane 1.2 W/mK (20^3). kappa at 5 K / 60 K in-plane: 1278 / 21.1 W/mK (RTA, no boundary scattering).
