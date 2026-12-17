# First-principles anharmonic force constants and phonon lifetimes of bulk CrI$_3$ (methods and supplemental text)

*Generated from the files in this directory; every number below is taken from the stored outputs. Items in [BRACKETS] are not yet verified or are pending.*

## 1. Main-text methods subsection: First-Principles Anharmonic Force Constants and Phonon Lifetimes

We study the low-temperature ferromagnetic rhombohedral phase of bulk CrI$_3$ (space group $R\bar 3$, No. 148). The relaxed structure was symmetrized exactly (atoms moved by at most 0.001 \AA) so that the 8-atom primitive cell (lattice vectors 6.976, 6.976 and 7.805 \AA, angles 63.46$^\circ$, 63.46$^\circ$, 60$^\circ$, volume 281.79 \AA$^3$) retains its 6 point operations. Force constants were computed in an isotropic $2\times2\times2$ supercell of this cell (64 atoms, volume 2254.35 \AA$^3$, 48 space-group operations). The shortest lattice vector of this supercell is 13.95 \AA, so the inscribed sphere of its Wigner-Seitz cell has radius 6.98 \AA; a $2\times2\times1$ supercell would have had 3.90 \AA and a single layer period, which aliases the interlayer coupling. Forces were obtained with noncollinear DFT+$U$ with spin-orbit coupling in VASP 5.4.4 (PAW-PBE, plane-wave cutoff 400 eV, Dudarev $U_{\rm eff}=3$ eV on Cr $3d$, DFT-D3 with \texttt{IVDW = 11}, Gaussian smearing 0.05 eV, $\Gamma$-centred $2\times2\times2$ $k$-mesh, SCF tolerance $10^{-7}$ eV), with Cr moments initialized ferromagnetically at 3 $\mu_B$ (total moment of the undisplaced supercell 48.59 $\mu_B$). We displaced all atoms randomly in $N=30$ independent structures with 0.03 \AA\ displacement amplitude and subtracted the force $\mathbf F_0$ of the undisplaced supercell computed with identical settings. The second- and third-order force constants were estimated simultaneously from the displacement-force data with the projector-based, space-group- and permutation-symmetry-adapted regression of \texttt{symfc} [Seko and Togo, Phys. Rev. B 110, 214302 (2024)] using a third-order pair cutoff of 5.0 \AA, which leaves 684 independent $\Phi_3$ and 405 independent $\Phi_2$ parameters against 5760 force components. Three-phonon linewidths and thermal conductivity were computed in the single-mode relaxation-time approximation with \texttt{phono3py} [Togo et al.] on $20\times20\times20$ $q$-meshes with the linear tetrahedron method; lifetimes are $\tau_\lambda=(4\pi\gamma_\lambda)^{-1}$ with $\gamma_\lambda$ the half-width of the phonon-phonon self energy in THz (full width $2\gamma_\lambda$).

## 2. Supplemental material: validation, convergence and error budget of $\Phi_2$ and $\Phi_3$

### 2.1 Supercell geometry and out-of-plane aliasing
In the primitive cell the three lattice vectors are 6.976, 6.976 and 7.805 \AA. A supercell with a single repetition along the third vector keeps only 2 of the 6 point operations (so that symmetry-adapted fitting is limited to cutoffs below 3.9 \AA) and cannot resolve phonons with a finite out-of-plane group velocity: in our 8-atom test cell the out-of-plane acoustic velocity vanished and $\kappa_{zz}$ was exactly zero. With the isotropic $2\times2\times2$ supercell the acoustic velocities (fits to the lowest three branches for $|q|<0.05$ \AA$^{-1}$) are 1.05/1.81/2.92 km/s along $x$, 1.10/1.77/2.92 km/s along $y$ and 1.11/1.11/2.15 km/s along $z$, and no imaginary modes are found along the $\Gamma$-M-K-$\Gamma$-Z path or on a $24^3$ mesh (Fig. 2). The velocities have not been compared with experiment.

### 2.2 Electronic k-mesh and the SCF noise floor
On the 8-atom proxy cell with the same random structures, $4\times4\times4$ and $6\times6\times6$ meshes (same reciprocal spacing as $2^3$ and $3^3$ on the 64-atom cell) differ by 0.07\% in $\Phi_3$ (0.03\% on the large elements) and 0.1\% in $\kappa$, whereas $2\times2\times2$ differs by 0.48\% and 2\%. On one rattled 64-atom structure the $2^3$ mesh differs from the best ($4\times4\times2$) by 0.24\% of the rms force (0.25 meV/\AA), against 0.04\% for $3^3$; the error sits mostly on iodine. Tightening EDIFF from $10^{-7}$ to $10^{-8}$ on structure 1 changes the forces by 2.1$\times10^{-5}$ eV/\AA\ rms (7.6$\times10^{-5}$ max), which is 0.3\% of the rms $\Phi_3$ force on that structure (6.6$\times10^{-3}$ eV/\AA). The $10^{-8}$ control did not converge within its 200 steps (energy jitter near $10^{-7}$ eV), so $10^{-7}$ is the practical floor. All 30 production runs and the reference converged within NELM = 150 (34 to 110 steps).

### 2.3 Cutoff selection, overfitting and the structure learning curve
Table 2 lists the cutoff ladder. With 24 training structures (4608 force components) and 6 held-out ones (1152 components), the unexplained anharmonic force $E={\rm rms}(F-F_2-F_3)/{\rm rms}(F-F_2)$ is 0.065 (training 0.046) at 5.0 \AA; $\Phi_3$ therefore removes 93.5\% of the rms and 99.57\% of the variance of the residual left by $\Phi_2$. Below 4.25 \AA\ the held-out error rises; from 4.25 \AA\ upward it changes by less than the resolution of six test structures (0.067 to 0.060), while the training error keeps falling, so the gap between training and held-out error widens from 0.015 at 4.25 \AA\ to 0.024 at 5.75 \AA. The learning curve (Fig. 1c) shows that $\kappa_{xx}$ for the 4.5 and 5.0 \AA\ cutoffs changes by -0.7\% and -1.0\% between $N=24$ and 30, whereas the 5.75 \AA\ result still rises (9.06, 9.62, 9.90 W/mK) and sits 8\% below the 5.0 \AA\ value at $N=30$. A plausible, but not demonstrated, mechanism is that regression noise $\delta\Phi_3$ in an under-determined fit enters the scattering rates through $|\Phi_3+\delta\Phi_3|^2$, whose expectation exceeds $|\Phi_3|^2$ and therefore lowers $\kappa$; fewer structures or more parameters enlarge this bias. We use 5.0 \AA, which at $N=30$ is within about 1\% of the 4.5 \AA\ result.

### 2.4 Brillouin-zone integration, isotopes and LBTE versus RTA
Table 4 lists $\kappa$ against the $q$-mesh. Going from $16^3$ to $20^3$ raises $\kappa_{xx}$ at 100 K by 1.8\% while $\kappa_{zz}$ is converged to 0.2\%. A fit of $\kappa_\infty-A/N^p$ gives $p\approx0.98$ for $\kappa_{xx}$ (close to 1, not 2) and an extrapolated $\kappa_{xx}$ that is 6.8\% above the $20^3$ value (fixed $p=2$: 2.3\%), so the in-plane RTA conductivity should be regarded as converged only to roughly 7\%. Natural-abundance isotope scattering lowers $\kappa$ by about 0.2\% at $16^3$. Solving the linearized BTE directly raises $\kappa_{xx}$ by 4.3 to 4.8\% ($8^3$) and 4.2 to 4.8\% ($12^3$), and $\kappa_{zz}$ by 2.1 to 2.5\% ($8^3$) and 2.9 to 3.3\% ($12^3$), relative to RTA on the same mesh at 100-300 K. The in-plane correction is mesh independent to within 0.1 percentage points, whereas the out-of-plane correction grows by about 0.8 points between $8^3$ and $12^3$, so the $12^3$ ratio is a lower bound for $\kappa_{zz}$ if the trend continues. Applying the $12^3$ ratios to the $20^3$ RTA values gives an estimated LBTE $\kappa_{xx}$ of 12.5/6.0/4.0 W/mK and $\kappa_{zz}$ of 3.86/1.84/1.22 W/mK at 100/200/300 K; this is an estimate, not a converged LBTE calculation, and it is not corrected for the remaining $q$-mesh error. These numbers concern $\kappa$ only; whether RTA lifetimes are adequate for a given downstream calculation (for example Gilbert damping) is a separate question that this check does not answer.

### 2.5 Comparison with experiment and literature
Our RTA $\kappa$ at 300 K is 3.82 W/mK in-plane and 1.18 W/mK out-of-plane for the low-temperature $R\bar3$ phase. Cui et al. (Phys. Rev. B 114, 094424) report 3.3 and 0.9 W/mK for the ferromagnetic high-temperature ($C2/m$) bulk and 2.9 and 0.8 W/mK for a spin-disordered phase (MTP + ShengBTE with iterative solution and a coherent contribution), and quote Gish et al. (ACS Nano 15, 10659) for 60-80 nm flakes: 4.4 $\pm$ 1.4 W/mK in-plane and 0.32 $\pm$ 0.11 W/mK cross-plane. Their cross-plane value is below ours; the authors attribute this to boundary and interface effects in finite flakes. Our mode-resolved lifetimes at 300 K agree with the digitized lifetimes of Cui et al. (Figs. 5d and 6c) below about 1 THz, where the cumulative $\kappa$ is built up, and in the 1-3.5 THz range are typically 2-4 times longer than the Fig. 6c medians and 2-7 times longer than the Fig. 5d medians, with similar factors in the 6-7.5 THz optical band (Fig. 3b). We have not established whether the plotted quantity in the reference is the scalar relaxation time $\tau^0$ or a direction-dependent iterative lifetime, nor the smearing used, and the two materials differ in stacking ($R\bar3$ versus $C2/m$), force-constant source and electronic-structure settings, so this comparison is qualitative.
[PLACEHOLDER, not verified: experimental coherent A$_{1g}$ phonon lifetimes (Gou et al., J. Mater. Chem. C 13, 3846 (2025)); far-infrared phonon linewidths (Tomarchio et al., Materials 16, 4909 (2023)); bulk $\kappa(T)$ experiment attributed to Liu et al., Phys. Rev. B 101, 205137 (2020) -- this citation could not be confirmed. None of these values appear in the figures.]

### 2.6 Limits of the lifetimes for downstream use
The lifetimes are intrinsic three-phonon (plus isotope) values for fixed ferromagnetic moments. They exclude spin-phonon coupling, four-phonon, boundary and defect scattering. At low temperature the phonon-phonon rates become very small (median acoustic lifetimes of order $10^3$ ps at 5-10 K), so other channels will normally dominate in a real sample.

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

