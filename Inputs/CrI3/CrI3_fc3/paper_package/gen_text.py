"""Generate manuscript_fc3_methods.md/.tex and tables from the data files. Run from FC3_from_PHONONS2.
Numbers come from: data/*.json, slurm logs, kappa-m202020.hdf5.  Constants below were extracted earlier from OUTCAR/INCAR/analysis outputs (source noted)."""
import glob, json, re
import numpy as np, h5py
D = "prod/paper_package/data/"; P = "prod/paper_package/"
facts = json.load(open(D + "fit_facts.json")); qx = json.load(open(D + "qmesh_extrapolation.json")); har = json.load(open(D + "harmonic_facts.json"))
kT = json.load(open(D + "kappa_T_20.json")); lbj = json.load(open(D + "lbte_from_logs.json"))["lbte"]

def parse(files, pat):
    out = {}
    for f in files:
        for l in open(f):
            m = re.match(pat, l.strip())
            if m: out[m.groups()[:-3]] = tuple(float(x) for x in m.groups()[-3:])
    return out
learn = parse(glob.glob("slurm-learn-*.out"), r"LEARN cut (\S+) N=(\d+) mesh8 T=(\d+) kappa\(xx,yy,zz\)= (\S+) (\S+) (\S+)")
prod = parse(glob.glob("slurm-prod-*.out"), r"PROD cut5.0 RTA thm mesh(\d+) T=(\d+) kappa\(xx,yy,zz\)= (\S+) (\S+) (\S+)")
iso = parse(glob.glob("slurm-prod-*.out"), r"PROD cut5.0 RTA\+isotope mesh(\d+) T=(\d+) kappa\(xx,yy,zz\)= (\S+) (\S+) (\S+)")
lb = {tuple(k.split("_")[:1]) + tuple(int(x) for x in k.split("_")[1:]): v for k, v in lbj.items()}
T3 = (100, 200, 300); kidx = {t: kT["T"].index(t) for t in T3}
k20 = {t: kT["noiso"][kidx[t]] for t in T3}
ratio = {}
for M in (8, 12):
    for t in T3:
        if ("lbte", M, t) in lb and ("rta", M, t) in lb:
            ratio[(M, t)] = (lb[("lbte", M, t)][0] / lb[("rta", M, t)][0], lb[("lbte", M, t)][2] / lb[("rta", M, t)][2])
def lbte_str(M, t, c):
    return "%.3f" % ratio[(M, t)][c] if (M, t) in ratio else "pending"
# lifetimes (20^3 RTA, irreducible q, weighted medians)
h = h5py.File("prod/kappa-m202020.hdf5"); fr = h["frequency"][:]; g = h["gamma"][:]; w = h["weight"][:]; Tt = list(h["temperature"][:])
W = np.repeat(w[:, None].astype(float), fr.shape[1], 1)
def wmed(x, ww, p=0.5):
    i = np.argsort(x); c = np.cumsum(ww[i]) / ww.sum(); return float(np.interp(p, c, x[i]))
tau = {}
for t in T3:
    gg = g[Tt.index(t)]
    for lab, m in (("ac", (fr < 2) & (gg > 0)), ("op", (fr >= 2) & (gg > 0))):
        x = 1 / (4 * np.pi * gg[m]); tau[(t, lab)] = (wmed(x, W[m]), wmed(x, W[m], .16), wmed(x, W[m], .84))
L = facts["ladder"]; cuts = sorted(L, key=float)
v = har["velocities_km_s"]
fmt = lambda x: "%.3f" % x

# ------------------------------------------------------------------ tables
def tab_md(head, rows): return "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n"
def tab_tex(head, rows, cap, label, colfmt):
    return ("\\begin{table}[h]\n\\centering\n\\caption{%s}\n\\label{%s}\n\\resizebox{\\ifdim\\width>\\textwidth\\textwidth\\else\\width\\fi}{!}{\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
            % (cap, label, colfmt, " & ".join(head), " \\\\\n".join(" & ".join(r) for r in rows)))
budget = [
 ["SCF tolerance (EDIFF 1e-7 vs 1e-8, structure 1)", "rms $\\Delta F$ = 2.1e-5 eV/\\AA\\ (max 7.6e-5)", "0.3\\% of rms $\\Phi_3$ force (6.6e-3 eV/\\AA); control did not reach 1e-8 within 200 steps"],
 ["Electronic k-mesh, 8-atom proxy ($4^3$ vs $6^3$)", "$\\Delta\\Phi_3$ / $\\kappa$", "0.07\\% / 0.1\\%"],
 ["Electronic k-mesh, 64-atom rattled cell ($2^3$ vs best of $3^3$, $4\\times4\\times2$)", "rms $\\Delta F$", "0.24\\% of rms F (0.25 meV/\\AA); $3^3$: 0.04\\%"],
 ["fc$_3$ cutoff (4.5 vs 5.0 \\AA, $N=30$)", "$\\kappa_{xx}$, 100/200/300 K", "%.1f / %.1f / %.1f \\%%" % tuple(100 * (learn[("4.50", "30", str(t))][0] / learn[("5.00", "30", str(t))][0] - 1) for t in T3)],
 ["Structure sampling ($N=24\\to30$, 5.0 \\AA)", "$\\kappa_{xx}$, 100/200/300 K", "%.1f / %.1f / %.1f \\%%" % tuple(100 * (learn[("5.00", "30", str(t))][0] / learn[("5.00", "24", str(t))][0] - 1) for t in T3)],
 ["Unexplained anharmonic force (held-out)", "$E$ at 5.0 \\AA", "%.3f (training %.3f)" % (L["5.0"]["E_test"], L["5.0"]["E_train"])],
 ["$q$-mesh ($16^3\\to20^3$)", "$\\kappa_{xx}$ / $\\kappa_{zz}$ at 100 K", "%+.1f\\%% / %+.1f\\%%" % (100 * (prod[("20", "100")][0] / prod[("16", "100")][0] - 1), 100 * (prod[("20", "100")][2] / prod[("16", "100")][2] - 1))],
 ["$q$-mesh extrapolation, $\\kappa_\\infty-A/N^p$ (100 K)", "$\\kappa_{xx}$: $p=%.2f$; $\\kappa_{zz}$: $p=%.1f$" % (qx["100_xx"]["p"], qx["100_zz"]["p"]), "$\\kappa_{xx}$ %+.1f\\%%, $\\kappa_{zz}$ %+.1f\\%% relative to $20^3$" % (100 * (qx["100_xx"]["kinf_free"] / qx["100_xx"]["k20"] - 1), 100 * (qx["100_zz"]["kinf_free"] / qx["100_zz"]["k20"] - 1))],
 ["Natural-abundance isotopes ($16^3$)", "$\\kappa_{xx}$, 100 K", "%.1f\\%%" % (100 * (iso[("16", "100")][0] / prod[("16", "100")][0] - 1))],
 ["LBTE vs RTA ($8^3$ / $12^3$)", "$\\kappa_{xx}$ / $\\kappa_{zz}$, 100--300 K", " / ".join("%+.1f to %+.1f\\%% / %+.1f to %+.1f\\%%" % (100 * (min(ratio[(M, t)][0] for t in T3) - 1), 100 * (max(ratio[(M, t)][0] for t in T3) - 1), 100 * (min(ratio[(M, t)][1] for t in T3) - 1), 100 * (max(ratio[(M, t)][1] for t in T3) - 1)) for M in (8, 12))],
]
not_assessed = ("Not assessed: sensitivity to LASPH (unset, default .FALSE.), ENCUT (400 eV), Hubbard $U$, exchange-correlation functional and displacement amplitude at 64 atoms; "
                "four-phonon, spin-phonon, boundary and defect scattering; magnetic-temperature dependence of the force constants.")
ladder_rows = [[c, str(L[c]["basis_dims"]["3"]), fmt(L[c]["E_train"]), fmt(L[c]["E_test"])] +
               [("%.2f" % learn[("%.2f" % float(c), str(n), "100")][0]) if ("%.2f" % float(c), str(n), "100") in learn else "--" for n in (12, 18, 24, 30)] for c in cuts]
ladder_head = ["fc$_3$ cutoff (\\AA)", "fc$_3$ params", "$E$ train", "$E$ held-out", "$\\kappa_{xx}$ $N$=12", "$N$=18", "$N$=24", "$N$=30"]
final_rows = []
for t in T3:
    final_rows.append(["%d" % t, "%.2f" % k20[t][0], "%.2f" % k20[t][2], lbte_str(8, t, 0) + " / " + lbte_str(8, t, 1), lbte_str(12, t, 0) + " / " + lbte_str(12, t, 1),
                       "%.1f [%.1f--%.1f]" % tau[(t, "ac")], "%.1f [%.1f--%.1f]" % tau[(t, "op")]])
final_head = ["T (K)", "$\\kappa_{xx}$ RTA $20^3$", "$\\kappa_{zz}$ RTA $20^3$", "LBTE/RTA $8^3$ (xx / zz)", "LBTE/RTA $12^3$ (xx / zz)", "median $\\tau$ acoustic (ps)", "median $\\tau$ optical (ps)"]

# ------------------------------------------------------------------ prose
Lc5 = L["5.0"]; Lc575 = L["5.75"]
md = f"""# First-principles anharmonic force constants and phonon lifetimes of bulk CrI$_3$ (methods and supplemental text)

*Generated from the files in this directory; every number below is taken from the stored outputs. Items in [BRACKETS] are not yet verified or are pending.*

## 1. Main-text methods subsection: First-Principles Anharmonic Force Constants and Phonon Lifetimes

We study the low-temperature ferromagnetic rhombohedral phase of bulk CrI$_3$ (space group $R\\bar 3$, No. 148). The relaxed structure was symmetrized exactly (atoms moved by at most 0.001 \\AA) so that the 8-atom primitive cell (lattice vectors 6.976, 6.976 and 7.805 \\AA, angles 63.46$^\\circ$, 63.46$^\\circ$, 60$^\\circ$, volume 281.79 \\AA$^3$) retains its 6 point operations. Force constants were computed in an isotropic $2\\times2\\times2$ supercell of this cell (64 atoms, volume 2254.35 \\AA$^3$, 48 space-group operations). The shortest lattice vector of this supercell is 13.95 \\AA, so the inscribed sphere of its Wigner-Seitz cell has radius 6.98 \\AA; a $2\\times2\\times1$ supercell would have had 3.90 \\AA and a single layer period, which aliases the interlayer coupling. Forces were obtained with noncollinear DFT+$U$ with spin-orbit coupling in VASP 5.4.4 (PAW-PBE, plane-wave cutoff 400 eV, Dudarev $U_{{\\rm eff}}=3$ eV on Cr $3d$, DFT-D3 with \\texttt{{IVDW = 11}}, Gaussian smearing 0.05 eV, $\\Gamma$-centred $2\\times2\\times2$ $k$-mesh, SCF tolerance $10^{{-7}}$ eV), with Cr moments initialized ferromagnetically at 3 $\\mu_B$ (total moment of the undisplaced supercell 48.59 $\\mu_B$). We displaced all atoms randomly in $N=30$ independent structures with 0.03 \\AA\\ displacement amplitude and subtracted the force $\\mathbf F_0$ of the undisplaced supercell computed with identical settings. The second- and third-order force constants were estimated simultaneously from the displacement-force data with the projector-based, space-group- and permutation-symmetry-adapted regression of \\texttt{{symfc}} [Seko and Togo, Phys. Rev. B 110, 214302 (2024)] using a third-order pair cutoff of 5.0 \\AA, which leaves {facts['production']['5.0']['basis_dims']['3']} independent $\\Phi_3$ and {facts['production']['5.0']['basis_dims']['2']} independent $\\Phi_2$ parameters against {facts['production']['5.0']['n_force_components']} force components. Three-phonon linewidths and thermal conductivity were computed in the single-mode relaxation-time approximation with \\texttt{{phono3py}} [Togo et al.] on $20\\times20\\times20$ $q$-meshes with the linear tetrahedron method; lifetimes are $\\tau_\\lambda=(4\\pi\\gamma_\\lambda)^{{-1}}$ with $\\gamma_\\lambda$ the half-width of the phonon-phonon self energy in THz (full width $2\\gamma_\\lambda$).

## 2. Supplemental material: validation, convergence and error budget of $\\Phi_2$ and $\\Phi_3$

### 2.1 Supercell geometry and out-of-plane aliasing
In the primitive cell the three lattice vectors are 6.976, 6.976 and 7.805 \\AA. A supercell with a single repetition along the third vector keeps only 2 of the 6 point operations (so that symmetry-adapted fitting is limited to cutoffs below 3.9 \\AA) and cannot resolve phonons with a finite out-of-plane group velocity: in our 8-atom test cell the out-of-plane acoustic velocity vanished and $\\kappa_{{zz}}$ was exactly zero. With the isotropic $2\\times2\\times2$ supercell the acoustic velocities (fits to the lowest three branches for $|q|<0.05$ \\AA$^{{-1}}$) are {v['x'][0]:.2f}/{v['x'][1]:.2f}/{v['x'][2]:.2f} km/s along $x$, {v['y'][0]:.2f}/{v['y'][1]:.2f}/{v['y'][2]:.2f} km/s along $y$ and {v['z'][0]:.2f}/{v['z'][1]:.2f}/{v['z'][2]:.2f} km/s along $z$, and no imaginary modes are found along the $\\Gamma$-M-K-$\\Gamma$-Z path or on a $24^3$ mesh (Fig. 2). The velocities have not been compared with experiment.

### 2.2 Electronic k-mesh and the SCF noise floor
On the 8-atom proxy cell with the same random structures, $4\\times4\\times4$ and $6\\times6\\times6$ meshes (same reciprocal spacing as $2^3$ and $3^3$ on the 64-atom cell) differ by 0.07\\% in $\\Phi_3$ (0.03\\% on the large elements) and 0.1\\% in $\\kappa$, whereas $2\\times2\\times2$ differs by 0.48\\% and 2\\%. On one rattled 64-atom structure the $2^3$ mesh differs from the best ($4\\times4\\times2$) by 0.24\\% of the rms force (0.25 meV/\\AA), against 0.04\\% for $3^3$; the error sits mostly on iodine. Tightening EDIFF from $10^{{-7}}$ to $10^{{-8}}$ on structure 1 changes the forces by 2.1$\\times10^{{-5}}$ eV/\\AA\\ rms (7.6$\\times10^{{-5}}$ max), which is 0.3\\% of the rms $\\Phi_3$ force on that structure (6.6$\\times10^{{-3}}$ eV/\\AA). The $10^{{-8}}$ control did not converge within its 200 steps (energy jitter near $10^{{-7}}$ eV), so $10^{{-7}}$ is the practical floor. All 30 production runs and the reference converged within NELM = 150 (34 to 110 steps).

### 2.3 Cutoff selection, overfitting and the structure learning curve
Table 2 lists the cutoff ladder. With 24 training structures (4608 force components) and 6 held-out ones (1152 components), the unexplained anharmonic force $E={{\\rm rms}}(F-F_2-F_3)/{{\\rm rms}}(F-F_2)$ is {Lc5['E_test']:.3f} (training {Lc5['E_train']:.3f}) at 5.0 \\AA; $\\Phi_3$ therefore removes {100*(1-Lc5['E_test']):.1f}\\% of the rms and {100*(1-Lc5['E_test']**2):.2f}\\% of the variance of the residual left by $\\Phi_2$. Below 4.25 \\AA\\ the held-out error rises; from 4.25 \\AA\\ upward it changes by less than the resolution of six test structures ({L['4.25']['E_test']:.3f} to {Lc575['E_test']:.3f}), while the training error keeps falling, so the gap between training and held-out error widens from {L['4.25']['E_test']-L['4.25']['E_train']:.3f} at 4.25 \\AA\\ to {Lc575['E_test']-Lc575['E_train']:.3f} at 5.75 \\AA. The learning curve (Fig. 1c) shows that $\\kappa_{{xx}}$ for the 4.5 and 5.0 \\AA\\ cutoffs changes by {100*(learn[('4.50','30','100')][0]/learn[('4.50','24','100')][0]-1):.1f}\\% and {100*(learn[('5.00','30','100')][0]/learn[('5.00','24','100')][0]-1):.1f}\\% between $N=24$ and 30, whereas the 5.75 \\AA\\ result still rises ({learn[('5.75','18','100')][0]:.2f}, {learn[('5.75','24','100')][0]:.2f}, {learn[('5.75','30','100')][0]:.2f} W/mK) and sits {100*(1-learn[('5.75','30','100')][0]/learn[('5.00','30','100')][0]):.0f}\\% below the 5.0 \\AA\\ value at $N=30$. A plausible, but not demonstrated, mechanism is that regression noise $\\delta\\Phi_3$ in an under-determined fit enters the scattering rates through $|\\Phi_3+\\delta\\Phi_3|^2$, whose expectation exceeds $|\\Phi_3|^2$ and therefore lowers $\\kappa$; fewer structures or more parameters enlarge this bias. We use 5.0 \\AA, which at $N=30$ is within about 1\\% of the 4.5 \\AA\\ result.

### 2.4 Brillouin-zone integration, isotopes and LBTE versus RTA
Table 4 lists $\\kappa$ against the $q$-mesh. Going from $16^3$ to $20^3$ raises $\\kappa_{{xx}}$ at 100 K by {100*(prod[('20','100')][0]/prod[('16','100')][0]-1):.1f}\\% while $\\kappa_{{zz}}$ is converged to {abs(100*(prod[('20','100')][2]/prod[('16','100')][2]-1)):.1f}\\%. A fit of $\\kappa_\\infty-A/N^p$ gives $p\\approx{qx['100_xx']['p']:.2f}$ for $\\kappa_{{xx}}$ (close to 1, not 2) and an extrapolated $\\kappa_{{xx}}$ that is {100*(qx['100_xx']['kinf_free']/qx['100_xx']['k20']-1):.1f}\\% above the $20^3$ value (fixed $p=2$: {100*(qx['100_xx']['kinf_invN2']/qx['100_xx']['k20']-1):.1f}\\%), so the in-plane RTA conductivity should be regarded as converged only to roughly 7\\%. Natural-abundance isotope scattering lowers $\\kappa$ by about 0.2\\% at $16^3$. Solving the linearized BTE directly raises $\\kappa_{{xx}}$ by {100*(min(ratio[(8,t)][0] for t in T3)-1):.1f} to {100*(max(ratio[(8,t)][0] for t in T3)-1):.1f}\\% ($8^3$) and {100*(min(ratio[(12,t)][0] for t in T3)-1):.1f} to {100*(max(ratio[(12,t)][0] for t in T3)-1):.1f}\\% ($12^3$), and $\\kappa_{{zz}}$ by {100*(min(ratio[(8,t)][1] for t in T3)-1):.1f} to {100*(max(ratio[(8,t)][1] for t in T3)-1):.1f}\\% ($8^3$) and {100*(min(ratio[(12,t)][1] for t in T3)-1):.1f} to {100*(max(ratio[(12,t)][1] for t in T3)-1):.1f}\\% ($12^3$), relative to RTA on the same mesh at 100-300 K. The in-plane correction is mesh independent to within 0.1 percentage points, whereas the out-of-plane correction grows by about 0.8 points between $8^3$ and $12^3$, so the $12^3$ ratio is a lower bound for $\\kappa_{{zz}}$ if the trend continues. Applying the $12^3$ ratios to the $20^3$ RTA values gives an estimated LBTE $\\kappa_{{xx}}$ of {k20[100][0]*ratio[(12,100)][0]:.1f}/{k20[200][0]*ratio[(12,200)][0]:.1f}/{k20[300][0]*ratio[(12,300)][0]:.1f} W/mK and $\\kappa_{{zz}}$ of {k20[100][2]*ratio[(12,100)][1]:.2f}/{k20[200][2]*ratio[(12,200)][1]:.2f}/{k20[300][2]*ratio[(12,300)][1]:.2f} W/mK at 100/200/300 K; this is an estimate, not a converged LBTE calculation, and it is not corrected for the remaining $q$-mesh error. These numbers concern $\\kappa$ only; whether RTA lifetimes are adequate for a given downstream calculation (for example Gilbert damping) is a separate question that this check does not answer.

### 2.5 Comparison with experiment and literature
Our RTA $\\kappa$ at 300 K is {k20[300][0]:.2f} W/mK in-plane and {k20[300][2]:.2f} W/mK out-of-plane for the low-temperature $R\\bar3$ phase. Cui et al. (Phys. Rev. B 114, 094424) report 3.3 and 0.9 W/mK for the ferromagnetic high-temperature ($C2/m$) bulk and 2.9 and 0.8 W/mK for a spin-disordered phase (MTP + ShengBTE with iterative solution and a coherent contribution), and quote Gish et al. (ACS Nano 15, 10659) for 60-80 nm flakes: 4.4 $\\pm$ 1.4 W/mK in-plane and 0.32 $\\pm$ 0.11 W/mK cross-plane. Their cross-plane value is below ours; the authors attribute this to boundary and interface effects in finite flakes. Our mode-resolved lifetimes at 300 K agree with the digitized lifetimes of Cui et al. (Figs. 5d and 6c) below about 1 THz, where the cumulative $\\kappa$ is built up, and in the 1-3.5 THz range are typically 2-4 times longer than the Fig. 6c medians and 2-7 times longer than the Fig. 5d medians, with similar factors in the 6-7.5 THz optical band (Fig. 3b). We have not established whether the plotted quantity in the reference is the scalar relaxation time $\\tau^0$ or a direction-dependent iterative lifetime, nor the smearing used, and the two materials differ in stacking ($R\\bar3$ versus $C2/m$), force-constant source and electronic-structure settings, so this comparison is qualitative.
[PLACEHOLDER, not verified: experimental coherent A$_{{1g}}$ phonon lifetimes (Gou et al., J. Mater. Chem. C 13, 3846 (2025)); far-infrared phonon linewidths (Tomarchio et al., Materials 16, 4909 (2023)); bulk $\\kappa(T)$ experiment attributed to Liu et al., Phys. Rev. B 101, 205137 (2020) -- this citation could not be confirmed. None of these values appear in the figures.]

### 2.6 Limits of the lifetimes for downstream use
The lifetimes are intrinsic three-phonon (plus isotope) values for fixed ferromagnetic moments. They exclude spin-phonon coupling, four-phonon, boundary and defect scattering. At low temperature the phonon-phonon rates become very small (median acoustic lifetimes of order $10^3$ ps at 5-10 K), so other channels will normally dominate in a real sample.

## 3. Summary tables

**Table 1: error budget**

{tab_md(['Source', 'Metric', 'Effect'], [[r[0].replace('\\AA', 'Å'), r[1].replace('\\AA', 'Å'), r[2].replace('\\AA', 'Å').replace('\\%', '%')] for r in budget])}
{not_assessed}

**Table 2: cutoff ladder and learning curve** (parameters and errors from the 24-structure fits; $\\kappa_{{xx}}$ in W/mK at 100 K on the $8^3$ mesh)

{tab_md([x.replace('\\AA','Å') for x in ladder_head], ladder_rows)}
**Table 3: final results at 5.0 Å (30 structures)**, lifetimes: median [16-84 percentile] over all modes at the $20^3$ mesh, acoustic below and optical above 2 THz. LBTE/RTA ratios are for the mesh indicated.

{tab_md([x.replace('\\AA','Å') for x in final_head], final_rows)}
**Table 4: $q$-mesh convergence of RTA $\\kappa$ (W/mK), 5.0 Å**

{tab_md(['T (K)', 'component', '8³', '12³', '16³', '20³', 'extrapolated κ∞ (free p)'], [[str(t), c, *["%.3f" % (learn[('5.00','30',str(t))][0 if c=='xx' else 2] if m == 8 else prod[(str(m), str(t))][0 if c=='xx' else 2]) for m in (8,12,16,20)], "%.3f" % qx['%d_%s' % (t, c)]['kinf_free']] for t in T3 for c in ('xx','zz')])}
"""
md = md.replace("Å\\ ", "Å ")
open(P + "manuscript_fc3_methods.md", "w").write(md)

# ---- LaTeX: convert the same prose
body = md
body = re.sub(r"^\*Generated.*\n", "", body, flags=re.M)
body = body.replace("### ", "\\subsection{").replace("## ", "\\section{").replace("# First-principles", "% title\nFirst-principles")
body = re.sub(r"^(\\(?:sub)?section\{.*)$", r"\1}", body, flags=re.M)
body = body.replace("Å", "\\AA{}").replace("\\%", "%").replace("%", "\\%")
body = re.sub(r"\*\*(Table[^*]*)\*\*", r"\\paragraph{\1}", body)
# drop markdown tables (replaced with booktabs below)
body = re.sub(r"\|.*\|\n(?:\|.*\|\n)*", "", body)
tex_tables = (tab_tex(["Source", "Metric", "Effect"], budget, "Error budget for $\\Phi_2$, $\\Phi_3$ and $\\kappa$. " + not_assessed, "tab:budget", "p{5cm}p{4cm}p{5cm}") + "\n" +
              tab_tex(ladder_head, ladder_rows, "Cutoff ladder (24-structure fits) and learning curve; $\\kappa_{xx}$ in W/mK at 100 K, $8^3$ mesh.", "tab:ladder", "rrrrrrrr") + "\n" +
              tab_tex(final_head, final_rows, "Final results at 5.0 \\AA\\ (30 structures); lifetimes are medians [16--84 percentile] over modes at $20^3$ (acoustic $<2$ THz, optical $>2$ THz).", "tab:final", "rrrrrrr"))
tex = ("\\documentclass[11pt]{article}\n\\usepackage[utf8]{inputenc}\n\\usepackage{amsmath,booktabs,graphicx}\n\\usepackage[margin=2.2cm]{geometry}\n\\begin{document}\n" +
       body.replace("\\paragraph{Table", "\\noindent\\textbf{Table").replace("\\paragraph{", "\\noindent\\textbf{") + "\n\\section*{Tables}\n" + tex_tables + "\n\\end{document}\n")
tex = tex.replace("\\% title\n", "\\title{First-principles anharmonic force constants and phonon lifetimes of bulk CrI$_3$: methods and supplement}\\date{}\\maketitle\n", 1)
tex = tex.replace("\\section{1. ", "\\section{").replace("\\section{2. ", "\\section{").replace("\\section{3. ", "\\section{").replace("\\subsection{2.", "\\subsection{")
tex = re.sub(r"\\subsection\{\d\.\d ", r"\\subsection{", tex)
tex = tex.replace("[PLACEHOLDER", "\\textbf{[PLACEHOLDER").replace("None of these values appear in the figures.]", "None of these values appear in the figures.]}")
open(P + "manuscript_fc3_methods.tex", "w").write(tex)
open(P + "tables.md", "w").write(md[md.index("## 3. Summary tables"):])
open(P + "tables.tex", "w").write(tex_tables)
print("written; ratios 12^3 available:", sorted(k for k in ratio if k[0] == 12))
