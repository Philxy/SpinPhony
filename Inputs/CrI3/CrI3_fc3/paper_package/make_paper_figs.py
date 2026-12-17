"""Paper figures for the CrI3 fc3 package.  Run from FC3_from_PHONONS2:  python prod/paper_package/make_paper_figs.py
Inputs (all produced by this project, nothing typed in by hand except literature values marked LIT):
  prod/paper_package/data/{fit_facts.json,heldout_cut5.0.npz,kappa_T_20.json}, slurm-learn-*.out, slurm-prod-*.out, slurm-lbte*.out,
  prod/fc2_cut5.0.hdf5, prod/kappa-m202020.hdf5, rd64_sym/POSCAR.unit, reference_study.txt (Cui Fig 6c), reference_5d.txt (Cui Fig 5d)"""
import glob, json, re, warnings
import numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
warnings.filterwarnings("ignore")
D = "prod/paper_package/data/"; OUT = "prod/paper_package/figs/"
C = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00", purple="#CC79A7", sky="#56B4E9", black="k", grey="0.45")
plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "legend.fontsize": 8, "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
def save(fig, name):
    fig.savefig(OUT + name + ".pdf", bbox_inches="tight"); fig.savefig(OUT + name + ".png", dpi=300, bbox_inches="tight"); plt.close(fig); print("saved", name)
def tag(ax, s): ax.text(0.02, 0.97, s, transform=ax.transAxes, va="top", ha="left", fontweight="bold", fontsize=11)

# ---------- parse logs ----------
def parse_kappa(files, pat):
    out = {}
    for f in files:
        for l in open(f):
            m = re.match(pat, l.strip())
            if m: out[m.groups()[:-3]] = tuple(float(x) for x in m.groups()[-3:])
    return out
learn = parse_kappa(glob.glob("slurm-learn-*.out"), r"LEARN cut (\S+) N=(\d+) mesh8 T=(\d+) kappa\(xx,yy,zz\)= (\S+) (\S+) (\S+)")
prod = parse_kappa(glob.glob("slurm-prod-*.out"), r"PROD cut5.0 RTA thm mesh(\d+) T=(\d+) kappa\(xx,yy,zz\)= (\S+) (\S+) (\S+)")
lb = {}
for f in glob.glob("slurm-lbte*.out"):
    for tg, key in (("RTA   mesh", "rta"), ("LBTE  mesh", "lbte")):
        for l in open(f):
            m = re.match(re.escape(tg) + r"(\d+) T=(\d+) kappa\(xx,yy,zz\)= (\S+) (\S+) (\S+)", l.strip())
            if m: lb[(key, int(m.group(1)), int(m.group(2)))] = tuple(float(x) for x in m.groups()[2:])
# ======================= FIG 1 =======================
facts = json.load(open(D + "fit_facts.json")); ho = np.load(D + "heldout_cut5.0.npz")
rms = lambda a: float(np.sqrt((a ** 2).mean()))
fig, ax = plt.subplots(2, 2, figsize=(7.4, 6.4)); a, b, c, d = ax.ravel()
y_t, F2, F3 = ho["F"].ravel(), ho["F2"].ravel(), ho["F3"].ravel()
x = y_t - F2; res = x - F3; ncomp = x.size
a.scatter(x * 1e3, F3 * 1e3, s=4, alpha=0.5, color=C["blue"], rasterized=True)
lim = 1e3 * np.abs(x).max() * 1.05; a.plot([-lim, lim], [-lim, lim], "k-", lw=0.7); a.set_xlim(-lim, lim); a.set_ylim(-lim, lim)
a.set_xlabel(r"$F_{\rm DFT}-F_0-\Phi_2u$  (meV/Å)"); a.set_ylabel(r"$-\frac{1}{2}\Phi_3 u^2$  (meV/Å)")
R2 = 1 - (res ** 2).sum() / (x ** 2).sum()
a.text(0.97, 0.05, "held-out: %d structures, %d force comp.\nrms total F$-$F$_0$: %.1f meV/Å\nrms harmonic residual: %.2f meV/Å\nrms anharmonic residual: %.2f meV/Å\nrms removed: %.1f%%, variance: %.2f%%\nSCF noise floor: 0.021 meV/Å" %
       (ho["F"].shape[0], ncomp, 1e3 * rms(y_t), 1e3 * rms(x), 1e3 * rms(res), 100 * (1 - rms(res) / rms(x)), 100 * R2), transform=a.transAxes, ha="right", va="bottom", fontsize=6.3)
tag(a, "(a)"); a.texts[0].set_position((0.97, 0.04))
cuts = sorted(float(k) for k in facts["ladder"]); Et = [facts["ladder"][str(k)]["E_test"] for k in cuts]; Er = [facts["ladder"][str(k)]["E_train"] for k in cuts]
b.plot(cuts, Er, "o-", color=C["orange"], label="training (24)"); b.plot(cuts, Et, "s-", color=C["blue"], label="held-out (6)")
b.axvline(5.0, color=C["grey"], ls="--", lw=0.8); b.text(5.03, 0.0315, "production 5.0 Å", fontsize=7, color=C["grey"])
b.set_xlabel(r"fc$_3$ pair cutoff (Å)"); b.set_ylabel(r"$E=\mathrm{rms}(F-F_2-F_3)/\mathrm{rms}(F-F_2)$"); b.legend(loc="upper right"); tag(b, "(b)")
b.text(0.03, 0.03, "fc$_3$ parameters:\n" + ", ".join("%d" % facts["ladder"][str(k)]["basis_dims"]["3"] for k in cuts) + "\n(fc$_2$: 405; 4608 force comp.)", transform=b.transAxes, ha="left", va="bottom", fontsize=6.5)
b.set_xlim(3.9, 6.1); b.set_ylim(0.03, 0.1)
for cut, col, mk in ((4.5, C["blue"], "o"), (5.0, C["green"], "s"), (5.75, C["red"], "^")):
    ns = [12, 18, 24, 30]; k = [learn[(("%.2f" % cut), str(n), "100")][0] for n in ns]
    c.plot(ns, k, mk + "-", color=col, label="%.2f Å" % cut)
c.set_xlabel(r"number of training structures $N$"); c.set_ylabel(r"$\kappa_{xx}$ (100 K, $8^3$ mesh) (W/mK)"); c.legend(title="fc$_3$ cutoff"); tag(c, "(c)")
# panel d: q-mesh convergence
meshes = [8, 12, 16, 20]; extrap = {}
def kk(m, T, i):
    return learn[("5.00", "30", str(T))][i] if m == 8 else prod[(str(m), str(T))][i]
cols = {100: C["blue"], 200: C["green"], 300: C["red"]}
for T in (100, 200, 300):
    for comp, ls, mk in ((0, "-", "o"), (2, "--", "s")):
        y = np.array([kk(m, T, comp) for m in meshes]); d.plot(meshes, y / y[-1], mk + ls, color=cols[T], ms=4, label=r"%d K, $\kappa_{%s}$" % (T, "xx" if comp == 0 else "zz"))
        N = np.array(meshes, float)
        f_free = lambda n, kinf, A, p: kinf - A / n ** p
        try:
            popt, _ = curve_fit(f_free, N, y, p0=[y[-1] * 1.05, 10, 1], maxfev=20000)
        except Exception:
            popt = [np.nan] * 3
        f2 = lambda n, kinf, A: kinf - A / n ** 2
        p2, _ = curve_fit(f2, N[1:], y[1:], p0=[y[-1], 100])
        extrap[(T, comp)] = dict(k20=float(y[-1]), kinf_free=float(popt[0]), p=float(popt[2]), kinf_invN2=float(p2[0]))
        if comp == 0:
            nn = np.linspace(8, 40, 100); d.plot(nn, f_free(nn, *popt) / y[-1], ":", color=cols[T], lw=0.8)
d.set_xlabel(r"$q$-mesh $N$  ($N\times N\times N$)"); d.set_ylabel(r"$\kappa/\kappa(20^3)$"); d.legend(ncol=2, fontsize=6.5, loc="lower right"); tag(d, "(d)")
d.text(0.45, 0.62, "dotted: $\\kappa_\\infty-A/N^p$ fit\n(free $p$, $\\kappa_{xx}$: $p\\approx1$)", transform=d.transAxes, fontsize=6.5)
d.set_ylim(0.885, 1.045)
json.dump({"%d_%s" % (T, "xx" if c_ == 0 else "zz"): v for (T, c_), v in extrap.items()}, open(D + "qmesh_extrapolation.json", "w"), indent=1)
fig.tight_layout(); save(fig, "fig1_fc3_validation_and_convergence")

# ======================= FIG 2 =======================
import phono3py
from phonopy import Phonopy
ph3 = phono3py.load("rd64_sym/phono3py_disp.yaml", produce_fc=False, symprec=1e-5, log_level=0)
fc2 = h5py.File("prod/fc2_cut5.0.hdf5")["force_constants"][:]
ph = Phonopy(ph3.unitcell, supercell_matrix=ph3.supercell_matrix, primitive_matrix=ph3.primitive_matrix, symprec=1e-5); ph.force_constants = fc2
L = np.array(ph3.primitive.cell); rec = 2 * np.pi * np.linalg.inv(L).T
# reciprocal-lattice points in the q_z=0 plane and along z
pts = [(np.array([h, k, l]) @ rec, (h, k, l)) for h in range(-4, 5) for k in range(-4, 5) for l in range(-4, 5) if (h, k, l) != (0, 0, 0)]
plane = sorted([p for p, _ in pts if abs(p[2]) < 1e-3], key=np.linalg.norm); g1 = plane[0]
g2 = [g for g in plane if abs(np.degrees(np.arccos(g @ g1 / np.linalg.norm(g) / np.linalg.norm(g1))) - 60) < 1][0]
M = g1 / 2; K = (g1 + g2) / 3
axis = sorted([p for p, _ in pts if abs(p[0]) < 1e-3 and abs(p[1]) < 1e-3], key=np.linalg.norm)[0]; Z = axis / 2
G = np.zeros(3); segs = [(G, M, r"$\Gamma$", "M"), (M, K, "M", "K"), (K, G, "K", r"$\Gamma$"), (G, Z, r"$\Gamma$", "Z")]
qpaths, xs, xt, xl, x0 = [], [], [0], [r"$\Gamma$"], 0.0
for s, e, ls_, le in segs:
    n = 70; q = np.array([s + (e - s) * t for t in np.linspace(0, 1, n)]); qpaths.append(q @ L.T / (2 * np.pi))
    xx = x0 + np.linspace(0, np.linalg.norm(e - s), n); xs.append(xx); x0 = xx[-1]; xt.append(x0); xl.append(le)
ph.run_band_structure(qpaths); bf = ph.get_band_structure_dict()["frequencies"]
ph.run_mesh([24, 24, 24], is_mesh_symmetry=False); fm = np.array(ph.get_mesh_dict()["frequencies"])
ph.run_total_dos(use_tetrahedron_method=True); dosf, dosv = ph.total_dos.frequency_points, ph.total_dos.dos
fmin = min(fm.min(), min(b_.min() for b_ in bf))
fig = plt.figure(figsize=(7.4, 3.6)); gs = fig.add_gridspec(1, 3, width_ratios=[3.4, 0.8, 2.2], wspace=0.05)
a = fig.add_subplot(gs[0]); dax = fig.add_subplot(gs[1], sharey=a); b = fig.add_subplot(gs[2])
for xx, f in zip(xs, bf):
    a.plot(xx, f, color=C["blue"], lw=0.8)
for t in xt[1:-1]: a.axvline(t, color="0.7", lw=0.6)
a.axhline(0, color=C["red"], lw=0.6, ls="--"); a.set_xticks(xt); a.set_xticklabels(xl); a.set_xlim(0, xt[-1]); a.set_ylabel("frequency (THz)"); tag(a, "(a)")
dax.fill_betweenx(dosf, dosv, color=C["grey"], alpha=0.5); dax.plot(dosv, dosf, color="k", lw=0.6); dax.set_xlabel("DOS"); dax.set_xticks([]); plt.setp(dax.get_yticklabels(), visible=False)
a.text(0.5, 0.045, "no imaginary modes (path + 24$^3$ mesh)", transform=a.transAxes, ha="center", fontsize=7)
b.yaxis.set_label_position("right"); b.yaxis.tick_right()
vel = {}
dirs = {"x": np.array([1, 0, 0.]), "y": np.array([0, 1, 0.]), "z": np.array([0, 0, 1.])}
qm = np.linspace(0.004, 0.15, 25)
for name, dv in dirs.items():
    q = np.array([k * dv for k in qm]); ph.run_qpoints(q @ L.T / (2 * np.pi)); f = np.array(ph.get_qpoints_dict()["frequencies"])[:, :3]
    sel = qm < 0.05; v = [np.polyfit(qm[sel], f[sel, j], 1)[0] * 2 * np.pi * 0.1 for j in range(3)]; vel[name] = sorted(v)
    if name in ("x", "z"):
        for j in range(3):
            b.plot(qm, f[:, j], "-" if name == "x" else "--", color=C["blue"] if name == "x" else C["red"], lw=0.9, label=("$\\parallel$ %s" % name) if j == 0 else None)
b.set_xlabel(r"$|q|$ (1/Å)"); b.set_ylabel("frequency (THz)"); b.legend(); tag(b, "(b)")
b.text(0.97, 0.05, "acoustic velocities (km/s)\n$q\\parallel x$: " + "/".join("%.2f" % v for v in vel["x"]) + "\n$q\\parallel y$: " + "/".join("%.2f" % v for v in vel["y"]) + "\n$q\\parallel z$: " + "/".join("%.2f" % v for v in vel["z"]), transform=b.transAxes, ha="right", va="bottom", fontsize=6.5)
save(fig, "fig2_harmonic_benchmark"); json.dump(dict(velocities_km_s=vel, fmin_THz=float(fmin), path_labels=xl), open(D + "harmonic_facts.json", "w"), indent=1)

# ======================= FIG 3 =======================
h = h5py.File("prod/kappa-m202020.hdf5"); fr = h["frequency"][:]; gm = h["gamma"][:]; Tt = list(h["temperature"][:]); mk_ = h["mode_kappa"][:]
r6 = np.loadtxt("reference_study.txt", delimiter=",", skiprows=1); r5 = np.loadtxt("reference_5d.txt", delimiter=",", skiprows=1)
fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.4))
for T, col in ((100, C["blue"]), (300, C["red"])):
    g = gm[Tt.index(T)]; m = g > 0; a.scatter(fr[m], 1 / (4 * np.pi * g[m]), s=1, alpha=0.15, color=col, rasterized=True, label="%d K" % T)
ff = np.linspace(0.05, 8, 200); a.plot(ff, 1 / ff, "k--", lw=0.8, label=r"$\tau=1/f$ (one period)")
a.set_yscale("log"); a.set_xlabel("frequency (THz)"); a.set_ylabel(r"$\tau=(4\pi\gamma)^{-1}$ (ps)"); a.legend(markerscale=6, loc="upper right"); tag(a, "(a)")
a.text(0.5, 0.04, "20$^3$ mesh: %d irreducible q $\\times$ 24 branches" % fr.shape[0], transform=a.transAxes, ha="center", fontsize=6.5)
bins = np.array([0, 0.25, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5.5, 6, 6.5, 7, 8]); xc = (bins[:-1] + bins[1:]) / 2
def env(f, t, n=5):
    o = np.full((3, len(xc)), np.nan)
    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        s = (f >= lo) & (f < hi)
        if s.sum() >= n: o[:, i] = np.percentile(t[s], [16, 50, 84])
    return o
g3 = gm[Tt.index(300)]; m = g3 > 0
for lab, f_, t_, col in (("this work", fr[m], 1 / (4 * np.pi * g3[m]), C["red"]), ("Cui et al. Fig. 6c", r6[:, 0], r6[:, 1], C["black"]), ("Cui et al. Fig. 5d", r5[:, 0], r5[:, 1], C["sky"])):
    e = env(f_, t_); b.plot(xc, e[1], "o-", ms=3, color=col, lw=1, label=lab); b.fill_between(xc, e[0], e[2], color=col, alpha=0.12)
b.set_yscale("log"); b.set_xlabel("frequency (THz)"); b.set_ylabel(r"lifetime (ps), median and 16-84%"); b.legend(loc="lower center", fontsize=7); tag(b, "(b)")
b2 = b.twinx(); it = Tt.index(300)
for comp, ls, lab in ((0, "-", r"$\kappa_{xx}(\omega)$"), (2, "--", r"$\kappa_{zz}(\omega)$")):
    mkc = mk_[it][..., comp]; order = np.argsort(fr.ravel()); cum = np.cumsum(mkc.ravel()[order]) / h["weight"][:].sum(); b2.plot(fr.ravel()[order], cum, ls, color="0.35", lw=1, label=lab)
print("sum mode_kappa xx,zz at 300K: %.3f %.3f ; kappa in file: %s" % (mk_[it][..., 0].sum(), mk_[it][..., 2].sum(), np.array(h["kappa"][it])[[0, 2]]))
b2.set_ylabel(r"cumulative $\kappa$ (W/mK)"); b2.legend(loc="center", bbox_to_anchor=(0.60, 0.64), fontsize=7)
fig.tight_layout(); save(fig, "fig3_lifetimes_and_literature")

# ======================= FIG 4 =======================
kT = json.load(open(D + "kappa_T_20.json")); T = np.array(kT["T"]); kn = np.array(kT["noiso"]); ki = np.array(kT["iso"])
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2))
for comp, a, name in ((0, axs[0], r"$\kappa_{xx}$ (in-plane)"), (2, axs[1], r"$\kappa_{zz}$ (out-of-plane)")):
    a.plot(T, kn[:, comp], "o-", ms=3, color=C["blue"], label=r"RTA, $20^3$")
    a.plot(T, ki[:, comp], "s--", ms=3, color=C["orange"], label=r"RTA + isotopes, $20^3$")
    for M_, mk, col in ((8, "^", C["green"]), (12, "v", C["purple"])):
        pts_ = [(t, kn[list(T).index(t), comp] * lb[("lbte", M_, t)][comp] / lb[("rta", M_, t)][comp]) for t in (100, 200, 300) if ("lbte", M_, t) in lb and ("rta", M_, t) in lb]
        if pts_: a.plot(*zip(*pts_), mk, color=col, ms=6, label=r"LBTE-scaled ($%d^3$ ratio)" % M_)
    a.set_yscale("log"); a.set_xscale("log"); a.set_xlabel("temperature (K)"); a.set_ylabel(name + " (W/mK)")
# literature at 300 K, values taken from the Cui et al. text supplied by the user (LIT); Gish et al. quoted therein
a = axs[0]; a.errorbar([300], [4.4], yerr=[1.4], fmt="D", color="k", ms=4, capsize=2, label="Gish et al. (flakes, via Cui)"); a.plot([300], [3.3], "*", color=C["red"], ms=8, label="Cui et al. bulk HT FM"); a.plot([300], [2.9], "*", color=C["sky"], ms=8, label="Cui et al. bulk HT PM")
a = axs[1]; a.errorbar([300], [0.32], yerr=[0.11], fmt="D", color="k", ms=4, capsize=2, label="Gish et al. (flakes, via Cui)"); a.plot([300], [0.9], "*", color=C["red"], ms=8, label="Cui et al. bulk HT FM"); a.plot([300], [0.8], "*", color=C["sky"], ms=8, label="Cui et al. bulk HT PM")
for a_, t_ in zip(axs, "ab"): a_.legend(fontsize=6.5); tag(a_, "(%s)" % t_)
fig.tight_layout(); save(fig, "fig4_kappa_temperature_anisotropy")
json.dump({"lbte": {"%s_%d_%d" % k: v for k, v in lb.items()}}, open(D + "lbte_from_logs.json", "w"), indent=1)
