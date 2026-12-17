"""Heavy numerics for the paper package: cutoff ladder with symfc basis sizes, held-out residuals, extra kappa runs.
Run from FC3_from_PHONONS2 (needs common.py). Writes prod/paper_package/data/*.json|npz"""
import json, os, sys, time
from common import *
from phonopy.interface.fc_calculator import get_fc_solver

OUT = "prod/paper_package/data"; os.makedirs(OUT, exist_ok=True)
ph3 = phono3py.load(B + "/phono3py_disp.yaml", produce_fc=False, symprec=1e-5, log_level=0)
U = np.array(ph3.dataset["displacements"])
rms = lambda a: float(np.sqrt((a ** 2).mean()))


def basis_dim(b):
    for att in ("basis_set", "full_basis_set"):
        x = getattr(b, att, None)
        if x is not None and hasattr(x, "shape"):
            return int(x.shape[1])
    return None


def solve(cut, n):
    t0 = time.time()
    ds = {"displacements": U[:n], "forces": F[:n]}
    s = get_fc_solver(ph3.supercell, ds, primitive=ph3.primitive, fc_calculator="symfc",
                      fc_calculator_options={"cutoff": {3: float(cut)}}, orders=[2, 3], is_compact_fc=False,
                      symmetry=ph3.symmetry, log_level=0)
    sf = s.fc_solver
    fc2, fc3 = np.array(s.force_constants[2]), np.array(s.force_constants[3])
    dims = {o: basis_dim(b) for o, b in sf.basis_set.items()}
    return fc2, fc3, dims, dict(sf.options), time.time() - t0


def pred(fc2, fc3, u):
    return -np.einsum("ijab,sjb->sia", fc2, u), -0.5 * np.einsum("ijkabc,sjb,skc->sia", fc3, u, u)


res = {"ladder": {}, "production": {}}
ntr = 24
for cut in (4.0, 4.25, 4.5, 5.0, 5.75, 6.0):
    fc2, fc3, dims, opts, dt = solve(cut, ntr)
    f2, f3 = pred(fc2, fc3, U[ntr:30]); ft = F[ntr:30]
    f2t, f3t = pred(fc2, fc3, U[:ntr]); ftr = F[:ntr]
    E = rms(ft - f2 - f3) / rms(ft - f2); Etr = rms(ftr - f2t - f3t) / rms(ftr - f2t)
    res["ladder"][str(cut)] = dict(E_test=E, E_train=Etr, E2_test=rms(ft - f2 - f3) / rms(ft), basis_dims=dims, options=str(opts),
                                   n_force_components_train=int(ntr * 64 * 3), seconds=dt)
    print("cut", cut, res["ladder"][str(cut)], flush=True)
    if cut == 5.0:
        np.savez(OUT + "/heldout_cut5.0.npz", u=U[ntr:30], F=ft, F2=f2, F3=f3)
for cut in (4.5, 5.0):
    fc2, fc3, dims, opts, dt = solve(cut, 30)
    res["production"][str(cut)] = dict(basis_dims=dims, options=str(opts), n_force_components=int(30 * 64 * 3), max_abs_fc3=float(np.abs(fc3).max()),
                                       nonzero_frac_fc3=float((fc3 != 0).mean()))
    print("prod", cut, res["production"][str(cut)], flush=True)
json.dump(res, open(OUT + "/fit_facts.json", "w"), indent=1, default=str)

# extra kappa runs: RTA and RTA+isotope at 20^3, dense T grid (reuses the 30-structure 5.0 A fc)
ph3b = phono3py.load(B + "/phono3py_disp.yaml", produce_fc=False, symprec=1e-5, log_level=0)
import h5py
ph3b.fc2 = h5py.File("prod/fc2_cut5.0.hdf5")["force_constants"][:]; ph3b.fc3 = h5py.File("prod/fc3_cut5.0.hdf5")["fc3"][:]
ph3b.mesh_numbers = [20, 20, 20]; ph3b.init_phph_interaction()
TT = [10, 20, 30, 50, 75, 100, 150, 200, 250, 300]; kk = {}
os.makedirs(OUT + "/kT", exist_ok=True); os.chdir(OUT + "/kT")
for tag, iso in (("noiso", False), ("iso", True)):
    ph3b.run_thermal_conductivity(temperatures=TT, write_kappa=False, is_isotope=iso)
    kk[tag] = np.array(ph3b.thermal_conductivity.kappa)[0][:, :3].tolist()
json.dump(dict(T=TT, **kk), open("../kappa_T_20.json", "w"))
print("done", flush=True)
