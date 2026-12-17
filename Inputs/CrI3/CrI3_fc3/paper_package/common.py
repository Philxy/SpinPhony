import numpy as np, warnings; warnings.filterwarnings("ignore")
import phono3py
B="rd64_sym"
def fo(p):
    t=open(p).read(); i=t.rfind("TOTAL-FORCE (eV/Angst)"); f=[]
    for l in t[i:].split("\n")[2:]:
        if l.startswith(" ---"): break
        f.append([float(x) for x in l.split()[3:6]])
    return np.array(f)
F0=fo(B+"/perfect/OUTCAR")
ids=[l.strip() for l in open(B+"/disp_ids.txt")]
F=np.array([fo(B+"/disp-%s/OUTCAR"%i)-F0 for i in ids])
def fit(cut,n=30):
    ph3=phono3py.load(B+"/phono3py_disp.yaml",produce_fc=False,symprec=1e-5,log_level=0)
    u=np.array(ph3.dataset["displacements"])
    ph3.dataset={"displacements":u[:n],"forces":F[:n]}
    ph3.produce_fc3(fc_calculator="symfc",fc_calculator_options="cutoff = %s"%cut,is_compact_fc=False)
    return ph3
TS=[100,200,300]
def kap(ph3,mesh,**kw):
    ph3.mesh_numbers=mesh; ph3.init_phph_interaction()
    ph3.run_thermal_conductivity(temperatures=TS,**kw)
    return np.array(ph3.thermal_conductivity.kappa)[0]
def pr(tag,k):
    for it,T in enumerate(TS): print("%s T=%d kappa(xx,yy,zz)= %.3f %.3f %.3f"%(tag,T,k[it,0],k[it,1],k[it,2]),flush=True)
