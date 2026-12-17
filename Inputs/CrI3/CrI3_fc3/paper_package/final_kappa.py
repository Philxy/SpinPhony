import numpy as np, sys, warnings; warnings.filterwarnings("ignore")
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
for cut in [4.5,5.0,5.75]:
  for mesh in ([8,8,8],[12,12,12]) if cut==5.0 else ([8,8,8],):
    ph3=phono3py.load(B+"/phono3py_disp.yaml",produce_fc=False,symprec=1e-5,log_level=0)
    u=np.array(ph3.dataset["displacements"])
    ph3.dataset={"displacements":u,"forces":F}
    ph3.produce_fc3(fc_calculator="symfc",fc_calculator_options="cutoff = %s"%cut,is_compact_fc=False)
    ph3.mesh_numbers=mesh; ph3.init_phph_interaction()
    ph3.run_thermal_conductivity(temperatures=[100,200,300],write_kappa=False)
    k=np.array(ph3.thermal_conductivity.kappa)
    for it,T in enumerate([100,200,300]):
        print("cut %.2f mesh %s T=%d kappa xx %.3f yy %.3f zz %.3f"%(cut,mesh,T,k[it,0,0],k[it,0,1],k[it,0,2]) if False else "cut %.2f mesh %s T=%d kappa(xx,yy,zz)= %.3f %.3f %.3f"%(cut,mesh,T,k[0,it,0],k[0,it,1],k[0,it,2]),flush=True)
