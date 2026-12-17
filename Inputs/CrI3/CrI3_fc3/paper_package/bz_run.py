import numpy as np, os, warnings; warnings.filterwarnings("ignore")
import phono3py, h5py
B="rd64_sym"
ph3=phono3py.load(B+"/phono3py_disp.yaml",produce_fc=False,symprec=1e-5,log_level=1)
ph3.fc2=h5py.File("prod/fc2_cut5.0.hdf5")["force_constants"][:]
ph3.fc3=h5py.File("prod/fc3_cut5.0.hdf5")["fc3"][:]
ph3.mesh_numbers=[20,20,20]; ph3.init_phph_interaction()
TS=[5,10,20,30,40,50,60]
os.chdir("bz")
for tag,iso in (("noiso",False),("iso",True)):
    ph3.run_thermal_conductivity(temperatures=TS,write_kappa=True,is_isotope=iso,output_filename=tag)
    k=np.array(ph3.thermal_conductivity.kappa)[0]
    for i,T in enumerate(TS): print(tag,"T=%d kappa(xx,yy,zz)= %.2f %.2f %.2f"%(T,k[i,0],k[i,1],k[i,2]),flush=True)
