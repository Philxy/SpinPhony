import sys
from common import *
m=int(sys.argv[1]); ph3=fit(5.0)
pr("RTA   mesh%d"%m,kap(ph3,[m]*3,write_kappa=False))
ph3.mesh_numbers=[m]*3; ph3.init_phph_interaction()
ph3.run_thermal_conductivity(temperatures=TS,is_LBTE=True,write_kappa=False)
tc=ph3.thermal_conductivity
pr("LBTE  mesh%d"%m,np.array(tc.kappa)[0] if np.array(tc.kappa).ndim==3 else np.array(tc.kappa))
pr("RTA(from LBTE obj) mesh%d"%m,np.array(tc.kappa_RTA)[0] if np.array(tc.kappa_RTA).ndim==3 else np.array(tc.kappa_RTA))
