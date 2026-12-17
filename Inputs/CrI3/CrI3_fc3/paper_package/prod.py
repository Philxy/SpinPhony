from common import *
import os
from phono3py.file_IO import write_fc3_to_hdf5, write_fc2_to_hdf5
os.makedirs("prod",exist_ok=True)
for cut in [4.5,5.0]:
    ph3=fit(cut); write_fc3_to_hdf5(np.array(ph3.fc3),filename="prod/fc3_cut%s.hdf5"%cut); write_fc2_to_hdf5(np.array(ph3.fc2),filename="prod/fc2_cut%s.hdf5"%cut)
    if cut==4.5: continue
    for m in (12,16,20):
        os.chdir("prod"); k=kap(ph3,[m]*3,write_kappa=True); os.chdir("..")
        pr("PROD cut5.0 RTA thm mesh%d"%m,k)
    for m in (12,16):
        pr("PROD cut5.0 RTA+isotope mesh%d"%m,kap(ph3,[m]*3,is_isotope=True,write_kappa=False))
    pr("PROD cut5.0 LBTE mesh12",kap(ph3,[12]*3,is_LBTE=True,write_kappa=False))
