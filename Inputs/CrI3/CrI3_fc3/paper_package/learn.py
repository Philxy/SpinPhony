from common import *
for cut in [4.5,5.0,5.75]:
  for n in [12,18,24,30]:
    ph3=fit(cut,n); pr("LEARN cut %.2f N=%d mesh8"%(cut,n),kap(ph3,[8,8,8],write_kappa=False))
