import h5py, numpy as np
h=h5py.File("kappa-m202020.hdf5")
fr=h["frequency"][:]; g=h["gamma"][:]; w=h["weight"][:]; T=h["temperature"][:]
W=np.repeat(w[:,None].astype(float),fr.shape[1],1)
def q(x,ww,p):
    i=np.argsort(x); c=np.cumsum(ww[i])/ww.sum(); return np.interp(p,c,x[i])
for it,t in enumerate(T):
    if t not in (100,300): continue
    gg=g[it]
    print("T=%d: gamma==0 modes: %d (Gamma point)"%(t,int((gg==0).sum())))
    for lab,m in (("acoustic w<2THz",(fr<2)&(gg>0)),("optical  w>2THz",(fr>=2)&(gg>0))):
        x=gg[m]; ww=W[m]; fw=2*x; tau=1/(4*np.pi*x)
        print("  %s (%d q-weighted modes): FWHM median %.4f THz = %.3f meV [16-84%%: %.3f-%.3f meV] | tau median %.2f ps [16-84%%: %.2f-%.2f] | min tau %.3f ps max %.1f ps"%(lab,ww.sum(),q(fw,ww,.5),q(fw,ww,.5)*4.1357,q(fw,ww,.16)*4.1357,q(fw,ww,.84)*4.1357,q(tau,ww,.5),q(tau,ww,.16),q(tau,ww,.84),tau.min(),tau.max()))
