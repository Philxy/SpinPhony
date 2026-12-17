import numpy as np, h5py, spglib, warnings; warnings.filterwarnings("ignore")
import phono3py
from phonopy import Phonopy
B="rd64_sym"; N=20; THz2meV=4.135667696
ph3=phono3py.load(B+"/phono3py_disp.yaml",produce_fc=False,symprec=1e-5,log_level=0)
fc2=h5py.File("prod/fc2_cut5.0.hdf5")["force_constants"][:]
pr=ph3.primitive; L=np.array(pr.cell); rec=2*np.pi*np.linalg.inv(L).T      # rows = reciprocal vectors b_i (1/A)
ph=Phonopy(ph3.unitcell,supercell_matrix=ph3.supercell_matrix,primitive_matrix=ph3.primitive_matrix,symprec=1e-5); ph.force_constants=fc2
# full grid, fractional coordinates in [-0.5,0.5)
g=np.array([[i,j,k] for i in range(N) for j in range(N) for k in range(N)]); gi=np.where(g>=N//2,g-N,g)
qfull=gi/N
ph.run_qpoints(qfull); fq=np.array(ph.get_qpoints_dict()["frequencies"])          # direct freq on all 8000 q
D={}
for tag in ("noiso","iso"):
    h=h5py.File("bz/kappa-m202020.%s.hdf5"%tag); D[tag]=dict(q=h["qpoint"][:],f=h["frequency"][:],gam=h["gamma"][:]+(h["gamma_isotope"][:][None] if tag=="iso" else 0),T=h["temperature"][:],w=h["weight"][:])
d=D["noiso"]; T=d["T"]; print("T",T,"irr q",len(d["q"]),"weights sum",d["w"].sum())
# symmetry ops of the primitive cell (+ time reversal)
sym=spglib.get_symmetry((L,pr.scaled_positions,pr.numbers),symprec=1e-5); R=sym["rotations"]; print("ops",len(R))
key=lambda q:tuple(np.round(((np.asarray(q)*N)%N)).astype(int)%N)
irr={key(q):i for i,q in enumerate(d["q"])}
rep=-np.ones(len(qfull),int); ok=0
for form in ("RT","Rinv"):
    rep[:]=-1
    for a,q in enumerate(qfull):
        for r in R:
            for s in (1,-1):
                q2=s*(np.linalg.inv(r).T@q if form=="RT" else r.T@q) if False else s*((r.T@q) if form=="RT" else (np.linalg.inv(r)@q))
                k2=key(q2)
                if k2 in irr: rep[a]=irr[k2]; break
            if rep[a]>=0: break
    if (rep>=0).all():
        err=np.abs(d["f"][rep]-fq).max(); print(form,"all mapped; max |f(mapped)-f(direct)| = %.2e THz"%err)
        if err<2e-3: ok=1; break
assert ok, "symmetry mapping failed"
cnt=np.bincount(rep,minlength=len(d["q"])); print("multiplicity matches phono3py weights:",np.array_equal(cnt,d["w"]))
qc=qfull@rec; nb=fq.shape[1]
cols=["q_index","qa_frac","qb_frac","qc_frac","qx_1perA","qy_1perA","qz_1perA","branch","freq_THz","energy_meV"]
rows=[np.repeat(np.arange(len(qfull)),nb),np.repeat(qfull[:,0],nb),np.repeat(qfull[:,1],nb),np.repeat(qfull[:,2],nb),np.repeat(qc[:,0],nb),np.repeat(qc[:,1],nb),np.repeat(qc[:,2],nb),np.tile(np.arange(nb),len(qfull)),fq.ravel(),fq.ravel()*THz2meV]
fm=["%d","%.6f","%.6f","%.6f","%.6f","%.6f","%.6f","%d","%.6f","%.5f"]
out={}
for tag in ("noiso","iso"):
    gam=D[tag]["gam"][:,rep,:]                      # (nT,8000,24) HWHM-type gamma in THz
    for it,t in enumerate(T):
        gg=gam[it].ravel(); tau=np.where(gg>0,1/(4*np.pi*np.where(gg>0,gg,1)),np.nan)
        if tag=="noiso": cols.append("fwhm_meV_T%d"%t); rows.append(2*gg*THz2meV); fm.append("%.6e")
        cols.append("tau_ps_%sT%d"%("" if tag=="noiso" else "iso_",t)); rows.append(tau); fm.append("%.6e")
    out[tag]=gam
data=np.array(rows).T
np.savetxt("prod/CrI3_lifetimes_fullBZ.csv",data,delimiter=",",header=",".join(cols),comments="",fmt=fm)
with h5py.File("prod/CrI3_lifetimes_fullBZ.hdf5","w") as f:
    f["qpoints_frac"]=qfull; f["qpoints_cart_1perA"]=qc; f["frequency_THz"]=fq; f["temperature_K"]=T
    f["gamma_HWHM_THz_noiso"]=out["noiso"].transpose(0,1,2); f["gamma_HWHM_THz_iso"]=out["iso"]
    f["primitive_lattice_A"]=L; f["reciprocal_lattice_1perA"]=rec; f["mesh"]=[N]*3
print("rows",data.shape,"columns",len(cols)); print(cols)
# sanity: iso vs noiso, Gamma point
r=out["iso"]/np.where(out["noiso"]>0,out["noiso"],np.nan); print("gamma_iso/gamma_noiso median per T:",np.round(np.nanmedian(r.reshape(len(T),-1),axis=1),3))
print("modes with no lifetime (gamma=0):",int((out["noiso"][0]==0).sum()))
print("tau (ps) median acoustic/optical, noiso:")
for it,t in enumerate(T):
    gg=out["noiso"][it]; m=gg>0
    print("  T=%d acoustic %.0f optical %.0f ; min %.1f max %.0f"%(t,np.median(1/(4*np.pi*gg[m&(fq<2)])),np.median(1/(4*np.pi*gg[m&(fq>=2)])),(1/(4*np.pi*gg[m])).min(),(1/(4*np.pi*gg[m])).max()))
np.savetxt("prod/CrI3_primitive_cell.txt",np.c_[L],header="primitive lattice vectors (rows, Angstrom); fractional q coordinates are w.r.t. reciprocal vectors b_i=2pi*inv(L).T")
