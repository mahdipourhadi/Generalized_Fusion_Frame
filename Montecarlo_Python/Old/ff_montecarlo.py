r"""
Synthetic Monte-Carlo validation for
"Generalized Fusion-Frame Estimation under Partial Dimension-Level Erasures
 and Nonzero-Mean Colored Noise"., Mahdipour et al.

Figures:
  A : theory validation (empirical vs analytical NMSE) vs SNR / erasure / correlation
  B : dimension-level (soft) vs binary subspace erasure
  C : covariance-aware whitening vs white-noise assumption (vs correlation, vs bias)
  D : RS cloud experiment - NMSE vs cloud fraction (image-patch subspaces)
  E : RS cloud experiment - qualitative reconstruction panel
  summary_table.csv : NMSE(dB) for P,B1,B2,B3 across regimes

Estimators (all observe the SAME degraded data y = E z; they differ in the assumed model):
  P  proposed unified  (true soft E, full mean mu_n and covariance C_n)     -- Eq (73)
  B1 classical FF-LMMSE (binary erasure, white zero-mean noise)
  B2 erasure-only       (true soft E, white zero-mean noise)
  B3 colored-only       (binary erasure, full mu_n, C_n)

Run: python3 ff_montecarlo.py     Dependencies: numpy, matplotlib
"""
import numpy as np, matplotlib.pyplot as plt, csv

# ============================ configuration ============================
M       = 64
SUBS    = [16]*6                 # N=6, m_i=16 -> L=96, redundancy 1.5 (steeper separation)
SX2     = 1.0
EMAX    = 0.30                   # erased dims attenuated to U(0,EMAX): harder erasure
T       = 100_000
N_FRAME = 30
SEED    = 12345
# paper-quality: T=100_000, N_FRAME=30
# =======================================================================
L = sum(SUBS)
db = lambda x: 10*np.log10(x)

def build_frame(M, subs, rng):
    return np.hstack([np.linalg.qr(rng.standard_normal((M,mi)))[0][:,:mi] for mi in subs])
def ar1(L, rho):
    i=np.arange(L); return rho**np.abs(i[:,None]-i[None,:])
def binary_subspace_E(e_vec, subs):
    out=np.zeros_like(e_vec); k=0
    for mi in subs:
        out[k:k+mi]=1.0 if e_vec[k:k+mi].mean()>=0.5 else 0.0; k+=mi
    return out
def soft_E(L, p, emax, rng):
    e=np.ones(L); idx=rng.random(L)<p; e[idx]=rng.uniform(0,emax,idx.sum()); return e
def Wmat(Cx,U,E,Cn):
    inner=E[:,None]*(U.T@Cx@U+Cn)*E[None,:]
    return ((Cx@U)*E[None,:])@np.linalg.pinv(inner)
def analytic_nmse(Cx,U,E,Cn):
    inner=E[:,None]*(U.T@Cx@U+Cn)*E[None,:]; CxUEt=(Cx@U)*E[None,:]
    return np.trace(Cx-CxUEt@np.linalg.pinv(inner)@CxUEt.T)/np.trace(Cx)

def run_point(U,sn2,rho,e_vec,bias,T,rng,which):
    M=U.shape[0]; L=U.shape[1]; Cx=SX2*np.eye(M); Cn=sn2*ar1(L,rho); mu=bias*np.ones(L)
    Eb=binary_subspace_E(e_vec,SUBS); Iw=(np.trace(Cn)/L)*np.eye(L)
    mdl={'P':(e_vec,Cn,mu),'B1':(Eb,Iw,np.zeros(L)),'B2':(e_vec,Iw,np.zeros(L)),'B3':(Eb,Cn,mu)}
    W={k:Wmat(Cx,U,mdl[k][0],mdl[k][1]) for k in which}; sub={k:mdl[k][0]*mdl[k][2] for k in which}
    X=np.sqrt(SX2)*rng.standard_normal((M,T))
    Nz=mu[:,None]+np.linalg.cholesky(Cn+1e-12*np.eye(L))@rng.standard_normal((L,T))
    Y=e_vec[:,None]*(U.T@X+Nz); sigx=np.sum(X**2)
    out={k:np.sum((X-W[k]@(Y-sub[k][:,None]))**2)/sigx for k in which}
    out['P_analytic']=analytic_nmse(Cx,U,e_vec,Cn); return out

def sweep(frames,rngs,which,**pt):
    vals={k:[] for k in list(which)+['P_analytic']}
    for U,rng in zip(frames,rngs):
        r=run_point(U,which=which,rng=rng,**pt)
        for k in vals: vals[k].append(r[k])
    return {k:np.mean(v) for k,v in vals.items()}, {k:np.std(v) for k,v in vals.items()}
ci=lambda sd,n:1.96*np.array(sd)/np.sqrt(n)

master=np.random.default_rng(SEED)
frames=[build_frame(M,SUBS,np.random.default_rng(1000+i)) for i in range(N_FRAME)]
fresh=lambda:[np.random.default_rng(int(master.integers(1e9))) for _ in range(N_FRAME)]
e_base=soft_E(L,0.4,EMAX,np.random.default_rng(77))

# ===================== Figure A =====================
figA,ax=plt.subplots(1,3,figsize=(13.5,3.8))
snrs=[-5,0,5,10,15,20]; Pe=[];Pa=[];B1=[];err=[]
for s in snrs:
    m,sd=sweep(frames,fresh(),('P','B1'),sn2=1/10**(s/10),rho=0.6,e_vec=e_base,bias=0.3,T=T)
    Pe.append(db(m['P']));Pa.append(db(m['P_analytic']));B1.append(db(m['B1']))
    err.append(db(m['P']+ci(sd['P'],N_FRAME))-db(m['P']))
ax[0].errorbar(snrs,Pe,yerr=np.abs(err),fmt='o',ms=5,capsize=3,label='Proposed (empirical)')
ax[0].plot(snrs,Pa,'-',lw=1.6,label='Proposed (analytical)')
ax[0].plot(snrs,B1,'s--',ms=4,color='0.5',label='Classical FF-LMMSE')
ax[0].set(xlabel='SNR (dB)',ylabel='NMSE (dB)',title='(a) vs SNR'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ps=[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8]; Pe=[];Pa=[];B1=[]
for p in ps:
    ev=soft_E(L,p,EMAX,np.random.default_rng(900+int(p*100)))
    m,_=sweep(frames,fresh(),('P','B1'),sn2=0.1,rho=0.6,e_vec=ev,bias=0.3,T=T)
    Pe.append(db(m['P']));Pa.append(db(m['P_analytic']));B1.append(db(m['B1']))
ax[1].plot(ps,Pe,'o',ms=5,label='Proposed (empirical)'); ax[1].plot(ps,Pa,'-',lw=1.6,label='Proposed (analytical)')
ax[1].plot(ps,B1,'s--',ms=4,color='0.5',label='Classical FF-LMMSE')
ax[1].set(xlabel='Erasure fraction p',ylabel='NMSE (dB)',title='(b) vs erasure fraction'); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
rhos=[0.0,0.3,0.6,0.9]; Pe=[];Pa=[];B2=[]
for r in rhos:
    m,_=sweep(frames,fresh(),('P','B2'),sn2=0.1,rho=r,e_vec=e_base,bias=0.3,T=T)
    Pe.append(db(m['P']));Pa.append(db(m['P_analytic']));B2.append(db(m['B2']))
ax[2].plot(rhos,Pe,'o',ms=5,label='Proposed (empirical)'); ax[2].plot(rhos,Pa,'-',lw=1.6,label='Proposed (analytical)')
ax[2].plot(rhos,B2,'^--',ms=4,color='0.5',label='White-noise model')
ax[2].set(xlabel='Noise correlation rho',ylabel='NMSE (dB)',title='(c) vs noise correlation'); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
figA.tight_layout(); figA.savefig(r'E:\Personal\Educational\Papers\Frame_Theory\Montecarlo_Python\figA_validation.png',dpi=200)

# ===================== Figure B =====================
ebar=[1.0,0.8,0.6,0.5,0.4,0.3,0.2]; P=[];B1=[]
for eb in ebar:
    ev=np.clip(np.random.default_rng(int(eb*100)+5).uniform(eb-0.15,eb+0.15,L),0,1) if eb<1 else np.ones(L)
    m,_=sweep(frames,fresh(),('P','B1'),sn2=0.1,rho=0.6,e_vec=ev,bias=0.2,T=T); P.append(db(m['P']));B1.append(db(m['B1']))
figB,axB=plt.subplots(figsize=(5.2,4))
axB.plot(ebar,P,'o-',label='Proposed (dimension-level)'); axB.plot(ebar,B1,'s--',color='0.5',label='Classical (binary subspace)')
axB.set(xlabel='Mean reliability e_bar',ylabel='NMSE (dB)',title='Dimension-level vs binary erasure'); axB.invert_xaxis(); axB.legend(); axB.grid(alpha=.3)
figB.tight_layout(); figB.savefig(r'E:\Personal\Educational\Papers\Frame_Theory\Montecarlo_Python\figB_softvsbinary.png',dpi=200)

# ===================== Figure C =====================
figC,axC=plt.subplots(1,2,figsize=(9.5,3.8))
rr=[0.0,0.2,0.4,0.6,0.8,0.9]; P=[];B2=[]
for r in rr:
    m,_=sweep(frames,fresh(),('P','B2'),sn2=0.1,rho=r,e_vec=e_base,bias=0.0,T=T); P.append(db(m['P']));B2.append(db(m['B2']))
axC[0].plot(rr,P,'o-',label='Proposed (covariance-aware)'); axC[0].plot(rr,B2,'^--',color='0.5',label='White-noise model')
axC[0].set(xlabel='Noise correlation rho',ylabel='NMSE (dB)',title='(a) vs correlation (bias=0)'); axC[0].legend(fontsize=8); axC[0].grid(alpha=.3)
bb=[0.0,0.25,0.5,0.75,1.0,1.5]; P=[];B2=[]
for b in bb:
    m,_=sweep(frames,fresh(),('P','B2'),sn2=0.1,rho=0.3,e_vec=e_base,bias=b,T=T); P.append(db(m['P']));B2.append(db(m['B2']))
axC[1].plot(bb,P,'o-',label='Proposed (mean-compensated)'); axC[1].plot(bb,B2,'^--',color='0.5',label='Zero-mean model')
axC[1].set(xlabel='Noise bias scale',ylabel='NMSE (dB)',title='(b) vs bias (rho=0.3)'); axC[1].legend(fontsize=8); axC[1].grid(alpha=.3)
figC.tight_layout(); figC.savefig(r'E:\Personal\Educational\Papers\Frame_Theory\Montecarlo_Python\figC_whitening.png',dpi=200)

# ===================== summary table =====================
reg=[('mild',0.2,0.0,0.0),('mild+colored',0.2,0.6,0.5),('moderate',0.45,0.0,0.0),
     ('moderate+colored',0.45,0.6,0.5),('severe',0.7,0.0,0.0),('severe+colored',0.7,0.7,0.8)]
rows=[]
for name,p,rho,bias in reg:
    ev=soft_E(L,p,EMAX,np.random.default_rng(int(p*1000)))
    m,_=sweep(frames,fresh(),('P','B1','B2','B3'),sn2=0.1,rho=rho,e_vec=ev,bias=bias,T=T)
    rows.append([name]+[f"{db(m[k]):.2f}" for k in ('P','B1','B2','B3')])
with open(r'E:\Personal\Educational\Papers\Frame_Theory\Montecarlo_Python\summary_table.csv','w',newline='') as f:
    csv.writer(f).writerows([['regime','P','B1_classical','B2_erasureOnly','B3_coloredOnly']]+rows)

# ===================== Section 7: RS cloud experiment =====================
def spatial_cov(H,W,ell,var=1.0):
    ys,xs=np.mgrid[0:H,0:W]; c=np.stack([ys.ravel(),xs.ravel()],1).astype(float)
    d2=((c[:,None,:]-c[None,:,:])**2).sum(-1); return var*np.exp(-d2/(2*ell**2))
def cloud_mask(H,W,frac,rng,soft=True,ell=None):
    ell=ell or H/4.0; Cf=spatial_cov(H,W,ell)+1e-6*np.eye(H*W)
    f=np.linalg.cholesky(Cf)@rng.standard_normal(H*W); thr=np.quantile(f,1-frac); cl=f>thr
    e=np.ones(H*W)
    if soft:
        d=(f-thr); d=d/(d[cl].max()+1e-9); e[cl]=np.clip(0.2*(1-d[cl]),0,0.2)
    else: e[cl]=0.0
    return e

def rs_setup(H,W,N,sn2,rho_sp,bias_scale,rng):
    M=H*W; Cx=spatial_cov(H,W,ell=H/3.0)+1e-6*np.eye(M)          # smooth land-cover prior
    U=np.hstack([np.eye(M)]*N)                                   # each image = direct view (U_i=I)
    Rsp=spatial_cov(H,W,ell=H/5.0); blk=sn2*Rsp
    Cn=np.zeros((N*M,N*M))
    for i in range(N): Cn[i*M:(i+1)*M,i*M:(i+1)*M]=blk           # per-image colored noise
    mu=np.concatenate([bias_scale*(0.5+rng.random())*np.ones(M) for _ in range(N)])
    return M,Cx,U,Cn,mu

def rs_estimators(Cx,U,e_soft,e_bin,Cn,mu):
    L=U.shape[1]; Iw=(np.trace(Cn)/L)*np.eye(L)
    Wp=Wmat(Cx,U,e_soft,Cn); Wb=Wmat(Cx,U,e_bin,Iw)
    return Wp,Wb

H=W=16; N=4; M7=H*W
# (D) NMSE vs cloud fraction
fracs=[0.1,0.2,0.3,0.4,0.5,0.6]; Pc=[];Bc=[]
for fr in fracs:
    accP=[];accB=[]
    for mseed in range(4):
        rng=np.random.default_rng(500+int(fr*100)+mseed)
        Mx,Cx,U,Cn,mu=rs_setup(H,W,N,0.1,0.6,0.4,rng)
        es=np.concatenate([cloud_mask(H,W,fr,rng,True) for _ in range(N)])
        eb=np.concatenate([cloud_mask(H,W,fr,np.random.default_rng(700+mseed*10+_),False) for _ in range(N)])
        # align binary mask to soft mask support: hard-zero where soft<0.5
        eb=(es>=0.5).astype(float)
        Wp,Wb=rs_estimators(Cx,U,es,eb,Cn,mu)
        Lc=np.linalg.cholesky(Cx+1e-9*np.eye(Mx))
        Tt=1500; X=Lc@rng.standard_normal((Mx,Tt))
        Nz=mu[:,None]+np.linalg.cholesky(Cn+1e-9*np.eye(N*Mx))@rng.standard_normal((N*Mx,Tt))
        Y=es[:,None]*(U.T@X+Nz); sg=np.sum(X**2)
        accP.append(np.sum((X-Wp@(Y-(es*mu)[:,None]))**2)/sg)
        accB.append(np.sum((X-Wb@Y)**2)/sg)
    Pc.append(db(np.mean(accP))); Bc.append(db(np.mean(accB)))
figD,axD=plt.subplots(figsize=(5.2,4))
axD.plot(fracs,Pc,'o-',label='Proposed (soft cloud + colored)'); axD.plot(fracs,Bc,'s--',color='0.5',label='Conventional (drop cloud + white)')
axD.set(xlabel='Cloud fraction',ylabel='NMSE (dB)',title='RS cloud experiment (image-patch subspaces)'); axD.legend(); axD.grid(alpha=.3)
figD.tight_layout(); figD.savefig(r'E:\Personal\Educational\Papers\Frame_Theory\Montecarlo_Python\figD_cloud_nmse.png',dpi=200)

# (E) qualitative reconstruction panel at cloud fraction 0.4
rng=np.random.default_rng(2024); Mx,Cx,U,Cn,mu=rs_setup(H,W,N,0.1,0.6,0.4,rng)
es=np.concatenate([cloud_mask(H,W,0.4,rng,True) for _ in range(N)]); eb=(es>=0.5).astype(float)
Wp,Wb=rs_estimators(Cx,U,es,eb,Cn,mu)
x=np.linalg.cholesky(Cx+1e-9*np.eye(Mx))@rng.standard_normal(Mx)
nz=mu+np.linalg.cholesky(Cn+1e-9*np.eye(N*Mx))@rng.standard_normal(N*Mx)
y=es*(U.T@x+nz)
xhatP=Wp@(y-es*mu); xhatB=Wb@y
img=lambda v:v.reshape(H,W)
vmin,vmax=x.min(),x.max()
figE,axE=plt.subplots(1,5,figsize=(13,2.9))
panels=[('True scene x',img(x)),('Cloudy image 1',img(y[:Mx])),('Cloudy image 2',img(y[Mx:2*Mx])),
        ('Proposed recon.',img(xhatP)),('Conventional recon.',img(xhatB))]
for a,(t,im) in zip(axE,panels):
    a.imshow(im,vmin=vmin,vmax=vmax,cmap='viridis'); a.set_title(t,fontsize=9); a.axis('off')
nmseP=db(np.sum((x-xhatP)**2)/np.sum(x**2)); nmseB=db(np.sum((x-xhatB)**2)/np.sum(x**2))
figE.suptitle(f'RS cloud reconstruction (fraction 0.4):  proposed {nmseP:.1f} dB   vs   conventional {nmseB:.1f} dB',fontsize=10)
figE.tight_layout(); figE.savefig(r'E:\Personal\Educational\Papers\Frame_Theory\Montecarlo_Python\figE_cloud_qualitative.png',dpi=200)

print("Saved figures A-E and summary_table.csv")
print(f"\n{'regime':18}{'P':>8}{'B1':>8}{'B2':>8}{'B3':>8}")
for r in rows: print(f"{r[0]:18}{r[1]:>8}{r[2]:>8}{r[3]:>8}{r[4]:>8}")
print(f"\nRS cloud NMSE(dB) vs fraction:")
for fr,p,b in zip(fracs,Pc,Bc): print(f"  frac={fr:.1f}  proposed={p:6.2f}  conventional={b:6.2f}")
print(f"Qualitative panel: proposed {nmseP:.2f} dB vs conventional {nmseB:.2f} dB")
