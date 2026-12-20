import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, pandas as pd, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'exp27/isac_v14'))
import scan as s
import observed as o
rng=np.random.default_rng(281001)
rows=[]
# exact null-space equivalent Gaussian samples, plus deterministic projected echo
for M in (40,64,96,128,256,512):
 for rank in (4,16):
  D=M-rank; S=np.diag([8.,3.,1.,1.]); L=np.sqrt(np.diag(S)); n=1000
  z=(rng.normal(size=(n,4,D))+1j*rng.normal(size=(n,4,D)))/np.sqrt(2)*L[None,:,None]
  for echo in (0,2):
   y=z.copy();y[:,0,0]+=np.sqrt(D*echo); C=y@y.conj().transpose(0,2,1)/D
   err=np.sum(abs(C-S)**2,axis=(1,2))/np.sum(abs(S)**2)
   rows.append(dict(M=M,rank=rank,echo=echo,nmse=err.mean(),se=err.std(ddof=1)/np.sqrt(n),theory=np.trace(S)**2/D/np.sum(abs(S)**2),bias00=(C.mean(0)-S)[0,0].real))
pd.DataFrame(rows).to_csv('e0_cov.csv',index=False)
# distance mapping exactness, errors on fixed synthetic geometry
p=rng.uniform([60,-20],[100,20],(1000,2)); ue=np.array([[80,-20],[80,20]]); d=np.linalg.norm(p,axis=1); q=rng.uniform(1,10,1000); true=q[:,None]*(40/np.maximum(np.linalg.norm(p[:,None]-ue,axis=-1),1))**2.5; bs=q*(40/d)**2.5
rows=[]
for sd in (0,2,5,10):
 ph=p+rng.normal(0,sd,p.shape); pred=bs[:,None]*(np.linalg.norm(ph,axis=1)[:,None]/np.maximum(np.linalg.norm(ph[:,None]-ue,axis=-1),1))**2.5
 rows.append(dict(position_sd=sd,median_abs_log_error=np.median(abs(np.log(pred/true))),relative_mae=np.mean(abs(pred/true-1))))
pd.DataFrame(rows).to_csv('e0_mapping.csv',index=False)
# sample-average WMMSE, normalized total power 1, effective channel H
# vectorized frames, samples, users; exact dual bisection in reduced row space

def rate(H,W,I):
 a=abs(H@W)**2; sig=np.diagonal(a,axis1=-2,axis2=-1); return np.log2(1+sig[...,None,:]/(1+I+(a.sum(-1)-sig)[...,None,:])).sum(-1)
def solve(H,I,W,steps=60):
 W=W.copy(); old=rate(H,W,I).mean(-1); worst=0.
 for _ in range(steps):
  a=H@W; sig=np.diagonal(a,axis1=-2,axis2=-1); tot=(abs(a)**2).sum(-1)[:,None,:]+1+I; u=sig[:,None,:]/tot; wt=1/np.maximum(1-abs(sig[:,None,:])**2/tot,1e-12)
  c=(wt*abs(u)**2).mean(1); b=(wt*u).mean(1); A=H.conj().T[None,:,:]@(c[:,:,None]*H[None,:,:]); B=H.conj().T[None,:,:]*b[:,None,:]; ev,V=np.linalg.eigh(A); ev=np.maximum(ev,0); Z=V.conj().transpose(0,2,1)@B; lo=np.zeros(len(W)); hi=np.maximum(np.linalg.norm(B,axis=(1,2)),1e-10)
  for j in range(28):
   mid=(lo+hi)/2; power=np.sum(abs(Z/(ev+mid[:,None])[:,:,None])**2,axis=(1,2)); lo=np.where(power>1,mid,lo); hi=np.where(power>1,hi,mid)
  W=V@(Z/(ev+hi[:,None]+1e-15)[:,:,None]); new=rate(H,W,I).mean(-1); worst=min(worst,float((new-old).min()));old=new
 return W,worst
rows=pd.read_csv('e1_rates.csv').to_dict('records'); tracks=pd.read_csv('e1_tracks.csv').to_dict('records')
train,cal,dev,_=s.load()
for top in ('T2',):
 tr,ca,d=(train,cal,dev) if top=='T0' else [dict(np.load(s.O/('T2_'+x+'.npz'))) for x in ('train','cal','dev')]
 ue,g,h,v=s.topology(top); k=len(g); H=h*np.sqrt(g/abs(np.diag(h@v))**2)[:,None]; scale=1 if top=='T0' else 4
 th,rr,ra,tt,sc=o.setup(tr,ca); st=s.e.all_tracks(d,th,rr,ra); pred,_,y,_,_=o.predict(tr,d,tt,st,th,sc,ue,3); a=np.array([s.state(seed,s.r.MOTIONS[i//(len(d['seeds'])//3)]) for i,seed in enumerate(d['seeds'])]); sh=np.array([np.random.default_rng(int(seed)+247000).standard_normal((16,k+1)) for seed in d['seeds']]);
 for j in range(1,16): sh[:,j]=.6*sh[:,j-1]+.8*sh[:,j]
 assert np.allclose(a[...,:2],d['truth'][...,:2]); assert np.allclose(y,s.I(a[:,3:,:2],a[:,3:,4],a[:,3:,5],sh[:,3:],ue,scale,3)); cur=s.I(a[:,2:-1,:2],a[:,2:-1,4],a[:,2:-1,5],sh[:,2:-1],ue,scale,3); oracle=s.I(*s.conditional(a[:,2:-1],sh[:,2:-1],64,281002),ue,scale,3)
 ntr,nf=y.shape[:2]; y=y.reshape(-1,1,k); N=len(y); W0=np.broadcast_to(v/np.sqrt(k),(N,*v.shape)).copy(); bank={'passive':pred['physical_passive'].reshape(N,-1,k),'actual':pred['actual'].reshape(N,-1,k),'current':cur.reshape(N,1,k),'conditional_oracle':oracle.reshape(N,-1,k),'future':y,'none':np.zeros_like(y)}
 for name,I in bank.items():
  p,_=s.optimize(I,g,20 if k==2 else 12); Wz=v[None]*np.sqrt(p[:,None,:]); wz=rate(H,Wz,y).ravel(); W,mono=solve(H,I,Wz); Wb,mono2=solve(H,I,W0); choose=rate(H,Wb,I).mean(-1)>rate(H,W,I).mean(-1); W[choose]=Wb[choose]; rw=rate(H,W,y).ravel(); assert np.max(np.sum(abs(W)**2,axis=(1,2)))<1.00001
  print(top,name,float(rw.mean()),flush=True)
  for method,r in [('ZF',wz),('WMMSE',rw)]:
   for seed,val in zip(d['seeds'],r.reshape(ntr,nf).mean(1)): tracks.append(dict(top=top,info=name,method=method,seed=seed,rate=val))
   rows.append(dict(top=top,info=name,method=method,rate=r.mean(),monotonic_min=min(mono,mono2),frames=N))
  pd.DataFrame(rows).to_csv("e1_rates.csv",index=False); pd.DataFrame(tracks).to_csv("e1_tracks.csv",index=False)
 print(top,rows[-12:],flush=True)
pd.DataFrame(rows).to_csv('e1_rates.csv',index=False); t=pd.DataFrame(tracks);t.to_csv('e1_tracks.csv',index=False)
ci=[]
for (top,method),z in t.groupby(['top','method']):
 p=z.pivot(index='seed',columns='info',values='rate'); n=len(p); draw=np.concatenate([rng.integers(i*(n//3),(i+1)*(n//3),(4000,n//3)) for i in range(3)],1)
 for name in p.columns:
  delta=(p[name]-p['passive']).values; l,h=np.quantile(delta[draw].mean(1),[.025,.975]);ci.append(dict(top=top,method=method,info=name,delta=delta.mean(),lo=l,hi=h))
pd.DataFrame(ci).to_csv('e1_ci.csv',index=False)
