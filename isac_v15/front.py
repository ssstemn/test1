import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'isac_v14'))
from scan import *
from capture_t2 import configure
O=Path(__file__).parent

def match(y,W):
 wy=(W@y.reshape(r.NR,-1)).reshape(y.shape); beam=np.einsum('ar,rmn->amn',r.A.conj(),wy,optimize=True); w=np.einsum('ar,rs,as->a',r.A.conj(),W,r.A).real
 products=np.einsum('avmn,amn->avm',r.templates.conj(),beam);scores=abs(products@r.delay.conj().T)**2/np.maximum(r.norms[:,:,None]*w[:,None,None],1e-7);ai,vi,ri=np.unravel_index(scores.argmax(),scores.shape);par=np.array([r.RANGES[ri],r.ANGLES[ai],r.VELOCITIES[vi]])
 def score(q):
  ar=r.steering(q[1],r.NR).astype('complex64')/np.sqrt(r.NR); b=r.project(r.template(*q)); basis=ar[:,None,None]*b; nn=np.vdot(b,b).real*np.vdot(ar,W@ar).real;dot=np.vdot(basis,wy);return (float(abs(dot)**2/nn),dot/nn) if nn>1e-7 else (0.,0j)
 best,coef=score(par);step=np.array([2.5,1.5,2.5]);bounds=np.array([[50,-30,-15],[110,30,15]])
 for _ in range(6):
  for axis in range(3):
   prev=par.copy()
   for sign in (-1,1):
    q=prev.copy();q[axis]+=sign*step[axis]
    if not bounds[0,axis]<=q[axis]<=bounds[1,axis]:continue
    s,c=score(q)
    if s>best:par,best,coef=q,s,c
  step*=.5
 rec=r.project(coef*r.steering(par[1],r.NR)[:,None,None]/np.sqrt(r.NR)*r.template(*par));return par,best,rec

def main(top):
 if top=='T2':configure(top,4);old=dict(np.load(Path(__file__).parents[1]/'isac_v14/results/T2_cal.npz'))
 else:old=z.load('cal')
 rows=[];eye=np.eye(r.NR,dtype=np.complex64); U=np.linalg.svd(r.Q,full_matrices=True)[0][:,:,r.Q.shape[-1]:];assert np.max(abs(U@U.conj().swapaxes(-1,-2)+r.Q@r.Q.conj().swapaxes(-1,-2)-np.eye(r.N)))<1e-5
 for i,seed in enumerate(old['seeds']):
  motion=r.MOTIONS[i//12];rng=np.random.default_rng(int(seed)+70000);r.cn(rng,r.clutter.shape)
  for t,(pos,rr,a,vr,jbs,rcs) in enumerate(r.states(int(seed),motion,16)):
   ar=r.steering(a,r.NR).astype('complex64');amp=np.sqrt(r.PT*r.LAM**2*rcs/((4*np.pi)**3*rr**4*r.NOISE));echo=amp*np.exp(2j*np.pi*rng.random())*ar[:,None,None]*r.template(rr,a,vr);noise=r.cn(rng,r.clutter.shape);jam=ar[:,None,None]*r.cn(rng,(r.M,r.N))*np.sqrt(jbs);cl=np.complex64(np.exp(1j*.35*(2*((seed//2)%2)-1)*t/15))*r.clutter;y=r.project(noise+jam+echo+cl);null=r.project(noise+jam+cl);ideal=eye+jbs*ar[:,None]*ar[None,:].conj();ep=r.project(echo)
   def cov(y):
    q=y.reshape(r.NR,-1);return q@q.conj().T/r.DF
   R=cov(y);Rn=cov(null);ce=lambda q:np.linalg.norm(q-ideal)/np.linalg.norm(ideal)
   if t==0:
    zz=np.einsum('rmn,mnk->rmk',y,U);assert np.allclose(cov(y),zz.reshape(r.NR,-1)@zz.reshape(r.NR,-1).conj().T/r.DF,rtol=1e-5,atol=1e-5)
   for name,lam in [('old',None),('scalar',1.),('s05',.05),('s20',.2),('s50',.5)]:
    def weight(R):
     if lam is None:return eye
     H=(1-lam)*R+lam*R.trace().real/r.NR*eye;L=np.linalg.cholesky(H);V=np.linalg.solve(L,eye);return V.conj().T@V
    W=weight(R);p,s,rec=match(y,W);_,ns,_=match(null,weight(Rn));p0,a0=r.passive(y);p1,a1=r.passive(y-rec)
    rows.append(dict(seed=int(seed),motion=motion,split='select' if i%12<6 else 'accept',frame=t,method=name,score=s,null=ns,range_error=p[0]-rr,angle_error=p[1]-a,velocity_error=p[2]-vr,jbs=jbs,rcs=rcs,p0=p0,p1=p1,ce0=ce(R),ce1=ce(cov(y-rec)),pollution=np.linalg.norm(R-Rn)/np.linalg.norm(ideal),null_ce=ce(Rn),condition=np.linalg.cond(R),residual=np.linalg.norm(ep-rec)**2/max(np.linalg.norm(ep)**2,1e-30),old_score=old['obs'][i,t,5],old_null=old['audit'][i,t,0]))
  print(top,seed,flush=True)
  import pandas as pd
  pd.DataFrame(rows).to_csv(O/f"{top}_frames.csv",index=False)
 import pandas as pd
 pd.DataFrame(rows).to_csv(O/f'{top}_frames.csv',index=False)
if __name__=='__main__':main(sys.argv[1])
