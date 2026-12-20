"""Transcribed replay of v1.1 run.py and frontend.py (853f462)."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from pathlib import Path
O=Path(__file__).parent/'results'; O.mkdir(exist_ok=True)
C=3e8;LAM=C/3.5e9;PT=.1;M,N,NT,NR=16,64,8,8;NOISE=10**((-174+10*np.log10(20e6)+7-30)/10);F=(np.arange(M)-(M-1)/2)*1.23e6;SLOW=(np.arange(N)-(N-1)/2)*36e-6
UE=np.array([[100.,-20.],[100.,20.]]);ANGLES=np.arange(-30.,31.,3.);MOTIONS=['low_radial','turning','moving']
def cn(rng,shape):return (rng.standard_normal(shape,dtype=np.float32)+1j*rng.standard_normal(shape,dtype=np.float32))/np.float32(np.sqrt(2))
def steering(deg,n):return np.exp(1j*np.pi*np.sin(np.deg2rad(deg))[...,None]*np.arange(n))
def geometry(p):return np.linalg.norm(p),np.rad2deg(np.arctan2(p[1],p[0]))
def position(r,a):a=np.deg2rad(a);return r*np.array([np.cos(a),np.sin(a)])
h=steering(np.array([geometry(p)[1] for p in UE]),NT).conj();v=np.linalg.pinv(h);v/=np.linalg.norm(v,axis=0);G=PT/NOISE*(LAM/(4*np.pi))**2*np.abs(np.diag(h@v))**2/np.linalg.norm(UE,axis=1)**3
rng=np.random.default_rng(20261215);bits=2*rng.integers(0,2,size=(2,M,2,N))-1;symbols=(bits[0]+1j*bits[1])/np.sqrt(2);X=(v@symbols/np.sqrt(2)).astype('complex64');_,_,vh=np.linalg.svd(X,full_matrices=False);Q=vh[:,:2].conj().swapaxes(-1,-2);A=(steering(ANGLES,NR)/np.sqrt(NR)).astype('complex64');DF=M*(N-2)
def project(y):
 z=np.einsum('...mn,mnk->...mk',y,Q,optimize=True);return y-np.einsum('...mk,mnk->...mn',z,Q.conj(),optimize=True)
def template(r,a,vr):
 tx=np.einsum('t,mtn->mn',steering(a,NT).conj(),X);return (tx*np.exp(-4j*np.pi*F*r/C)[:,None]*np.exp(4j*np.pi*vr*SLOW/LAM)).astype('complex64')
r,a=geometry(np.array([70.,35.]));clutter=(.25*steering(a,NR)[:,None,None]*template(r,a,0.)).astype('complex64')
def states(seed,motion,frames):
 rng=np.random.default_rng(seed);r,angle=rng.uniform(67,92),rng.uniform(-14,14);pos=position(r,angle);vr=rng.uniform(-.8,.8) if motion=='low_radial' else rng.choice([-1,1])*rng.uniform(5,10);vt=rng.choice([-1,1])*rng.uniform(3,7);vel=vr*position(1,angle)+vt*position(1,angle+90);active=rng.random()<.65;reference=rng.uniform(2,9);rcs=(.1 if seed%2 else 1.)*np.exp(.25*rng.standard_normal())
 for _ in range(frames):
  distance,angle=geometry(pos);radial=float(pos@vel/distance);yield pos.copy(),distance,angle,radial,(reference if active else 0.)*(40/distance)**2.5,rcs
  dt=.10;acc=rng.normal(0,.45,2)
  if motion=='turning':acc+=.65*np.array([-vel[1],vel[0]])
  pos=pos+dt*vel+.5*dt**2*acc;vel=vel+dt*acc
  if rng.random()<(.14 if active else .23):active=not active
  innovation=rng.normal(0,.4)+(rng.normal(0,2) if rng.random()<.18 else 0);reference=np.clip(5+.75*(reference-5)+innovation,.5,12.);rcs=float(np.clip(rcs*np.exp(rng.normal(0,.12)),.04,2.5))
RANGES=np.arange(50.,111.,5.);VELOCITIES=np.arange(-15.,16.,5.)
tx=np.einsum('at,mtn->amn',steering(ANGLES,NT).conj(),X);delay=np.exp(-4j*np.pi*RANGES[:,None]*F/C).astype('complex64');phase=np.exp(4j*np.pi*VELOCITIES[:,None]*SLOW/LAM)
raw=(tx[:,None,:,:]*phase[None,:,None,:]).astype('complex64');templates=project(raw);norms=np.einsum('avmn,avmn->av',templates.conj(),templates).real

def passive(y):
 beam=np.einsum('ar,rmn->amn',A.conj(),y,optimize=True);power=np.einsum('amn,amn->a',beam.conj(),beam).real/DF;ix=power.argmax();return float((power[ix]-1)/NR),float(ANGLES[ix])
def match(y):
 beam=np.einsum('ar,rmn->amn',A.conj(),y,optimize=True);products=np.einsum('avmn,amn->avm',templates.conj(),beam);scores=abs(products@delay.conj().T)**2/np.maximum(norms[:,:,None],1e-7);ai,vi,ri=np.unravel_index(scores.argmax(),scores.shape);par=np.array([RANGES[ri],ANGLES[ai],VELOCITIES[vi]])
 def score(q):
  r,a,v=q;t=project(template(r,a,v));ar=steering(a,NR).astype('complex64')/np.sqrt(NR);basis=ar[:,None,None]*t;nn=np.vdot(basis,basis).real
  if nn<=1e-7:return 0.,0j
  dot=np.vdot(basis,y);return float(abs(dot)**2/nn),dot/nn
 best,coef=score(par);step=np.array([2.5,1.5,2.5]);bounds=np.array([[50,-30,-15],[110,30,15]])
 for _ in range(6):
  for axis in range(3):
   prev=par.copy()
   for sign in (-1,1):
    candidate=prev.copy();candidate[axis]+=sign*step[axis]
    if not bounds[0,axis]<=candidate[axis]<=bounds[1,axis]:continue
    s,c=score(candidate)
    if s>best:par,best,coef=candidate,s,c
  step*=.5
 rec=coef*steering(par[1],NR)[:,None,None]/np.sqrt(NR)*template(*par)
 return par,best,project(rec)
def capture(base,count,drift,cal=False):
 truth=[];obs=[];audit=[];seeds=[]
 for i,motion in enumerate(MOTIONS):
  for j in range(count):
   seed=base+100*i+j;seeds.append(seed);rng=np.random.default_rng(seed+70000);cn(rng,clutter.shape);path=[];meas=[];au=[]
   for t,(pos,r,a,vr,jbs,rcs) in enumerate(states(seed,motion,16)):
    ar=steering(a,NR).astype('complex64');amp=np.sqrt(PT*LAM**2*rcs/((4*np.pi)**3*r**4*NOISE));echo=amp*np.exp(2j*np.pi*rng.random())*ar[:,None,None]*template(r,a,vr);noise=cn(rng,clutter.shape);jam=ar[:,None,None]*cn(rng,(M,N))*np.sqrt(jbs);phase=drift*(2*((seed//2)%2)-1)*t/15;cl=np.complex64(np.exp(1j*phase))*clutter
    y=project(noise+jam+echo+cl);par,score,rec=match(y);p0,a0=passive(y);p1,a1=passive(y-rec);null=match(project(noise+jam+cl))[1] if cal or t%3==0 else np.nan
    ideal=np.eye(NR)+jbs*ar[:,None]*ar[None,:].conj();ce=lambda z:np.linalg.norm(z.reshape(NR,-1)@z.reshape(NR,-1).conj().T/DF-ideal)/np.linalg.norm(ideal);f=lambda x:float(np.vdot(x,x).real);e=project(echo)
    path.append([*pos,r,a,vr,jbs]);meas.append([p0,a0,*par,score,p1,a1]);au.append([null,ce(y),ce(y-rec),f(e)/f(echo),f(e-rec)/max(f(e),1e-30),f(project(cl))/f(cl)])
   truth.append(path);obs.append(meas);audit.append(au)
  print('capture',base,motion,flush=True)
 return dict(truth=np.array(truth),obs=np.array(obs),audit=np.array(audit),seeds=np.array(seeds))
def main():
 for name,base,count,drift,cal in [('train',241000,36,0,False),('cal',466000,12,.35,True),('test',246000,32,.35,False)]:
  path=O/(name+'.npz')
  if not path.exists():np.savez_compressed(path,**capture(base,count,drift,cal))
if __name__=='__main__':main()
