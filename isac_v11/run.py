"""Projection-only replay from Stage 5 equations and seeds; fixed-illumination sum-rate test."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,csv
from pathlib import Path
O=Path(__file__).parent/'results';O.mkdir(exist_ok=True)
C=3e8;LAM=C/3.5e9;PT=.1;M,N,NT,NR=16,64,8,8;NOISE=10**((-174+10*np.log10(20e6)+7-30)/10);F=(np.arange(M)-(M-1)/2)*1.23e6;SLOW=(np.arange(N)-(N-1)/2)*36e-6
UE=np.array([[100.,-20.],[100.,20.]]);ANGLES=np.arange(-30.,31.,3.);MOTIONS=['low_radial','turning','moving'];P=np.column_stack((np.linspace(0,1,21),np.linspace(1,0,21)))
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
def capture(base,count,drift):
 data=[];seeds=[];audit=[]
 for i,motion in enumerate(MOTIONS):
  for j in range(count):
   seed=base+100*i+j;seeds.append(seed);rng=np.random.default_rng(seed+70000);cn(rng,clutter.shape);path=[]
   for t,(pos,r,a,vr,jbs,rcs) in enumerate(states(seed,motion,16)):
    ar=steering(a,NR).astype('complex64');raw=template(r,a,vr);amp=np.sqrt(PT*LAM**2*rcs/((4*np.pi)**3*r**4*NOISE));echo=amp*np.exp(2j*np.pi*rng.random())*ar[:,None,None]*raw;noise=cn(rng,clutter.shape);jam=ar[:,None,None]*cn(rng,(M,N))*np.sqrt(jbs);phase=drift*(2*((seed//2)%2)-1)*t/15;cl=np.complex64(np.exp(1j*phase))*clutter
    y=project(noise+jam+echo+cl);beam=np.einsum('ar,rmn->amn',A.conj(),y,optimize=True);power=np.einsum('amn,amn->a',beam.conj(),beam).real/DF;best=int(power.argmax());pp=float((power[best]-1)/NR);pa=float(ANGLES[best]);path.append([*pos,r,a,vr,jbs,pp,pa])
    if drift:
     e=project(echo);pc=project(cl);pj=project(jam);pn=project(noise);f=lambda x:float(np.vdot(x,x).real);cov=y.reshape(NR,-1)@y.reshape(NR,-1).conj().T/DF;ideal=np.eye(NR)+jbs*ar[:,None]*ar[None,:].conj();audit.append([i,vr,f(pc)/f(cl),f(e)/f(echo),f(e)/(f(pj)+f(pn)+f(pc)),pp-jbs,pa-a,jbs,np.linalg.norm(cov-ideal)/np.linalg.norm(ideal)])
   data.append(path)
  print('replayed',base,motion,flush=True)
 return np.array(data),np.array(seeds),np.array(audit)
def target(x,seeds,shadow):
 out=x[...,5,None]*(x[...,2,None]/np.linalg.norm(x[:,:,None,:2]-UE,axis=-1))**2.5
 for i,s in enumerate(seeds):
  z=np.random.default_rng(int(s)+247000).standard_normal((x.shape[1],3))
  for t in range(1,len(z)):z[t]=.6*z[t-1]+.8*z[t]
  out[i]*=10**(shadow*(z[:,:1]+z[:,1:])/np.sqrt(2)/10)
 return out
def features(x):
 p=np.maximum(0,x[...,6]);a=x[...,7];angle=(p[:,2:]*a[:,2:]+.65*p[:,1:-1]*a[:,1:-1]+.35*p[:,:-2]*a[:,:-2])/(.02+p[:,2:]+.65*p[:,1:-1]+.35*p[:,:-2]);return np.stack([np.log1p(p[:,2:])/.20,np.log1p(.65*p[:,1:-1]+.35*p[:,:-2])/.35,angle/7],axis=-1)
def distance(r,a):
 a=np.deg2rad(a);pos=r[...,None]*np.stack((np.cos(a),np.sin(a)),axis=-1);return np.linalg.norm(pos[...,None,:]-UE,axis=-1)
def transfer(r,a):return (r[...,None]/distance(r,a))**2.5
def predict(train,train_y,test,truth):
 bank=features(train[:,:-1]).reshape(-1,3);keys=features(test[:,:-1]);ix=[]
 for k in keys.reshape(-1,3):
  cost=np.sum((bank-k)**2,axis=1);ids=np.argpartition(cost,63)[:64];ix.append(ids[np.argsort(cost[ids],kind='stable')])
 ix=np.array(ix).reshape(*keys.shape[:2],64);cur=train[:,2:-1];fut=train[:,3:];r=cur[...,2].ravel();r1=fut[...,2].ravel();a1=fut[...,3].ravel();a0=cur[...,3].ravel();strong=cur[...,6]>=.12;anchor=np.where(strong,cur[...,7],7*bank[:,2].reshape(strong.shape));err=a1-anchor.ravel();radiation=train_y[:,3:].reshape(-1,2)/transfer(r1,a1)
 recent=test[:,2:-1];solid=recent[...,6]>=.12;angle=np.where(solid,recent[...,7],7*keys[...,2]);anchored=np.where(solid[...,None],angle[...,None]+err[ix],a1[ix]);with_range=recent[...,2,None]+(r1-r)[ix]
 preds={'equal':None,'no_observation':train_y[:,3:].reshape(1,1,-1,2),'passive':train_y[:,3:].reshape(-1,2)[ix]}
 for name,rr,aa in [('geometry_prior',r1[ix],anchored),('ideal_range',with_range,anchored),('ideal_position',with_range,recent[...,3,None]+(a1-a0)[ix])]:
  valid=(rr>0)&(distance(rr,aa).min(-1)>=1);preds[name]=radiation[ix]*transfer(np.where(valid,rr,r1[ix]),np.where(valid,aa,a1[ix]))
 preds['future_oracle']=truth[...,None,:];radii=r[ix];ref=np.maximum(0,recent[...,6,None])*(radii/40)**2.5;fixed_angle=np.broadcast_to(angle[...,None],radii.shape);possible=(ref>=2)&(ref<=9)&(distance(radii,fixed_angle).min(-1)>=1);geom=10*np.log10(transfer(np.where(possible,radii,70),np.where(possible,fixed_angle,0)));amb=np.zeros(solid.shape,bool)
 for i,j in zip(*np.where(solid&(possible.sum(-1)>=16))):
  lo,hi=np.quantile(geom[i,j,possible[i,j]],[.1,.9],axis=0);amb[i,j]=(hi-lo).max()>=3
 return preds,amb
def decisions(pred,truth):
 cap=np.log2(1+G*P/(1+truth[...,None,:]));oracle=cap.sum(-1).max(-1)
 if pred is None:idx=np.full(truth.shape[:2],10)
 else:
  val=np.log2(1+G*P/(1+pred[...,None,:])).sum(-1).mean(-2);idx=np.broadcast_to(val.argmax(-1),truth.shape[:2])
 selected=np.take_along_axis(cap,idx[...,None,None],axis=-2).squeeze(-2);rate=selected.sum(-1);regret=oracle-rate;crps=np.full(rate.shape,np.nan)
 if pred is not None:
  ordered=np.sort(pred,axis=-2);n=ordered.shape[-2];w=(2*np.arange(n)+1-n)/n**2;crps=(abs(ordered-truth[...,None,:]).mean(-2)-np.einsum('...sk,s->...k',ordered,w)).mean(-1)
 return rate,selected,regret,idx,crps
def save(name,rows):
 with (O/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 train,ts,_=capture(241000,36,0);test,ss,audit=capture(246000,32,.35);assert not np.intersect1d(ts,ss).size;np.savez_compressed(O/'replay.npz',train=train,train_seeds=ts,test=test,test_seeds=ss,audit=audit)
 rows=[]
 for i,motion in enumerate(MOTIONS):
  a=audit[audit[:,0]==i];rmse=lambda x:np.sqrt(np.mean(x*x));rows.append(dict(motion=motion,frames=len(a),clutter_residual_max=a[:,2].max(),echo_retention_median=np.median(a[:,3]),post_projection_sijnr_median_db=10*np.log10(np.median(a[:,4])),jnr_rmse=rmse(a[:,5]),doa_rmse_active=rmse(a[a[:,7]>0,6]),cov_relative_error_mean=a[:,8].mean()))
 save('frontend',rows);print(rows,flush=True)
 rng=np.random.default_rng(465001);draws=np.concatenate([rng.integers(0,32,(4000,32))+i*32 for i in range(3)],axis=1);out=[];pairs=[]
 for shadow in (3.,6.):
  truth=target(test,ss,shadow)[:,3:];pred,amb=predict(train,target(train,ts,shadow),test,truth);result={m:decisions(p,truth) for m,p in pred.items()};print('shadow',shadow,'ambiguity',amb.sum(),amb.size,flush=True)
  for group,mask in [('all',np.ones_like(amb)),('ambiguity',amb),('other',~amb)]:
   cnt=mask.sum(1);den=cnt[draws].sum(1);assert np.all(den>0)
   for m,(r,u,loss,ix,crps) in result.items():out.append(dict(shadow=shadow,group=group,method=m,frames=int(mask.sum()),sumrate=r[mask].mean(),ue1=u[...,0][mask].mean(),ue2=u[...,1][mask].mean(),regret=loss[mask].mean(),zero_power_fraction=np.mean((ix[mask]==0)|(ix[mask]==20)),crps=np.mean(crps[mask])))
   for m,b in [('ideal_range','geometry_prior'),('ideal_range','passive'),('passive','no_observation'),('geometry_prior','passive'),('ideal_position','ideal_range'),('ideal_range','equal')]:
    d=result[m][0]-result[b][0];s=(d*mask).sum(1);bt=s[draws].sum(1)/den;lo,hi=np.quantile(bt,[.025,.975]);pairs.append(dict(shadow=shadow,group=group,method=m,baseline=b,delta=d[mask].mean(),lo=lo,hi=hi,action_changed=np.mean(result[m][3][mask]!=result[b][3][mask])))
  print([r for r in out if r['shadow']==shadow and r['group']=='all'],flush=True)
 save('sumrate',out);save('paired',pairs)
if __name__=='__main__':main()
