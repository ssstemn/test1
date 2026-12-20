import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,csv,json
from pathlib import Path
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/p) for p in ('isac_v13','isac_v12')]
import experiment as z
import evaluate as e
import replay as r
O=Path(__file__).parent/'results';O.mkdir(exist_ok=True)
BOOT=694901; MC=694902

def save(n,rows):
 with (O/(n+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load():return [z.load(n) for n in ('train','cal','test')]+[dict(np.load(z.O/'blind.npz'))]
def state(seed,motion):
 rng=np.random.default_rng(int(seed));rr,a=rng.uniform(67,92),rng.uniform(-14,14);pos=r.position(rr,a);vr=rng.uniform(-.8,.8) if motion=='low_radial' else rng.choice([-1,1])*rng.uniform(5,10);vt=rng.choice([-1,1])*rng.uniform(3,7);vel=vr*r.position(1,a)+vt*r.position(1,a+90);active=rng.random()<.65;ref=rng.uniform(2,9);rcs=(.1 if seed%2 else 1.)*np.exp(.25*rng.standard_normal());out=[]
 for t in range(16):
  out.append([*pos,*vel,active,ref,rcs,motion=='turning']);acc=rng.normal(0,.45,2)
  if motion=='turning':acc+=.65*np.array([-vel[1],vel[0]])
  pos=pos+.1*vel+.5*.1**2*acc;vel=vel+.1*acc
  if rng.random()<(.14 if active else .23):active=not active
  innovation=rng.normal(0,.4)+(rng.normal(0,2) if rng.random()<.18 else 0);ref=np.clip(5+.75*(ref-5)+innovation,.5,12.);rcs=float(np.clip(rcs*np.exp(rng.normal(0,.12)),.04,2.5))
 return np.array(out)
def states(d,k):
 a=[];sh=[]
 for i,s in enumerate(d['seeds']):
  a.append(state(s,r.MOTIONS[i//(len(d['seeds'])//3)]));v=np.random.default_rng(int(s)+247000).standard_normal((16,k+1))
  for t in range(1,16):v[t]=.6*v[t-1]+.8*v[t]
  sh.append(v)
 a=np.array(a);sh=np.array(sh);assert np.allclose(a[...,:2],d['truth'][...,:2],rtol=0,atol=1e-12);assert np.allclose(a[...,4]*a[...,5]*(40/np.linalg.norm(a[...,:2],axis=-1))**2.5,d['truth'][...,5],rtol=0,atol=1e-12);return a,sh

def topology(name):
 if name=='T0':ue=r.UE.copy()
 else:ue=np.array([r.position(np.linalg.norm(r.UE[0]),a) for a in {'T1':[-5,5],'T2':[-20,0,20],'T3':np.linspace(-20,20,4)}[name]])
 h=r.steering(np.rad2deg(np.arctan2(ue[:,1],ue[:,0])),r.NT).conj();v=np.linalg.pinv(h);v/=np.linalg.norm(v,axis=0);g=r.PT/r.NOISE*(r.LAM/(4*np.pi))**2*abs(np.diag(h@v))**2/np.linalg.norm(ue,axis=1)**3;return ue,g,h,v

def I(pos,active,ref,sh,ue,scale,db):return scale*(active*ref)[...,None]*(40/np.maximum(np.linalg.norm(pos[...,None,:]-ue,axis=-1),1))**2.5*10**(db*(sh[...,:1]+sh[...,1:])/np.sqrt(2)/10)
def conditional(a,sh,n,seed):
 rng=np.random.default_rng(seed);shape=(*a.shape[:-1],n);vel=a[...,None,2:4];acc=rng.normal(0,.45,(*shape,2))+.65*a[...,None,7,None]*np.stack([-vel[...,1],vel[...,0]],-1);pos=a[...,None,:2]+.1*vel+.005*acc
 active=a[...,None,4].astype(bool);act=active^(rng.random(shape)<np.where(active,.14,.23));q=np.clip(5+.75*(a[...,None,5]-5)+rng.normal(0,.4,shape)+(rng.random(shape)<.18)*rng.normal(0,2,shape),.5,12.);ss=.6*sh[...,None,:]+.8*rng.standard_normal((*shape,sh.shape[-1]));return pos,act,q,ss

def optimize(samples,g,n):
 grid=e.powergrid(n,len(g));idx=np.rint(grid*n).astype(int);vals=np.stack([np.log2(1+g*(j/n)/(1+samples)).mean(-2) for j in range(n+1)],-2);obj=sum(vals[...,idx[:,k],k] for k in range(len(g)));i=obj.argmax(-1);return grid[i],obj.max(-1)
def rate(p,y,g):return np.log2(1+g*p/(1+y))
def water(y,g):
 n=(1+y)/g;s=np.sort(n,axis=-1);mu=(1+np.cumsum(s,axis=-1))/np.arange(1,len(g)+1);idx=np.sum(mu>=s,axis=-1)-1;level=np.take_along_axis(mu,idx[...,None],-1)[...,0];p=np.maximum(level[...,None]-n,0);assert np.allclose(p.sum(-1),1);return p
def ci(d,draw):
 b=d.mean(1)[draw].mean(1);return float(d.mean()),*np.quantile(b,[.025,.975])
def quant(x):return [float(np.quantile(x,q)) for q in (0,.05,.5,.95,1)]
def main():
 train,cal,*dev=load();rows=[];tracks=[];link=[];mcrows=[];toprows=[];raw={};rng=np.random.default_rng(BOOT);draw=np.concatenate([rng.integers(i*64,(i+1)*64,(4000,64)) for i in range(3)],1)
 for top in ('T0','T1','T2','T3'):
  ue,g,h,v=topology(top);k=len(g);n=20 if k==2 else 12;toprows.append(dict(top=top,ue=ue.tolist(),g=g.tolist(),cond=np.linalg.cond(h@h.conj().T),gram=(h@h.conj().T/r.NT).tolist(),max_corr=np.max(abs(h@h.conj().T/r.NT-np.eye(k)))))
  tr,ts=states(train,k);ca,cs=states(cal,k);ds=[states(d,k) for d in dev];a,sh=[np.concatenate([d[i].reshape(3,32,16,-1) for d in ds],axis=1).reshape(192,16,-1) for i in (0,1)];seeds=np.concatenate([d['seeds'].reshape(3,32) for d in dev],1).ravel();aa=a[:,2:-1];ss=sh[:,2:-1];samples=conditional(aa,ss,256,MC+k);independent=conditional(aa,ss,256,MC+100+k)
  caa=ca[[0,12,24]][:,[2,6,10,14]];css=cs[[0,12,24]][:,[2,6,10,14]];m1=conditional(caa,css,256,MC+200+k);m2=conditional(caa,css,2048,MC+300+k);m3=conditional(caa,css,4096,MC+400+k)
  for scale in (.25,1,4):
   for db in (3,6):
    y=I(a[:,3:,:2],a[:,3:,4],a[:,3:,5],sh[:,3:],ue,scale,db);trainy=I(tr[:,3:,:2],tr[:,3:,4],tr[:,3:,5],ts[:,3:],ue,scale,db);assert np.isfinite(y).all() and (y>=0).all();p0,_=optimize(trainy.reshape(-1,k),g,n);ps,obj=optimize(I(*samples,ue,scale,db),g,n);ev=I(*independent,ue,scale,db);cv=rate(ps[...,None,:],ev,g).sum(-1).mean(-1);cf=rate(p0,ev,g).sum(-1).mean(-1);pf,_=optimize(y[...,None,:],g,n);pc=water(y,g);methods={'equal':np.full_like(ps,1/k),'E':np.broadcast_to(p0,ps.shape),'S':ps,'F':pf,'Fcontinuous':pc};rates={m:rate(p,y,g) for m,p in methods.items()};R={m:u.sum(-1) for m,u in rates.items()};row=dict(top=top,scale=scale,shadow=db,k=k,grid_n=n,actions=len(e.powergrid(n,k)),g=g.tolist(),fixed_p=p0.tolist(),**{m:x.mean() for m,x in R.items()},conditional_S_minus_E=np.mean(cv-cf),conditional_selection_optimism=np.mean(obj-cv),pF_l1_equal_q=quant(abs(pf-1/k).sum(-1)),pS_l1_equal_q=quant(abs(ps-1/k).sum(-1)),F_zero_user=np.mean((pf==0).any(-1)),S_zero_user=np.mean((ps==0).any(-1)),F_grid_gap=np.mean(R['Fcontinuous']-R['F']))
    for m,b in [('F','E'),('S','E'),('F','S'),('F','equal')]:
     delta,lo,hi=ci(R[m]-R[b],draw);row.update({m+'_'+b:delta,m+'_'+b+'_lo':lo,m+'_'+b+'_hi':hi})
    grad=g/((1+y+g*pc)*np.log(2));l=(grad*(pc>1e-10)).sum(-1)/(pc>1e-10).sum(-1);assert np.max(np.where(pc>1e-10,abs(grad-l[...,None]),np.maximum(grad-l[...,None],0)))<1e-8
    for m,p in methods.items():
     row[m+'_ue_rate']=rates[m].mean((0,1)).tolist()
     for i,seed in enumerate(seeds):tracks.append(dict(top=top,scale=scale,shadow=db,seed=seed,method=m,rate=R[m][i].mean(),regret=(R['F'][i]-R[m][i]).mean(),user_rates=rates[m][i].mean(0).tolist()))
    rows.append(row);print(top,scale,db,'F-E',row['F_E'],'S-E',row['S_E'],'CI',row['S_E_lo'],row['S_E_hi'],flush=True)
    p1,_=optimize(I(*m1,ue,scale,db),g,n);p2,_=optimize(I(*m2,ue,scale,db),g,n);vv=I(*m3,ue,scale,db);dv=(rate(p2[...,None,:],vv,g)-rate(p1[...,None,:],vv,g)).sum(-1).mean(-1);mcrows.append(dict(top=top,scale=scale,shadow=db,states=12,p_l1=np.mean(abs(p1-p2).sum(-1)),value_delta_2048_minus_256=dv.mean(),max_abs_value_delta=np.max(abs(dv))))
    bs=scale*a[:,3:,4]*a[:,3:,5]*(40/np.linalg.norm(a[:,3:,:2],axis=-1))**2.5;active=a[:,3:,4]>0;dist=np.linalg.norm(a[:,3:,None,:2]-ue,axis=-1).min(-1);mask={'all':np.ones(active.shape,bool),'active':active,'off':~active,'near_10m':dist<10,**{m:np.broadcast_to((np.arange(192)//64==i)[:,None],active.shape) for i,m in enumerate(r.MOTIONS)}}
    for m,b in mask.items():
     if not b.any():continue
     link.append(dict(top=top,scale=scale,shadow=db,group=m,frames=b.sum(),BS_JNR=quant(bs[b]),BS_mean=bs[b].mean(),UE_JNR=quant(y[b]),UE_mean=y[b].mean(),SINR_equal=quant((g/k/(1+y))[b]),SNR_equal=(g/k).tolist(),effective_noise_spread=quant(np.ptp((1+y)/g,axis=-1)[b]),floor_count=int((np.linalg.norm(a[:,3:,None,:2]-ue,axis=-1)[b]<1).sum())))
    if top=='T0' or (top=='T2' and scale==4):raw.update({f'{top}_{scale}_{db}_{key}':v for key,v in dict(seeds=seeds,truth=y,ps=ps,pf=pf,p0=p0,conditional=cv,conditional_fixed=cf).items()})
  save('opportunities',rows);save('per_track',tracks);save('link_audit',link);save('mc_check',mcrows);save('topology',toprows)
 np.savez_compressed(O/'oracle_actions.npz',**raw)
if __name__=='__main__':main()
