"""EXP26c: causal measurements -> joint empirical geometry/radiation -> fixed ZF rate.
Truth only in training residual bank, independent calibration, oracle ablations and scoring.
"""
from replay import *
import csv, json
DT=.1; F4=np.eye(4); F4[:2,2:]=DT*np.eye(2); B=np.vstack((.5*DT**2*np.eye(2),DT*np.eye(2))); Q4=36*B@B.T; EYE=np.eye(4)
MODES=['passive_track','actual','sparse_ideal','continuous_ideal']
def save(name,rows):
 with (O/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def update(x,c,z,h,J,R,angular=False,gate=True):
 e=z-h
 if angular:e=(e+np.pi)%(2*np.pi)-np.pi
 S=float(J@c@J+R)
 if gate and e**2/S>9:return x,c,False
 K=c@J/S; A=EYE-np.outer(K,J);return x+K*e,A@c@A.T+R*np.outer(K,K),True

def measurements(obs,threshold):
 detected=obs[...,5]>threshold
 # raw power and DOA for association, separated power and DOA for estimation
 good=detected&(obs[...,2]>51)&(obs[...,2]<109)&((obs[...,0]<.12)|(abs(obs[...,3]-obs[...,1])<=8))
 allowed=np.zeros_like(good);allowed[:,1:]=good[:,1:]&good[:,:-1]&(abs(np.diff(obs[...,2],axis=1))<=5)&(abs(np.diff(obs[...,3],axis=1))<=5)
 pp=np.where(detected,obs[...,6],obs[...,0]);aa=np.where(detected,obs[...,7],obs[...,1])
 return pp,aa,allowed,detected

def track(obs,threshold,Rr,Ra,mode='actual',oracle=None,schedule=None):
 assert (oracle is None)==(mode in ('passive_track','actual'))
 p,a,allowed,detected=measurements(obs,threshold);nn,tt=p.shape
 pred=np.empty((nn,tt,2)); cov=np.empty((nn,tt,2,2)); used=np.zeros((nn,tt),bool);age=np.full((nn,tt),-1);post=np.empty((nn,tt,2)); 
 for i in range(nn):
  x=np.array([79.5,0.,0.,0.]);c=np.diag([144.,225.,64.,64.]);last=-1
  for t in range(tt):
   if p[i,t]>=.12:
    rr=x[:2]@x[:2];j=np.array([-x[1]/rr,x[0]/rr,0,0]);x,c,_=update(x,c,np.deg2rad(a[i,t]),np.arctan2(x[1],x[0]),j,Ra,True)
   use=(mode=='actual' and allowed[i,t]) or (mode=='sparse_ideal' and schedule[i,t]) or mode=='continuous_ideal'
   if use:
    r=np.linalg.norm(x[:2]);j=np.r_[x[:2]/r,0.,0.];z=obs[i,t,2] if mode=='actual' else oracle[i,t];x,c,used[i,t]=update(x,c,z,r,j,Rr if mode=='actual' else .01,gate=(mode=='actual'))
   if used[i,t]:last=t
   if last>=0:age[i,t]=t-last
   post[i,t]=x[:2];x=F4@x;c=F4@c@F4.T+Q4;pred[i,t]=x[:2];cov[i,t]=c[:2,:2]
 return dict(mu=pred,cov=cov,used=used,age=age,post=post)
def all_tracks(data,threshold,Rr,Ra):
 obs=data['obs'];out={m:track(obs,threshold,Rr,Ra,m) for m in MODES[:2]}
 for m in MODES[2:]:out[m]=track(obs,threshold,Rr,Ra,m,data['truth'][...,2],out['actual']['used'])
 return out

def features(p,a):
 p=np.maximum(0,p);angle=(p[:,2:]*a[:,2:]+.65*p[:,1:-1]*a[:,1:-1]+.35*p[:,:-2]*a[:,:-2])/(.02+p[:,2:]+.65*p[:,1:-1]+.35*p[:,:-2]);return np.stack([np.log1p(p[:,2:])/.20,np.log1p(.65*p[:,1:-1]+.35*p[:,:-2])/.35,angle/7],axis=-1)
def nearest(train_obs,test_obs,threshold):
 p,a,*_=measurements(train_obs,threshold);q,b,*_=measurements(test_obs,threshold);bank=features(p[:,:-1],a[:,:-1]).reshape(-1,3);keys=features(q[:,:-1],b[:,:-1]);ix=[]
 for k in keys.reshape(-1,3):
  cost=np.sum((bank-k)**2,axis=1);ids=np.argpartition(cost,63)[:64];ix.append(ids[np.argsort(cost[ids],kind='stable')])
 return np.array(ix).reshape(*keys.shape[:2],64),keys,bank,q,b

def transfer(pos,ue):
 r=np.linalg.norm(pos,axis=-1);d=np.linalg.norm(pos[...,None,:]-ue,axis=-1);return (r[...,None]/np.maximum(d,1.))**2.5

def geometry_samples(train,test,tt,st,ix,keys,bank,p,a):
 # Original geometry prior with passive bearing anchor; same neighbor index for every method.
 future=train['truth'][:,3:].reshape(-1,6);cur=train['truth'][:,2:-1].reshape(-1,6);trp,tra,*_=measurements(train['obs'],TH)
 anchor=np.where(trp[:,2:-1]>=.12,tra[:,2:-1],7*bank[:,2].reshape(trp[:,2:-1].shape)).ravel()
 strong=p[:,2:-1]>=.12;ang=np.where(strong[...,None],a[:,2:-1,None]+(future[:,3]-anchor)[ix],future[:,3][ix]);r=future[:,2][ix];rad=np.deg2rad(ang)
 out={'geometry_prior':r[...,None]*np.stack([np.cos(rad),np.sin(rad)],-1)}
 # Paired residual resampling: retain training record's radiation and whitened geometric error together.
 for m in MODES:
  tr=tt[m];te=st[m];L=np.linalg.cholesky(tr['cov'][:,2:-1]);res=train['truth'][:,3:,:2]-tr['mu'][:,2:-1];z=np.linalg.solve(L,res[...,None]).squeeze(-1).reshape(-1,2)
  Ltest=np.linalg.cholesky(te['cov'][:,2:-1]);out[m]=te['mu'][:,2:-1,None,:]+np.einsum('...ij,...sj->...si',Ltest,z[ix]);
 return out

def radiation(data,shadow,k):
 out=[]
 for seed in data['seeds']:
  rng=np.random.default_rng(int(seed)+247000);z=rng.standard_normal((16,k+1))
  for t in range(1,16):z[t]=.6*z[t-1]+.8*z[t]
  out.append(10**(shadow*(z[:,:1]+z[:,1:])/np.sqrt(2)/10))
 return data['truth'][...,5,None]*np.array(out)

def metrics(samples,truth):
 ordered=np.sort(samples,axis=-2);n=ordered.shape[-2];w=(2*np.arange(n)+1-n)/n**2;crps=(abs(ordered-truth[...,None,:]).mean(-2)-np.einsum('...sk,s->...k',ordered,w)).mean(-1)
 lo,hi=np.quantile(samples,[.05,.95],axis=-2);return crps,((truth>=lo)&(truth<=hi)).mean(-1), (truth>hi).mean(-1),(hi-lo).mean(-1)
def powergrid(n,k):
 if k==2:return np.column_stack((np.linspace(0,1,n+1),np.linspace(1,0,n+1)))
 from itertools import combinations
 return np.array([c for c in compositions(n,k)])/n
def compositions(n,k):
 if k==1:yield (n,);return
 for i in range(n+1):
  for r in compositions(n-i,k-1):yield (i,)+r

def waterfill(truth,g):
 n=(1+truth)/g; s=np.sort(n,axis=-1);mu=(1+np.cumsum(s,axis=-1))/np.arange(1,len(g)+1);idx=np.sum(mu>=s,axis=-1)-1;lvl=np.take_along_axis(mu,idx[...,None],axis=-1)[...,0];p=np.maximum(lvl[...,None]-n,0);assert np.allclose(p.sum(-1),1);return np.log2(1+g*p/(1+truth)).sum(-1)

def compare(pred,truth,g,grid):
 real=np.log2(1+g*grid/(1+truth[...,None,:])).sum(-1);oracle=real.max(-1);res={};
 for m,s in pred.items():
  if s is None:
   rate=np.log2(1+g/len(g)/(1+truth)).sum(-1);res[m]=(rate,oracle-rate,np.full_like(rate,np.nan),np.full_like(rate,np.nan),np.full_like(rate,np.nan),np.full_like(rate,np.nan),np.full_like(rate,np.nan),np.full_like(rate,np.nan));continue
  # Chunk action axis to bound memory; public actions identical across methods.
  val=np.concatenate([np.log2(1+g*chunk/(1+s[...,None,:])).sum(-1).mean(-2) for chunk in np.array_split(grid,max(1,(len(grid)+15)//16))],axis=-1);ind=val.argmax(-1);rate=np.take_along_axis(real,ind[...,None],-1)[...,0];cr,co,tail,width=metrics(s,truth);err=val-real;center=err-err.mean(-1,keepdims=True);res[m]=(rate,oracle-rate,cr,co,tail,width,abs(err).mean(-1),abs(center).mean(-1))
 return res

def main():
 global TH
 train,cal,test=[dict(np.load(O/(m+'.npz'))) for m in ['train','cal','test']];assert not set(train['seeds'])&set(test['seeds']) and not set(cal['seeds'])&(set(train['seeds'])|set(test['seeds']))
 TH=float(np.quantile(cal['audit'][...,0],.95,method='higher'));p,a,allow,det=measurements(cal['obs'],TH)
 # Estimate actual measurement variances on independent calibration only, fixed gates inherited from v1.2.
 re=cal['obs'][...,2]-cal['truth'][...,2];ae=a-cal['truth'][...,3];Rr=float(np.clip(np.mean(re[allow]**2),1,100));Ra=float(np.deg2rad(np.clip(np.sqrt(np.mean(ae[p>=.12]**2)),.5,5))**2)
 tt,ct,st=[all_tracks(d,TH,Rr,Ra) for d in (train,cal,test)]
 # Invariance check: deployable track takes no truth; changing future measurements cannot affect earlier outputs.
 altered=test['obs'].copy();altered[:,8:]=999;check=track(altered,TH,Rr,Ra);assert np.array_equal(check['mu'][:,:8],st['actual']['mu'][:,:8]);assert np.array_equal(check['cov'][:,:8],st['actual']['cov'][:,:8]);assert np.array_equal(check['used'][:,:8],st['actual']['used'][:,:8])
 print('calibration',TH,Rr,np.rad2deg(np.sqrt(Ra)),flush=True)
 truth=test['truth'];pp,aa,allow,det=measurements(test['obs'],TH);au=test['audit'];raw=test['obs'];front=[]; groups={'all':np.ones(det.shape,bool),**{m:np.broadcast_to((np.arange(len(truth))//32==i)[:,None],det.shape) for i,m in enumerate(MOTIONS)}}
 for m,mask in groups.items():
  def mean(x):return np.mean(x[mask])
  front.append(dict(group=m,frames=int(mask.sum()),detect=mean(det),valid_range=mean(det&(abs(raw[...,2]-truth[...,2])<=5)),false_alarm=np.nanmean((au[...,0]>TH)[mask&np.isfinite(au[...,0])]),echo_retention=np.median(au[...,3][mask]),clutter_max=au[...,5][mask].max(),echo_residual_detected=np.median(au[...,4][mask&det]),power_rmse_before=np.sqrt(mean((np.maximum(0,raw[...,0])-truth[...,5])**2)),power_rmse_after=np.sqrt(mean((np.maximum(0,pp)-truth[...,5])**2)),cov_before=mean(au[...,1]),cov_after=mean(np.where(det,au[...,2],au[...,1]))))
 save('frontend',front)
 # One-frame-ahead range calibration based on radial delta-method variance, quantile of standardized errors.
 trrows=[]; pairs=[];rng=np.random.default_rng(481001);draws=np.concatenate([rng.integers(0,32,(4000,32))+i*32 for i in range(3)],axis=1)
 actual_age=st['actual']['age'][:,2:-1];wrong=st['actual']['used']&(abs(raw[...,2]-truth[...,2])>5);recent_wrong=np.maximum.accumulate(wrong,axis=1)[:,2:-1]
 group={'all':np.ones(actual_age.shape,bool),**{m:v[:,2:-1] for m,v in groups.items() if m!='all'},'active_current':truth[:,2:-1,5]>0,'off_current':truth[:,2:-1,5]==0,'never_anchor_yet':actual_age<0,'anchor_now':actual_age==0,'loss_1_3':(actual_age>=1)&(actual_age<=3),'loss_4_plus':actual_age>=4,'ever_wrong_anchor':recent_wrong,'no_wrong_anchor_yet':~recent_wrong,'never_anchor_trajectory':np.broadcast_to(~st['actual']['used'].any(1)[:,None],actual_age.shape)}
 def range_stats(t,d):
  mu=t['mu'][:,2:-1];r=np.linalg.norm(mu,axis=-1);j=mu/r[...,None];sd=np.sqrt(np.einsum('...i,...ij,...j->...',j,t['cov'][:,2:-1],j));return r-d['truth'][:,3:,2],sd
 for m in MODES:
  err,sd=range_stats(st[m],test);ec,sc=range_stats(ct[m],cal);factor=float(np.quantile(abs(ec)/sc,.9,method='higher'))
  for name,mask in group.items():
   if not mask.any():continue
   trrows.append(dict(method=m,group=name,frames=int(mask.sum()),rmse=np.sqrt(np.mean(err[mask]**2)),bias=np.mean(err[mask]),nominal90=np.mean(abs(err[mask])<=1.644854*sd[mask]),calibrated90=np.mean(abs(err[mask])<=factor*sd[mask]),halfwidth_calibrated=np.mean(factor*sd[mask]),cal_factor=factor,update_fraction=np.mean(st[m]['used'][:,2:-1][mask])))
  if m=='actual':
   e0,_=range_stats(st['passive_track'],test);bt=np.sqrt((err**2).mean(1)[draws].mean(1))-np.sqrt((e0**2).mean(1)[draws].mean(1));print('range paired',np.sqrt(np.mean(err**2))-np.sqrt(np.mean(e0**2)),np.quantile(bt,[.025,.975]),'tracks',st[m]['used'].any(1).sum(),'wrong anchors',wrong.sum(),flush=True)
   pairs.append(dict(metric='range_rmse',shadow='',grid='',group='all',method=m,baseline='passive_track',delta=np.sqrt(np.mean(err**2))-np.sqrt(np.mean(e0**2)),lo=np.quantile(bt,.025),hi=np.quantile(bt,.975)))
 save('tracking',trrows)
 ix,keys,bank,p,a=nearest(train['obs'],test['obs'],TH);geo=geometry_samples(train,test,tt,st,ix,keys,bank,p,a)
 # Truth geometry NEVER used in actual/pure passive prediction. Recompute with poisoned confirmation truth, track arrays held fixed.
 poisoned={**test,'truth':np.full_like(test['truth'],np.nan)};gp=geometry_samples(train,poisoned,tt,st,ix,keys,bank,p,a);assert np.array_equal(geo['actual'],gp['actual']);
 rows=[];scan=[];sample_audit=[];representative=[]
 for shadow in (3.,6.):
  trrad=radiation(train,shadow,2)[:,3:].reshape(-1,2);terad=radiation(test,shadow,2)[:,3:];truthI=terad*transfer(truth[:,3:,:2],UE);rawI=trrad*transfer(train['truth'][:,3:,:2].reshape(-1,2),UE)
  pred={'equal':None,'passive_empirical':rawI[ix],**{m:trrad[ix]*transfer(pos,UE) for m,pos in geo.items()},'future_oracle':truthI[...,None,:]}
  for m,pos in geo.items():
   rg=np.linalg.norm(pos,axis=-1);lo,hi=np.quantile(rg,[.05,.95],axis=-1);rt=truth[:,3:,2];sample_audit.append(dict(shadow=shadow,method=m,rmse_of_sample_mean=np.sqrt(np.mean((rg.mean(-1)-rt)**2)),sample90=np.mean((rt>=lo)&(rt<=hi)),sample_width=np.mean(hi-lo),distance_floor_hits=np.sum(np.linalg.norm(pos[...,None,:]-UE,axis=-1)<1)))
  for n in (20,80,200):
   res=compare(pred,truthI,G,powergrid(n,2));
   for name,mask in group.items():
    if not mask.any():continue
    if n!=20 and name!='all':continue
    for m,vals in res.items():rows.append(dict(shadow=shadow,grid=n+1,group=name,method=m,frames=int(mask.sum()),**dict(zip(['rate','regret','crps','coverage90','upper_tail','width90','realized_curve_mae','centered_curve_mae'],[np.mean(z[mask]) for z in vals]))))
    for m,b in [('actual','geometry_prior'),('actual','passive_track'),('actual','passive_empirical'),('sparse_ideal','actual'),('continuous_ideal','actual')]:
     d=res[m][0]-res[b][0];den=mask.sum(1)[draws].sum(1);valid=den>0;bt=(d*mask).sum(1)[draws].sum(1)[valid]/den[valid];pairs.append(dict(metric='rate',shadow=shadow,grid=n+1,group=name,method=m,baseline=b,delta=d[mask].mean(),lo=np.quantile(bt,.025),hi=np.quantile(bt,.975)))
   print('sumrate',shadow,n+1,[(m,round(v[0].mean(),6),round(v[2].mean(),4)) for m,v in res.items()],flush=True)
  # Frozen-observation opportunity scan only. Symmetric UEs at fixed radius, vary separation, K, radiation scale.
  for k in (2,3,4):
   for half in (5.,float(np.rad2deg(np.arctan(.2))),20.):
    ang=np.linspace(-half,half,k);ue=np.stack((np.cos(np.deg2rad(ang)),np.sin(np.deg2rad(ang))),-1)*np.linalg.norm(UE[0]);hh=steering(ang,NT).conj();vv=np.linalg.pinv(hh);vv/=np.linalg.norm(vv,axis=0);gg=PT/NOISE*(LAM/(4*np.pi))**2*abs(np.diag(hh@vv))**2/np.linalg.norm(ue,axis=1)**3
    for scale in (.25,1.,4.):
     it=scale*radiation(test,shadow,k)[:,3:]*transfer(truth[:,3:,:2],ue);eq=np.log2(1+gg/k/(1+it)).sum(-1);oracle=waterfill(it,gg);scan.append(dict(shadow=shadow,k=k,half_angle=half,scale=scale,mean_gain=np.mean(gg),max_channel_corr=np.max(abs(hh@hh.conj().T/NT-np.eye(k))),equal=eq.mean(),oracle=oracle.mean(),opportunity=(oracle-eq).mean()))
   # Representatives fixed by design before inspecting opportunity outputs, not chosen by gains.
  for k,half,scale in [(2,5.,1.),(3,20.,4.),(4,20.,1.)]:
   ang=np.linspace(-half,half,k);ue=np.stack((np.cos(np.deg2rad(ang)),np.sin(np.deg2rad(ang))),-1)*np.linalg.norm(UE[0]);hh=steering(ang,NT).conj();vv=np.linalg.pinv(hh);vv/=np.linalg.norm(vv,axis=0);gg=PT/NOISE*(LAM/(4*np.pi))**2*abs(np.diag(hh@vv))**2/np.linalg.norm(ue,axis=1)**3
   rad=scale*radiation(train,shadow,k)[:,3:].reshape(-1,k);it=scale*radiation(test,shadow,k)[:,3:]*transfer(truth[:,3:,:2],ue);base=rad*transfer(train['truth'][:,3:,:2].reshape(-1,2),ue);ppp={'equal':None,'passive_empirical':base[ix],**{m:rad[ix]*transfer(pos,ue) for m,pos in geo.items()},'future_oracle':it[...,None,:]};ggg=powergrid(12 if k>2 else 20,k);rr=compare(ppp,it,gg,ggg)
   for m,vals in rr.items():
    d=vals[0]-rr['geometry_prior'][0];bt=d.mean(1)[draws].mean(1);representative.append(dict(shadow=shadow,k=k,half_angle=half,scale=scale,actions=len(ggg),method=m,rate=vals[0].mean(),regret=vals[1].mean(),crps=vals[2].mean(),delta_vs_prior=d.mean(),lo=np.quantile(bt,.025),hi=np.quantile(bt,.975)))
 save('sumrate',rows);save('paired',pairs);save('opportunity',scan);save('sample_geometry',sample_audit);save('representative',representative)
 np.savez_compressed(O/'tracks.npz',**{m+'_'+k:v for m,d in st.items() for k,v in d.items()});(O/'config.json').write_text(json.dumps(dict(threshold=TH,Rr=Rr,Ra=Ra,seed_bootstrap=481001,train=108,cal=36,test=96,grid=[21,81,201],G=G.tolist(),numpy=np.__version__),indent=2));print('done',flush=True)
if __name__=='__main__':main()
