"""EXP26d physical joint transition KNN. Run dev then blind, no test tuning."""
import sys,json,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'isac_v12'))
import evaluate as e
import numpy as np
O=Path(__file__).parent/'results';O.mkdir(exist_ok=True)
SEED=582000;BOOT=582901;MODES=['actual','sparse_ideal','continuous_ideal']
def load(n):return dict(np.load(e.O/(n+'.npz')))
def save(n,rows):
 if rows:
  with (O/(n+'.csv')).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def feat(t):
 mu=t['mu'][:,2:-1];r=np.linalg.norm(mu,axis=-1);j=mu/r[...,None];sd=np.sqrt(np.einsum('...i,...ij,...j->...',j,t['cov'][:,2:-1],j));a=t['age'][:,2:-1];s=np.where(a<0,-1,np.where(a==0,0,np.where(a<=3,1,2)));return np.stack([r,np.log(np.maximum(sd,.5))],-1),s,sd
def query(tobs,obs,tt,st,th,sc):
 ix,keys,bank,p,a=e.nearest(tobs,obs,th);ids={'physical_passive':ix};audit={}
 for m in MODES:
  f,s,_=feat(tt[m]);q,h,_=feat(st[m]);f=f.reshape(-1,2);s=s.ravel();out=ix.copy();fb=np.zeros(h.shape,int);dist=np.zeros(h.shape);avail=np.zeros(h.shape,int)
  for i,j in np.ndindex(h.shape):
   if h[i,j]<0:continue
   order=sorted(range(3),key=lambda z:(abs(z-h[i,j]),z));pool=np.flatnonzero(s==order[0]);n=0
   for z in order[1:]:
    if len(pool)>=64:break
    pool=np.r_[pool,np.flatnonzero(s==z)];n+=1
   avail[i,j]=len(pool)
   if len(pool)<64:fb[i,j]=3;continue
   c=((bank[pool]-keys[i,j])**2).sum(-1)+(((f[pool]-q[i,j])/sc[m])**2).sum(-1);k=np.lexsort((pool,c))[:64];out[i,j]=pool[k];dist[i,j]=np.sqrt(c[k]).mean();fb[i,j]=n
  assert np.array_equal(out[h<0],ix[h<0]);ids[m]=out;audit[m]=(fb,dist,avail)
 return ids,audit,(ix,keys,bank,p,a)
def joint(d,sh):
 et=[]
 for seed in d['seeds']:
  z=np.random.default_rng(int(seed)+247000).standard_normal((16,3))
  for t in range(1,16):z[t]=.6*z[t-1]+.8*z[t]
  et.append(10**(sh*(z[:,:1]+z[:,1:])/np.sqrt(2)/10))
 tr=d['truth'][:,3:];ref=tr[...,5]*(tr[...,2]/40)**2.5;assert np.all((ref==0)|((ref>=.5-1e-10)&(ref<=12+1e-10)));return tr[...,:2],ref,np.array(et)[:,3:]
def physical(x,r,et):return r[...,None]*(40/np.maximum(np.linalg.norm(x[...,None,:]-e.UE,axis=-1),1))**2.5*et
def groups(d,st):
 a=st['actual']['age'][:,2:-1];wrong=st['actual']['used']&(abs(d['obs'][...,2]-d['truth'][...,2])>5);return {'all':np.ones(a.shape,bool),'anchored':a>=0,'unanchored':a<0,'anchor_now':a==0,'loss_1_3':(a>=1)&(a<=3),'loss_4_plus':a>=4,'active':d['truth'][:,2:-1,5]>0,'off':d['truth'][:,2:-1,5]==0,'ever_wrong':np.maximum.accumulate(wrong,axis=1)[:,2:-1],**{m:np.broadcast_to((np.arange(len(a))//(len(a)//3)==i)[:,None],a.shape) for i,m in enumerate(e.MOTIONS)}}
def predict(train,d,tt,st,th,sc,sh):
 ids,au,aux=query(train['obs'],d['obs'],tt,st,th,sc);ix,keys,bank,p,a=aux;x,r,et=joint(train,sh);x=x.reshape(-1,2);r=r.ravel();et=et.reshape(-1,2);tr=physical(x,r,et);y=physical(*joint(d,sh));rad=e.radiation(train,sh,2)[:,3:].reshape(-1,2);assert np.allclose(tr,rad*e.transfer(x,e.UE));assert np.allclose(y,e.radiation(d,sh,2)[:,3:]*e.transfer(d['truth'][:,3:,:2],e.UE))
 geo=e.geometry_samples(train,d,tt,st,ix,keys,bank,p,a);pos={m:x[ii] for m,ii in ids.items()};pred={m:physical(pos[m],r[ii],et[ii]) for m,ii in ids.items()}
 for m,ii in ids.items():assert np.array_equal(pred[m],tr[ii]) and np.all(np.isfinite(pred[m])) and np.all(pred[m]>=0)
 mask=st['actual']['age'][:,2:-1]<0;assert np.array_equal(pred['actual'][mask],pred['physical_passive'][mask]);pred['passive_empirical']=tr[ix];assert np.array_equal(pred['physical_passive'],pred['passive_empirical'])
 for m,k in [('geometry_prior','geometry_prior'),('v13_actual','actual'),('v13_continuous','continuous_ideal')]:pos[m]=geo[k];pred[m]=rad[ix]*e.transfer(pos[m],e.UE)
 dx=x-train['truth'][:,2:-1,:2].reshape(-1,2);pos['ideal_reanchor']=d['truth'][:,2:-1,None,:2]+dx[ix];pred['ideal_reanchor']=physical(pos['ideal_reanchor'],r[ix],et[ix]);ro=train['obs'].copy();qo=d['obs'].copy();ro[...,6:8]=ro[...,:2];qo[...,6:8]=qo[...,:2];ri,*_=e.nearest(ro,qo,th);pred['raw_passive']=tr[ri];pred['equal']=None;pred['future_oracle']=y[...,None,:]
 if (O/'mix_config.json').exists():
  from mix import mix
  schedule=json.loads((O/'mix_config.json').read_text())['selected']['schedule'];age=st['actual']['age'][:,2:-1];pred['safe_mix']=mix(pred['actual'],pred['physical_passive'],age,schedule);pos['safe_mix']=mix(pos['actual'],pos['physical_passive'],age,schedule)
 return pred,pos,y,ids,au

def evaluate(name,train,d,tt,st,th,sc):
 g=groups(d,st);ntr=len(d['seeds']);rng=np.random.default_rng(BOOT);draw=np.concatenate([rng.integers(0,ntr//3,(4000,ntr//3))+i*ntr//3 for i in range(3)],1);rows=[];pairs=[];geom=[];support=[];tracks=[];per=[];front=[]
 for m in e.MODES:
  f,s,sd=feat(st[m]);err=f[...,0]-d['truth'][:,3:,2]
  for k,b in g.items():
   if b.any():tracks.append(dict(method=m,group=k,frames=b.sum(),rmse=np.sqrt(np.mean(err[b]**2)),coverage=np.mean(abs(err[b])<=1.644854*sd[b]),width=np.mean(3.289708*sd[b]),updates=st[m]['used'][:,2:-1][b].sum(),tracks_with_anchor=st[m]['used'].any(1).sum()))
 obs=d['obs'];tr=d['truth'];au=d['audit'];p,a,allow,det=e.measurements(obs,th)
 for i,m in enumerate(['all']+e.MOTIONS):
  b=np.ones(det.shape,bool) if i==0 else np.broadcast_to((np.arange(ntr)//(ntr//3)==i-1)[:,None],det.shape);z=b&det;null=b&np.isfinite(au[...,0]);front.append(dict(group=m,frames=b.sum(),detect=det[b].mean(),valid_range=(det&(abs(obs[...,2]-tr[...,2])<=5))[b].mean(),false_alarm=(au[...,0][null]>th).mean(),echo_retention=np.median(au[...,3][b]),clutter_max=au[...,5][b].max(),echo_residual_detected=np.median(au[...,4][z]),power_rmse_before=np.sqrt(np.mean((np.maximum(0,obs[...,0])-tr[...,5])[b]**2)),power_rmse_after=np.sqrt(np.mean((np.maximum(0,p)-tr[...,5])[b]**2)),cov_before=au[...,1][b].mean(),cov_after=np.where(det,au[...,2],au[...,1])[b].mean()))
 for sh in (3.,6.):
  pred,pos,y,ids,aud=predict(train,d,tt,st,th,sc,sh);rt=d['truth'][:,3:,2]
  if sh==3:
   for m,x in pos.items():
    r=np.linalg.norm(x,axis=-1);dd=np.linalg.norm(x[...,None,:]-e.UE,axis=-1);lo,hi=np.quantile(r,[.05,.95],axis=-1)
    for k,b in g.items():
     if b.any():geom.append(dict(method=m,group=k,frames=b.sum(),rmse=np.sqrt(np.mean((r.mean(-1)[b]-rt[b])**2)),coverage=np.mean(((rt>=lo)&(rt<=hi))[b]),width=np.mean((hi-lo)[b]),rmin=r[b].min(),rmax=r[b].max(),near1=(dd[b]<1).sum(),near3=(dd[b]<3).sum(),near5=(dd[b]<5).sum()))
   for m,(fb,dist,av) in aud.items():
    for k,b in g.items():
     if b.any():support.append(dict(method=m,group=k,frames=b.sum(),merge1=(fb[b]==1).sum(),merge2=(fb[b]==2).sum(),fallback=(fb[b]==3).sum(),distance=dist[b].mean(),candidates=av[b].mean(),ess=64))
  for n in (20,200):
   grid=e.powergrid(n,2);real=np.log2(1+e.G*grid/(1+y[...,None,:]));oracle=real.sum(-1).max(-1);results={}
   for m,s in pred.items():
    if s is None:ind=np.full(y.shape[:2],n//2);cr=co=tail=w=lc=mae=center=np.full(y.shape[:2],np.nan)
    else:
     val=np.concatenate([np.log2(1+e.G*c/(1+s[...,None,:])).sum(-1).mean(-2) for c in np.array_split(grid,(len(grid)+15)//16)],-1);ind=val.argmax(-1);cr,co,tail,w=e.metrics(s,y);lc=e.metrics(np.log1p(s),np.log1p(y))[0];err=val-real.sum(-1);mae=abs(err).mean(-1);center=abs(err-err.mean(-1,keepdims=True)).mean(-1)
    u=np.take_along_axis(real,ind[...,None,None],axis=-2).squeeze(-2);rate=u.sum(-1);results[m]=(rate,cr);loss=oracle-rate
    for k,b in g.items():
     if not b.any() or (n!=20 and k!='all'):continue
     c=cr[b];top=np.sort(c)[-max(1,int(np.ceil(.01*len(c)))):];rows.append(dict(shadow=sh,grid=n+1,method=m,group=k,frames=b.sum(),rate=rate[b].mean(),ue1=u[...,0][b].mean(),ue2=u[...,1][b].mean(),regret=loss[b].mean(),zero_power=((ind==0)|(ind==n))[b].mean(),crps=c.mean(),median_crps=np.median(c),p95_crps=np.quantile(c,.95),top1=top.sum()/c.sum() if c.sum()>0 else np.nan,coverage=co[b].mean(),upper_tail=tail[b].mean(),width=w[b].mean(),log_crps=lc[b].mean(),curve_mae=mae[b].mean(),center_mae=center[b].mean()))
    if n==20:
     for i,seed in enumerate(d['seeds']):per.append(dict(shadow=sh,method=m,seed=seed,motion=e.MOTIONS[i//(ntr//3)],rate=rate[i].mean(),crps=cr[i].mean(),anchors=st['actual']['used'][i].sum()))
   for m,bm in (([('safe_mix','physical_passive'),('safe_mix','actual')] if 'safe_mix' in pred else [])+[('actual','physical_passive'),('actual','v13_actual'),('actual','geometry_prior'),('actual','raw_passive'),('sparse_ideal','actual'),('continuous_ideal','actual'),('ideal_reanchor','continuous_ideal')]):
    for k,b in g.items():
     if not b.any() or (n!=20 and k!='all'):continue
     den=b.sum(1)[draw].sum(1);ok=den>0
     for metric,j in [('rate',0),('crps',1)]:
      diff=results[m][j]-results[bm][j];bt=(diff*b).sum(1)[draw].sum(1)[ok]/den[ok];pairs.append(dict(shadow=sh,grid=n+1,group=k,method=m,baseline=bm,metric=metric,delta=diff[b].mean(),lo=np.quantile(bt,.025),hi=np.quantile(bt,.975)))
   print(name,sh,n+1,[(m,round(v[0].mean(),6),round(v[1].mean(),4)) for m,v in results.items()],flush=True)
  np.savez_compressed(O/(name+'_samples_'+str(int(sh))+'.npz'),**{'ids_'+m:i for m,i in ids.items()},**{'I_'+m:s for m,s in pred.items() if s is not None},truth=y)
 for k,v in [('metrics',rows),('paired',pairs),('geometry',geom),('support',support),('tracks',tracks),('per_track',per),('frontend',front)]:save(name+'_'+k,v)

def setup():
 train,cal,test=[load(n) for n in ('train','cal','test')];th=float(np.quantile(cal['audit'][...,0],.95,method='higher'));e.TH=th;p,a,allow,_=e.measurements(cal['obs'],th);re=cal['obs'][...,2]-cal['truth'][...,2];ae=a-cal['truth'][...,3];rr=float(np.clip(np.mean(re[allow]**2),1,100));ra=float(np.deg2rad(np.clip(np.sqrt(np.mean(ae[p>=.12]**2)),.5,5))**2);tt,ct,st=[e.all_tracks(d,th,rr,ra) for d in (train,cal,test)];sc={}
 for m in MODES:
  f,s,_=feat(tt[m]);sc[m]=np.maximum(f[s>=0].std(0),[1.,.2])
 config=dict(threshold=th,Rr=rr,Ra=ra,scales={m:s.tolist() for m,s in sc.items()},neighbors=64,sd_floor=.5,scale_floors=[1,.2],state_merge='adjacent then fallback',blind_seed=SEED,blind_count_per_motion=32,bootstrap=BOOT,primary='3dB 21 actions actual vs physical_passive and v13_actual',numpy=np.__version__);path=O/'frozen_config.json';assert not path.exists() or json.loads(path.read_text())==config;path.write_text(json.dumps(config,indent=2));print(config,flush=True)
 ids,_,_=query(train['obs'],test['obs'],tt,st,th,sc);obs=test['obs'].copy();obs[:,8:]=999;alt={**st,'actual':e.track(obs,th,rr,ra)};ii,_,_=query(train['obs'],obs,tt,alt,th,sc);assert np.array_equal(ids['actual'][:,:6],ii['actual'][:,:6]);assert np.array_equal(ids['physical_passive'][:,:6],ii['physical_passive'][:,:6]);assert np.array_equal(st['actual']['mu'][:,:8],alt['actual']['mu'][:,:8]);print('causality passed',flush=True)
 return train,cal,test,tt,ct,st,th,rr,ra,sc

def main():
 train,cal,test,tt,ct,st,th,rr,ra,sc=setup()
 if sys.argv[1]=='dev':evaluate('cal',train,cal,tt,ct,th,sc);evaluate('dev',train,test,tt,st,th,sc)
 elif sys.argv[1]=='blind':
  path=O/'blind.npz';assert not set(SEED+i*100+j for i in range(3) for j in range(32))&set(np.r_[train['seeds'],cal['seeds'],test['seeds']]);
  if not path.exists():np.savez_compressed(path,**e.capture(SEED,32,.35,False))
  d=dict(np.load(path));evaluate('blind',train,d,tt,e.all_tracks(d,th,rr,ra),th,sc)
if __name__=='__main__':main()
