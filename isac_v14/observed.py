from scan import *
from mix import mix

def setup(train,cal):
 th=float(np.quantile(cal['audit'][...,0],.95,method='higher'));p,a,allow,_=e.measurements(cal['obs'],th);re=cal['obs'][...,2]-cal['truth'][...,2];ae=a-cal['truth'][...,3];rr=float(np.clip(np.mean(re[allow]**2),1,100));ra=float(np.deg2rad(np.clip(np.sqrt(np.mean(ae[p>=.12]**2)),.5,5))**2);tt=e.all_tracks(train,th,rr,ra);sc={}
 for m in z.MODES:
  f,s,_=z.feat(tt[m]);sc[m]=np.maximum(f[s>=0].std(0),[1.,.2])
 return th,rr,ra,tt,sc

def predict(train,d,tt,st,th,sc,ue,db):
 k=len(ue);ids,au,aux=z.query(train['obs'],d['obs'],tt,st,th,sc);ix,keys,bank,p,a=aux;future=train['truth'][:,3:].reshape(-1,6);cur=train['truth'][:,2:-1].reshape(-1,6);x=future[:,:2];rad=e.radiation(train,db,k)[:,3:].reshape(-1,k);tr=rad*e.transfer(x,ue);y=e.radiation(d,db,k)[:,3:]*e.transfer(d['truth'][:,3:,:2],ue);ref=rad*(future[:,2,None]/40)**2.5;assert np.allclose(tr,ref*(40/np.maximum(np.linalg.norm(x[:,None,:]-ue,axis=-1),1))**2.5)
 preds={m:tr[ii] for m,ii in ids.items()};pos={m:x[ii] for m,ii in ids.items()};age=st['actual']['age'][:,2:-1];assert np.array_equal(preds['actual'][age<0],preds['physical_passive'][age<0]);preds['safe_mix']=mix(preds['actual'],preds['physical_passive'],age,(4,2,1));pos['safe_mix']=mix(pos['actual'],pos['physical_passive'],age,(4,2,1));assert np.array_equal(preds['safe_mix'][age<0],np.tile(preds['physical_passive'][age<0],(1,4,1)))
 ro=train['obs'].copy();qo=d['obs'].copy();ro[...,6:8]=ro[...,:2];qo[...,6:8]=qo[...,:2];ri,*_=e.nearest(ro,qo,th);preds['raw_passive']=tr[ri];trp,tra,*_=e.measurements(train['obs'],th);anchor=np.where(trp[:,2:-1]>=.12,tra[:,2:-1],7*bank[:,2].reshape(trp[:,2:-1].shape)).ravel();ang=np.where(p[:,2:-1,None]>=.12,a[:,2:-1,None]+(future[:,3]-anchor)[ix],future[:,3][ix]);rg=future[:,2][ix];pos['geometry_prior']=rg[...,None]*np.stack([np.cos(np.deg2rad(ang)),np.sin(np.deg2rad(ang))],-1);preds['geometry_prior']=rad[ix]*e.transfer(pos['geometry_prior'],ue)
 # same indices, D and X reanchor diagnostics; not actual algorithm or strict upper bound.
 di=ids['continuous_ideal'];mu=st['continuous_ideal']['post'][:,2:-1];unit=mu/np.linalg.norm(mu,axis=-1,keepdims=True);center=d['truth'][:,2:-1,2,None]*unit;dx=(x-cur[:,:2])[di]
 for name,c in [('D_reanchor',center),('X_reanchor',d['truth'][:,2:-1,:2])]:
  pos[name]=c[...,None,:]+dx;preds[name]=ref[di]*(40/np.maximum(np.linalg.norm(pos[name][...,None,:]-ue,axis=-1),1))**2.5
 return preds,pos,y,ids,au

def front(d,st,th,top,split,rows):
 p,a,allow,det=e.measurements(d['obs'],th);truth=d['truth'];obs=d['obs'];au=d['audit'];valid=det&(abs(obs[...,2]-truth[...,2])<=5);rad=st['actual']['age'][:,2:-1];n=len(rad);masks={'all':np.ones(det.shape,bool),**{m:np.broadcast_to((np.arange(n)//(n//3)==i)[:,None],det.shape) for i,m in enumerate(r.MOTIONS)}}
 for m,b in masks.items():
  null=b&np.isfinite(au[...,0]);ac=b&(truth[...,5]>0);err=abs(a-truth[...,3]);ab=b[:,2:-1];xx=st['actual'];xp=st['passive_track'];errr=np.linalg.norm(xx['mu'][:,2:-1],axis=-1)-truth[:,3:,2];errp=np.linalg.norm(xp['mu'][:,2:-1],axis=-1)-truth[:,3:,2];rows.append(dict(top=top,split=split,group=m,frames=b.sum(),detect=det[b].mean(),valid_range=valid[b].mean(),false_alarm=(au[...,0][null]>th).mean(),echo_retention=np.median(au[...,3][b]),clutter_max=au[...,5][b].max(),echo_residual_median=np.median(au[...,4][b&det]),jnr_before=np.sqrt(np.mean((np.maximum(0,obs[...,0])-truth[...,5])[b]**2)),jnr_after=np.sqrt(np.mean((np.maximum(0,p)-truth[...,5])[b]**2)),doa_rmse=np.sqrt(np.mean(err[ac]**2)),cov_before=au[...,1][b].mean(),cov_after=np.where(det,au[...,2],au[...,1])[b].mean(),range_rmse_actual=np.sqrt(np.mean(errr[ab]**2)),range_rmse_passive=np.sqrt(np.mean(errp[ab]**2)),unanchored=np.mean(rad[ab]<0),wrong_updates=np.sum(xx['used']&b&(abs(obs[...,2]-truth[...,2])>5)),tracks_with_anchor=np.sum(xx['used'][b[:,0]].any(1))))

def run(top,train,cal,d,split,rows,trackrows,frontrows,config):
 ue,g,*_=topology(top);k=len(g);th,rr,ra,tt,sc=setup(train,cal);config[top]=dict(threshold=th,Rr=rr,Ra=ra,scales={m:s.tolist() for m,s in sc.items()});st=e.all_tracks(d,th,rr,ra);front(d,st,th,top,split,frontrows);ntr=len(d['seeds']);rng=np.random.default_rng(BOOT);draw=np.concatenate([rng.integers(i*(ntr//3),(i+1)*(ntr//3),(4000,ntr//3)) for i in range(3)],1);age=st['actual']['age'][:,2:-1];groups=z.groups(d,st);a=np.array([state(s,r.MOTIONS[i//(ntr//3)]) for i,s in enumerate(d['seeds'])]);sh=[]
 for s in d['seeds']:
  v=np.random.default_rng(int(s)+247000).standard_normal((16,k+1))
  for t in range(1,16):v[t]=.6*v[t-1]+.8*v[t]
  sh.append(v)
 sh=np.array(sh);samples=conditional(a[:,2:-1],sh[:,2:-1],256,MC+500+k);scale=1 if top=='T0' else 4
 # future observation invariant for deployable state and indices
 alt=d['obs'].copy();alt[:,8:]=999;altst={**st,'actual':e.track(alt,th,rr,ra)};ii,*_=z.query(train['obs'],alt,tt,altst,th,sc);base,*_=z.query(train['obs'],d['obs'],tt,st,th,sc);assert np.array_equal(ii['actual'][:,:6],base['actual'][:,:6]);assert np.array_equal(ii['physical_passive'][:,:6],base['physical_passive'][:,:6]);assert np.array_equal(st['actual']['mu'][:,:8],altst['actual']['mu'][:,:8]);# truth not in deployable query signature
 for db in (3,6):
  pred,pos,y,ids,au=predict(train,d,tt,st,th,sc,ue,db);assert np.allclose(y,I(a[:,3:,:2],a[:,3:,4],a[:,3:,5],sh[:,3:],ue,scale,db));tr=e.radiation(train,db,k)[:,3:]*e.transfer(train['truth'][:,3:,:2],ue)
  for n in ([20] if k==2 else [12]):
   ps,_=optimize(I(*samples,ue,scale,db),g,n);pf,_=optimize(y[...,None,:],g,n);p0,_=optimize(tr.reshape(-1,k),g,n);methods={'equal':np.full_like(ps,1/k),'E':np.broadcast_to(p0,ps.shape),'S':ps,'F':pf};p_metrics={}
   for m,s in pred.items():
    methods[m],_=optimize(s,g,n);p_metrics[m]=(*e.metrics(s,y),e.metrics(np.log1p(s),np.log1p(y))[0]);
   methods['point_mean'],_=optimize(pred['safe_mix'].mean(-2,keepdims=True),g,n);rates={m:rate(p,y,g) for m,p in methods.items()};R={m:u.sum(-1) for m,u in rates.items()};
   for m,p in methods.items():
    cr,co,tail,wi,lc=p_metrics.get(m,[np.full(y.shape[:2],np.nan)]*5);s=pred.get(m);grad=None if s is None else np.mean(g/((1+s+g*p[...,None,:])*np.log(2)),-2);geom=pos.get(m);gr=np.full(y.shape[:2],np.nan) if geom is None else np.linalg.norm(geom,axis=-1).mean(-1)-d['truth'][:,3:,2]
    for group,b in groups.items():
     if not b.any() or (n==200 and group!='all'):continue
     baseline='physical_passive';delta=R[m]-R[baseline];den=b.sum(1)[draw].sum(1);bt=(delta*b).sum(1)[draw].sum(1)/np.maximum(den,1);crd=cr-p_metrics[baseline][0];bc=(crd*b).sum(1)[draw].sum(1)/np.maximum(den,1);topcr=np.sort(cr[b])[-max(1,int(np.ceil(.01*b.sum()))):];rows.append(dict(top=top,split=split,shadow=db,grid=n,group=group,method=m,frames=b.sum(),rate=R[m][b].mean(),regret=(R['F']-R[m])[b].mean(),delta_B=delta[b].mean(),lo=np.quantile(bt[den>0],.025),hi=np.quantile(bt[den>0],.975),crps=cr[b].mean(),crps_delta_B=crd[b].mean(),crps_lo=np.quantile(bc[den>0],.025),crps_hi=np.quantile(bc[den>0],.975),median_crps=np.median(cr[b]),p95_crps=np.quantile(cr[b],.95),top1=topcr.sum()/cr[b].sum() if cr[b].sum()>0 else np.nan,coverage=co[b].mean(),upper_tail=tail[b].mean(),width=wi[b].mean(),logcrps=lc[b].mean(),sample_range_rmse=np.sqrt(np.mean(gr[b]**2)),user_rates=rates[m][b].mean(0).tolist(),zero_power=(p[b]==0).any(-1).mean(),mean_l1_to_F=abs(p[b]-pf[b]).sum(-1).mean(),mean_gradient=None if grad is None else grad[b].mean(0).tolist()))
    if n!=200:
     for i,seed in enumerate(d['seeds']):trackrows.append(dict(top=top,split=split,shadow=db,grid=n,method=m,seed=seed,rate=R[m][i].mean(),crps=cr[i].mean(),user_rates=rates[m][i].mean(0).tolist()))
   print(top,split,db,n,[(m,round(R[m].mean(),6),round(p_metrics[m][0].mean(),4) if m in p_metrics else None) for m in methods],flush=True)
 return config
if __name__=='__main__':
 rows=[];tracks=[];frontrows=[];config={};train,cal,dev,oldnew=load()
 for split,d in [('dev246',dev),('dev582',oldnew)]:run('T0',train,cal,d,split,rows,tracks,frontrows,config)
 for name,v in [('observed',rows),('observed_tracks',tracks),('frontend',frontrows)]:save(name,v)
 if all((O/('T2_'+x+'.npz')).exists() for x in ('train','cal','dev')):
  train,cal,dev=[dict(np.load(O/('T2_'+x+'.npz'))) for x in ('train','cal','dev')]
  for split,d in [('cal',cal),('dev246',dev)]:run('T2',train,cal,d,split,rows,tracks,frontrows,config)
  for name,v in [('observed',rows),('observed_tracks',tracks),('frontend',frontrows)]:save(name,v)
 (O/'observed_config.json').write_text(json.dumps(config,indent=2))
