"""C1 frozen history, causal information ablations; all evaluation frames retained."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,ast,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];O=Path(__file__).parent/'results';O.mkdir(exist_ok=True)
sys.path[:0]=[str(ROOT/'isac_v14')]
import scan as s, observed as o
import numpy as np,pandas as pd
from scipy.optimize import minimize
# Extract only unchanged solver definitions, without executing legacy top-level append.
tree=ast.parse((ROOT/'isac_v17/resume_v24.py').read_text())
exec(compile(ast.Module(body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('rate','solve')],type_ignores=[]),'legacy_solver','exec'))
def save(name,rows):pd.DataFrame(rows).to_csv(O/(name+'.csv'),index=False)
def state_shadow(d,k):
    a=np.array([s.state(seed,s.r.MOTIONS[i//(len(d['seeds'])//3)]) for i,seed in enumerate(d['seeds'])]); sh=np.array([np.random.default_rng(int(seed)+247000).standard_normal((16,k+1)) for seed in d['seeds']])
    for j in range(1,16): sh[:,j]=.6*sh[:,j-1]+.8*sh[:,j]
    assert np.allclose(a[...,:2],d['truth'][...,:2])
    return a,sh
def predict_knn(bank,keys,extra_tr,extra_dev,labels):
    # Geometry/radiation and other oracle ablations use the same passive features
    # augmented by standardized current labels, same 64 neighbours and future training labels.
    sd=np.maximum(extra_tr.std(0),.1)
    b=np.concatenate([bank,extra_tr/sd],1);q=np.concatenate([keys,extra_dev/sd],1)
    ix=[]
    for v in q:
        z=np.sum((b-v)**2,axis=1);i=np.argpartition(z,63)[:64];ix.append(i)
    return labels[np.array(ix)]
def objective(H,W,I):return rate(H,W,I).mean(-1)
def opt(H,v,I,g,W0):
    p,_=s.optimize(I,g,20 if len(g)==2 else 12)
    Wz=v[None]*np.sqrt(p[:,None,:])
    W,m1=solve(H,I,Wz);Wb,m2=solve(H,I,W0)
    select=objective(H,Wb,I)>objective(H,W,I);W[select]=Wb[select]
    return p,Wz,W,min(m1,m2)
def grad_residual(H,W,I):
    # Complex Euclidean stationary residual in WMMSE's scaling, not global certificate.
    a=H@W;sign=np.diagonal(a,axis1=-2,axis2=-1);tot=(abs(a)**2).sum(-1)[:,None,:]+1+I
    u=sign[:,None,:]/tot;wt=1/np.maximum(1-abs(sign[:,None,:])**2/tot,1e-12)
    c=(wt*abs(u)**2).mean(1);b=(wt*u).mean(1)
    A=H.conj().T[None,:,:]@(c[:,:,None]*H[None,:,:]);B=H.conj().T[None,:,:]*b[:,None,:]
    D=B-A@W;mu=np.maximum(np.sum((D*W.conj()).real,axis=(1,2))/np.maximum(np.sum(abs(W)**2,axis=(1,2)),1e-15),0)
    return np.linalg.norm(D-mu[:,None,None]*W,axis=(1,2))/np.maximum(np.linalg.norm(B,axis=(1,2)),1e-15)
def main():
    rows=[];actions=[];tracks=[];checks=[];innov=[];frame_rows=[];illum=[];ci=[]
    old=pd.read_csv(ROOT/'isac_v17/e1_rates.csv')
    for top in ('T0','T2'):
        tr,ca,d=s.load()[:3] if top=='T0' else [dict(np.load(s.O/('T2_'+x+'.npz'))) for x in ('train','cal','dev')]
        ue,g,h,v=s.topology(top);k=len(g);H=h*np.sqrt(g/abs(np.diag(h@v))**2)[:,None];scale=1 if top=='T0' else 4
        th,rr,ra,tt,sc=o.setup(tr,ca);st=s.e.all_tracks(d,th,rr,ra);pred,_,y,ids,_=o.predict(tr,d,tt,st,th,sc,ue,3)
        a,sh=state_shadow(d,k);at,stt=state_shadow(tr,k);ac=a[:,2:-1];ss=sh[:,2:-1];act=at[:,2:-1];sst=stt[:,2:-1]
        def J(a,sh):return s.I(a[...,:2],a[...,4],a[...,5],sh,ue,scale,3)
        cur=J(ac,ss);train_cur=J(act,sst);labels=J(at[:,3:],stt[:,3:]).reshape(-1,k)
        assert np.allclose(y,J(a[:,3:],sh[:,3:]))
        p,aobs,*_=s.e.measurements(tr['obs'],th);p2,aobs2,*_=s.e.measurements(d['obs'],th)
        b=s.e.features(p[:,:-1],aobs[:,:-1]).reshape(-1,3);q=s.e.features(p2[:,:-1],aobs2[:,:-1]).reshape(-1,3)
        ntr,nf=y.shape[:2];N=ntr*nf; y=y.reshape(N,1,k);W0=np.broadcast_to(v/np.sqrt(k),(N,*v.shape)).copy()
        geom=lambda x:x[...,:4].reshape(-1,4)
        rad=lambda x:x[...,4:6].reshape(-1,2)
        full=lambda x,z:np.concatenate([x[...,:6],z],-1).reshape(-1,6+z.shape[-1])
        C=s.I(*s.conditional(ac,ss,64,281002),ue,scale,3).reshape(N,64,k)
        bank={'B':pred['physical_passive'].reshape(N,-1,k),'actual':pred['actual'].reshape(N,-1,k),'G':predict_knn(b,q,geom(act),geom(ac),labels),'R':predict_knn(b,q,rad(act),rad(ac),labels),'C_learn':predict_knn(b,q,full(act,sst),full(ac,ss),labels),'U_current':predict_knn(b,q,np.log1p(train_cur).reshape(-1,k),np.log1p(cur).reshape(-1,k),labels),'C':C,'F':y,'current':cur.reshape(N,1,k),'none':np.zeros_like(y)}
        # C0 unconditional training joint distribution; fixed legal channel, solve one action.
        p0,z0,w0,m0=opt(H,v,labels[None],g,W0[:1])
        store={'equal':(np.full((N,k),1/k),W0,W0,0.),'C0_prior':(np.broadcast_to(p0,(N,k)),np.broadcast_to(z0,W0.shape),np.broadcast_to(w0,W0.shape),m0)}
        for name,I in bank.items():
            store[name]=opt(H,v,I,g,W0)
            print('C',top,name,float(rate(H,store[name][2],y).mean()),flush=True)
        rng=np.random.default_rng(28029101+(top=='T2'));draw=np.concatenate([rng.integers(i*32,(i+1)*32,(4000,32)) for i in range(3)],1)
        for name,(p,Wz,W,mono) in store.items():
            I=bank.get(name)
            if name=='C0_prior':I=labels[None]
            if name=='equal':I=labels[None]
            Bp,Bz,Bw,_=store['B']
            x=np.sum(abs(W)**2,axis=1); xb=np.sum(abs(Bw)**2,axis=1)
            # compare covariances (phase-invariant) for each user's beam across methods
            cov=lambda Z:np.einsum('fik,fjk->fkij',Z,Z.conj())
            dW=np.sqrt(np.sum(abs(cov(W)-cov(Bw))**2,axis=(1,2,3)))
            actions.append(dict(top=top,info=name,zf_l1=np.mean(abs(p-Bp).sum(-1)),wmmse_l1=np.mean(abs(x-xb).sum(-1)),wmmse_cov_distance=dW.mean(),zf_changed=np.mean(np.any(abs(p-Bp)>1e-8,axis=-1))))
            for method,Z in [('ZF',Wz),('WMMSE',W)]:
                rr=rate(H,Z,y).ravel();base=rate(H,Bz if method=='ZF' else Bw,y).ravel()
                diff=(rr-base).reshape(ntr,nf).mean(1);lo,hi=np.quantile(diff[draw].mean(1),[.025,.975])
                row=dict(top=top,info=name,method=method,frames=N,rate=rr.mean(),delta_B=diff.mean(),lo=lo,hi=hi)
                rows.append(row);ci.append({**row,'metric':'rate'})
                for i,seed in enumerate(d['seeds']):
                    tracks.append(dict(top=top,info=name,method=method,seed=seed,motion=s.r.MOTIONS[i//32],rate=rr.reshape(ntr,nf)[i].mean(),delta_B=diff[i]))
                hist={'B':'passive','actual':'actual','C':'conditional_oracle','F':'future','current':'current','none':'none'}.get(name)
                if hist:
                    expected=float(old[(old.top==top)&(old["info"]==hist)&(old.method==method)].rate.iloc[0])
                    checks.append(dict(top=top,kind='historical_reproduction',info=name,method=method,observed=rr.mean(),expected=expected,error=rr.mean()-expected))
            if name not in ('equal','C0_prior'):
                err=grad_residual(H,W,I)
                checks.append(dict(top=top,kind='WMMSE',info=name,method='WMMSE',monotonic_min=mono,power_error=np.max(abs(np.sum(abs(W)**2,axis=(1,2))-1)),stationarity_median=np.median(err),stationarity_p95=np.quantile(err,.95),stationarity_max=err.max()))
                crps,covg,_,_=s.e.metrics(I,y[:,0]);actions[-1].update(crps=np.mean(crps),coverage=np.mean(covg),i_mae=np.mean(abs(I.mean(1)-y[:,0])))
            # actual radiation direction only for offline illumination audit
            ang=np.rad2deg(np.arctan2(ac[...,1],ac[...,0])).ravel()
            ar=s.r.steering(ang,s.r.NT)
            for method,Z in [('ZF',Wz),('WMMSE',W)]:
                gain=np.sum(abs(np.einsum('fi,fik->fk',ar.conj(),Z))**2,axis=1)
                illum.append(dict(top=top,info=name,method=method,q05=np.quantile(gain,.05),median=np.median(gain),q95=np.quantile(gain,.95),mean=gain.mean()))
        # preselected 12 tracks (indices 0,8,16,24 in each motion), frames 2,6,10.
        ix=(np.array([i+j for i in (0,32,64) for j in (0,8,16,24)])[:,None]*nf+np.array([0,4,8])).ravel()
        caa=ac.reshape(N,8)[ix];css=ss.reshape(N,k+1)[ix]
        nested=s.I(*s.conditional(caa,css,1024,28029102),ue,scale,3)
        hold=s.I(*s.conditional(caa,css,2048,28029103),ue,scale,3)
        for n in (64,256,1024):
            I=nested[:,:n];pp,z,W,mono=opt(H,v,I,g,W0[ix])
            # reliable constrained continuous concave reference for fixed ZF, per frame
            diff=[];kkt=[]
            for j in range(len(ix)):
                den=1+I[j]
                fun=lambda p:-np.log2(1+g*p/den).sum(-1).mean()
                jac=lambda p:-np.mean(g/(den+g*p),axis=0)/np.log(2)
                re=minimize(fun,pp[j],jac=jac,bounds=[(0,1)]*k,constraints=[{'type':'eq','fun':lambda p:p.sum()-1,'jac':lambda p:np.ones(k)}],method='SLSQP',options={'ftol':1e-12,'maxiter':100})
                assert re.success;diff.append(fun(pp[j])-re.fun);gr=-jac(re.x);mu=gr[re.x>1e-7].mean();kkt.append(np.max(np.where(re.x>1e-7,abs(gr-mu),np.maximum(gr-mu,0))))
            checks.append(dict(top=top,kind='SAA',info='C',method='ZF/WMMSE',samples=n,frames=len(ix),grid_gap_mean=np.mean(diff),grid_gap_max=np.max(diff),zf_kkt_max=np.max(kkt),zf_independent=rate(H,z,hold).mean(),wmmse_independent=rate(H,W,hold).mean(),monotonic_min=mono,wmmse_stationarity_p95=np.quantile(grad_residual(H,W,I),.95)))
        # Counterfactual conditional distributions with one component deterministic at conditional mean/mode.
        pos,actnext,ref,shadow=s.conditional(caa,css,1024,28029104)
        for label,components in [('full',(pos,actnext,ref,shadow)),('no_activity_flip',(pos,np.broadcast_to(caa[:,None,4].astype(bool),actnext.shape),ref,shadow)),('no_power_innovation',(pos,actnext,np.broadcast_to(5+.75*(caa[:,None,5]-5),ref.shape),shadow)),('no_shadow_innovation',(pos,actnext,ref,np.broadcast_to(.6*css[:,None],shadow.shape))),('no_motion_innovation',(np.broadcast_to(pos.mean(1,keepdims=True),pos.shape),actnext,ref,shadow))]:
            I=s.I(*components,ue,scale,3);pp,z,W,_=opt(H,v,I,g,W0[ix]);innov.append(dict(top=top,counterfactual=label,frames=len(ix),mean_conditional_variance=np.var(np.log1p(I),axis=1).mean(),rate_fully_conditioned=rate(H,W,I).mean(),rate_fixed_B=rate(H,store['B'][2][ix],I).mean()))
        # correlated external innovations measured on actual history, not prediction input
        innov.append(dict(top=top,counterfactual='actual_history_statistics',frames=N,active_corr=np.corrcoef(ac[...,4].ravel(),a[:,3:,4].ravel())[0,1],reference_corr=np.corrcoef(ac[...,5].ravel(),a[:,3:,5].ravel())[0,1],power_corr=np.corrcoef(np.log1p(cur).ravel(),np.log1p(y[:,0]).ravel())[0,1],ue_log_power_spread=np.ptp(np.log1p(y[:,0]),axis=-1).mean()))
        for name,data in [('c_information_rates',rows),('c_action_diff',actions),('c_pair_ci',ci),('c_track_rates',tracks),('c_solver_checks',checks),('c_innovation',innov),('b_illumination',illum)]:save(name,data)
if __name__=='__main__':main()
