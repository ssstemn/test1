"""Stage 3: finite-state ZF mechanism tests, no RF/waveform claims."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy.special import ndtr
from itertools import product
from pathlib import Path
from time import perf_counter
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).parent/'results'; OUT.mkdir(exist_ok=True)
P=10.; LOG2=np.log(2); rng=np.random.default_rng(20261215)
def grid(k,units):
    def parts(n,k):
        if k==1: yield (n,); return
        for i in range(n+1):
            for tail in parts(n-i,k-1): yield (i,)+tail
    return np.array(list(parts(units,k)))/units*P

def rates(actions,n):
    return np.log2(1+actions[:,None,:]/n[None,:,:]).sum(2)
def bins(mu,sd,edges):
    return np.diff(ndtr((np.array(edges)[None,:]-mu[:,None])/sd[:,None]),axis=1)
def save(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def setup(ue,gain,levels,rho,rp,shadow):
    xy=np.array(list(product([65.,95.],[-12.,12.])))
    st=np.array(list(product(range(4),range(len(levels)),range(2 if shadow else 1))))
    pos=xy[st[:,0]]; j=np.array(levels)[st[:,1]]; d=np.linalg.norm(pos,axis=1)
    k=len(ue); pattern=np.where(np.arange(k)%2==0,1.,-1.)
    eta=10**((2*st[:,2,None]-1)*pattern[None,:]*shadow/10) if shadow else np.ones((len(st),k))
    n=(1+j[:,None]*(40/np.maximum(5,np.linalg.norm(pos[:,None,:]-ue,axis=2)))**2.5*eta)/gain
    bs=j*(40/d)**2.5; a=np.arctan2(pos[:,1],pos[:,0]); b=np.ones(len(st))/len(st)
    # Same stage-2 passive bins for active states; off state uses noise floor and uninformative DOA.
    db=10*np.log10(np.maximum(bs,1e-3)); B=bins(db,np.full(len(st),2.),[-np.inf,-5,0,5,np.inf]); A=bins(a,np.full(len(st),.12),[-np.inf,0,np.inf]); A[j==0]=.5
    passive=(B[:,:,None]*A[:,None,:]).reshape(len(st),-1)
    # Independent binary coordinate retention, reset-to-stationary power and independent shadow state.
    T=np.prod(np.where(pos[:,None,:]==pos[None,:,:],(1+rho)/2,(1-rho)/2),axis=2)
    T*=rp*(st[:,None,1]==st[None,:,1])+(1-rp)/len(levels)
    T/=2 if shadow else 1
    assert np.allclose(T.sum(1),1) and np.allclose(b@T,b)
    return n,b,T,passive,d,a,bs

def posteriors(b,L,T):
    joint=b[:,None]*L; w=joint.sum(0); ok=w>1e-14; w=w[ok]; pred=(joint[:,ok].T/w[:,None])@T
    assert np.isclose(w.sum(),1)
    return w,pred

def evaluate_case(name,ue,gain,levels,rho,rp,shadow,scale,power_grid=None):
    n,b,T,passive,d,a,bs=setup(ue,gain,levels,rho,rp,shadow); k=len(ue)
    # Dense finite-grid reference; small codebook is a strict subset of the reference grid.
    units=200 if k==2 else 20
    acts=grid(k,units); R=rates(acts,n); oracle=R.max(0); prior_ix=np.argmax(R@b)
    coarse=grid(k,4); coarse_ix=[np.argmin(np.linalg.norm(acts-p,axis=1)) for p in coarse]
    idx=np.unique(np.r_[coarse_ix,R.argmax(0),prior_ix]); C=R[idx]; assert np.allclose(acts[idx].sum(1),P)
    def obs(s,mode):
        if s==0:return passive
        mu=d if mode=='range' else a
        sd=(8. if mode=='range' else .08)*np.sqrt(scale/s)*np.sqrt(1+bs)
        edges=[-np.inf,72,84,96,np.inf] if mode=='range' else [-np.inf,-.12,0,.12,np.inf]
        L=bins(mu,sd,edges); return (passive[:,:,None]*L[:,None,:]).reshape(len(n),-1)
    def vals(w,q):
        t=perf_counter(); dense=q@R.T; vd=w@dense.max(1); td=perf_counter()-t
        t=perf_counter(); small=q@C.T; vc=w@small.max(1); tc=perf_counter()-t
        # Old local covariance proxy, using fixed reference water level and all users active.
        centered=n-n.mean(1,keepdims=True); variance=q@(centered**2).sum(1)-(q@centered).__pow__(2).sum(1)
        mu=(P+n.mean()*k)/k; proxy=w@variance/(2*LOG2*mu**2)
        regret=w@(q@oracle-dense.max(1)); gap=vd-vc
        return vd,vc,proxy,regret,gap,td,tc
    w0,q0=posteriors(b,passive,T); baseline=vals(w0,q0)[0]
    candidates=[]; diagnostics=[]
    for s in (np.linspace(0,3,31) if power_grid is None else power_grid):
        # Current frame uses the same dense allocation for all methods (sunk future comparison).
        cur=np.max(rates(acts*(1-s/P),n)@b)
        for mode in ['range','angle']:
            w,q=posteriors(b,obs(s,mode),T); vd,vc,px,reg,gap,td,tc=vals(w,q)
            candidates.append(dict(s=float(s),mode=mode,current=cur,exact=cur+vd,codebook=cur+vc,proxy=cur-px))
            diagnostics.append(dict(case=name,s=s,mode=mode,exact_regret=reg,old_proxy=px,codebook_gap=gap,dense_seconds=td,codebook_seconds=tc,posterior_count=len(w)))
    myopic=candidates[0]; exact=max(candidates,key=lambda x:x['exact']); old=max(candidates,key=lambda x:x['proxy']); cb=max(candidates,key=lambda x:x['codebook'])
    # Safe baseline: compare certified lower bound for candidate against exact passive benchmark.
    safe=cb if cb['codebook']>=myopic['exact'] else myopic
    # Evaluate candidate policy using its own small codebook; fallback executes exact passive policy.
    base=myopic['exact']; rows=[]
    for method,x,value in [('myopic',myopic,base),('old_proxy',old,old['exact']),('dense',exact,exact['exact']),('codebook',cb,cb['codebook']),('safe_codebook',safe,safe['codebook'] if safe is cb and safe['s']>0 else base)]:
        rows.append(dict(case=name,k=k,rho=rho,rp=rp,shadow_db=shadow,scale=scale,method=method,s=x['s'],mode=x['mode'],total=value,dense_gap=exact['exact']-value,gain_pct=100*(value/base-1),dense_actions=len(acts),codebook_actions=len(idx)))
    # State-optimal boundary prevalence, finite-grid criterion.
    boundary=np.mean(np.any(acts[R.argmax(0)]<1e-10,axis=1)); summary=dict(case=name,k=k,states=len(n),perfect_current_state_info_gain=float(b@np.max(T@R.T,axis=1)-baseline),boundary_fraction=boundary,dense_actions=len(acts),codebook_actions=len(idx),dense_eval_s=sum(x['dense_seconds'] for x in diagnostics),codebook_eval_s=sum(x['codebook_seconds'] for x in diagnostics))
    return rows,diagnostics,summary

def main():
    results=[]; diag=[]; summary=[]
    # Reproduction: same stage-2 eight-state geometry and observation model.
    for scale,rho in product([.1,1.,10.],[0.,.25,.5,.75,1.]):
        case=f'base_{scale}_{rho}'; x=evaluate_case(case,np.array([[100,-20],[100,20]]),np.ones(2),[3.,12.],rho,.25,0.,scale)
        results+=x[0];diag+=x[1];summary.append(x[2])
    # Out-of-base topology/propagation tests, fixed seed, same comparison across all methods.
    for t in range(24):
        k=2 if t<12 else 4; ue=np.column_stack((rng.uniform(80,125,k),rng.uniform(-40,40,k)));gain=np.exp(rng.normal(0,.35,k))
        rho=[.5,.9,1.][t%3]; rp=[0.,.25,.8][(t//3)%3]; shadow=[0.,3.,6.][(t//2)%3]; scale=[.1,1.][t%2]
        x=evaluate_case(f'stress_{t:02}',ue,gain,[0.,3.,12.],rho,rp,shadow,scale); results+=x[0];diag+=x[1];summary.append(x[2])
    save('EXP09_diagnostics',diag);save('EXP10_11_policies',results);save('complexity',summary)
    stress=[r for r in results if r['case'].startswith('stress')]; methods=['old_proxy','dense','codebook','safe_codebook'];
    for subset in [results,stress]:
        for m in methods:
            rr=[r for r in subset if r['method']==m]; print(m,len(rr),'mean gain',np.mean([r['gain_pct'] for r in rr]),'negative',sum(r['gain_pct']<-1e-8 for r in rr),'positive',sum(r['gain_pct']>1e-8 for r in rr),'max gap',max(r['dense_gap'] for r in rr))
    print('baseline cases rho=1',*[r for r in results if r['case'] in ('base_0.1_1.0','base_1.0_1.0','base_10.0_1.0')],sep='\n');print('complexity',[(k,np.median([r['dense_actions']/r['codebook_actions'] for r in summary if r['k']==k]),np.median([r['dense_eval_s']/r['codebook_eval_s'] for r in summary if r['k']==k])) for k in [2,4]])
    plt.figure(figsize=(8,4)); x=np.arange(24)
    for m in methods:plt.plot(x,[r['gain_pct'] for r in stress if r['method']==m],'.-',label=m)
    plt.axhline(0,linewidth=.8);plt.xlabel('Stress case');plt.ylabel('Two-frame rate gain (%)');plt.legend();plt.tight_layout();plt.savefig(OUT/'stress_gain.png',dpi=160);plt.close()
    plt.figure(); rr=[r for r in diag if r['case']=='base_0.1_1.0' and r['mode']=='angle'];plt.plot([r['s'] for r in rr],[r['exact_regret'] for r in rr],label='exact regret');plt.plot([r['s'] for r in rr],[r['old_proxy'] for r in rr],label='old proxy');plt.xlabel('Sensing power');plt.ylabel('Future rate loss');plt.legend();plt.tight_layout();plt.savefig(OUT/'proxy_diagnostic.png',dpi=160);plt.close()
if __name__=='__main__':main()
