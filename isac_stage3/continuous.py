"""EXP13: replace action enumeration with a certified concave ZF allocator."""
from run import *

def waterfill_mean(q,n,Pc):
    """Plug-in mean noise allocation, used only as a feasible starting point."""
    m=q@n; lo=m.min(1); hi=m.max(1)+Pc
    for _ in range(36):
        mid=(lo+hi)/2; total=np.maximum(mid[:,None]-m,0).sum(1)
        lo=np.where(total<Pc,mid,lo); hi=np.where(total>=Pc,mid,hi)
    p=np.maximum(((lo+hi)/2)[:,None]-m,0);return p*(Pc/p.sum(1))[:,None]

def eval_rate(p,q,n):return np.einsum('bs,bsk->b',q,np.log2(1+p[:,None,:]/n[None,:,:]))
def solve(q,n,Pc=P):
    """Damped diagonal Newton on simplex; Frank-Wolfe gap certifies absolute optimality."""
    p=waterfill_mean(q,n,Pc); initial=eval_rate(p,q,n)
    for it in range(30):
        den=n[None,:,:]+p[:,None,:]
        g=np.einsum('bs,bsk->bk',q,1/den)/LOG2; h=np.einsum('bs,bsk->bk',q,1/den**2)/LOG2
        gap=Pc*g.max(1)-(p*g).sum(1)
        if gap.max()<1e-9:break
        lo=(g+h*p).min(1)-Pc*h.max(1);hi=(g+h*p).max(1)
        for _ in range(32):
            mid=(lo+hi)/2; tot=np.maximum(p+(g-mid[:,None])/h,0).sum(1)
            lo=np.where(tot>Pc,mid,lo);hi=np.where(tot<=Pc,mid,hi)
        target=np.maximum(p+(g-((lo+hi)/2)[:,None])/h,0);target*= (Pc/target.sum(1))[:,None]
        base=eval_rate(p,q,n); step=np.ones(len(q)); candidate=target
        for _ in range(20):
            bad=eval_rate(candidate,q,n)<base-1e-13
            if not bad.any():break
            step[bad]*=.5;candidate=p+step[:,None]*(target-p)
        assert np.all(eval_rate(candidate,q,n)>=base-1e-10)
        p=candidate
    den=n[None,:,:]+p[:,None,:];g=np.einsum('bs,bsk->bk',q,1/den)/LOG2;gap=np.maximum(0,Pc*g.max(1)-(p*g).sum(1))
    assert np.allclose(p.sum(1),Pc) and np.all(p>=0)
    return eval_rate(p,q,n),gap,initial,it+1

def case(name,ue,gain,levels,rho,rp,shadow,scale):
    n,b,T,passive,d,a,bs=setup(ue,gain,levels,rho,rp,shadow);k=len(ue);acts=grid(k,200 if k==2 else 20); R=rates(acts,n)
    rows=[]
    for s in np.r_[np.arange(0,.1,.01),np.linspace(.1,3,30)]:
        cur,curgap,_,_=solve(b[None,:],n,P-s)
        for mode in ['range','angle']:
            if s==0:L=passive
            else:
                mu=d if mode=='range' else a;sd=(8. if mode=='range' else .08)*np.sqrt(scale/s)*np.sqrt(1+bs)
                edges=[-np.inf,72,84,96,np.inf] if mode=='range' else [-np.inf,-.12,0,.12,np.inf]
                L=(passive[:,:,None]*bins(mu,sd,edges)[:,None,:]).reshape(len(n),-1)
            w,q=posteriors(b,L,T); t=perf_counter();v,gap,init,it=solve(q,n);ts=perf_counter()-t
            t=perf_counter();dense=w@np.max(q@R.T,axis=1);td=perf_counter()-t
            rows.append(dict(case=name,k=k,scale=scale,s=s,mode=mode,continuous=float(cur[0]+w@v),upper=float(cur[0]+curgap[0]+w@(v+gap)),dense_future=dense,continuous_future=w@v,plugin_future=w@init,cert_gap_max=float(max(gap.max(),curgap[0])),iterations=it,solver_s=ts,grid_s=td))
    b0=rows[0];best=max(rows,key=lambda r:r['continuous']);return rows,dict(case=name,k=k,scale=scale,s=best['s'],mode=best['mode'],gain_pct=100*(best['continuous']/b0['continuous']-1),max_cert_gap=max(r['cert_gap_max'] for r in rows),candidate_opt_gap=max(r['upper'] for r in rows)-best['continuous'],max_grid_error=max(r['continuous_future']-r['dense_future'] for r in rows),solver_s=sum(r['solver_s'] for r in rows),grid_s=sum(r['grid_s'] for r in rows))

def main():
    out=[];summary=[];r=np.random.default_rng(20261215)
    for sc in [.1,1.]:
        a,b=case('base',np.array([[100,-20],[100,20]]),np.ones(2),[3.,12.],1.,.25,0.,sc);out+=a;summary.append(b)
    for t in range(24):
        k=2 if t<12 else 4;ue=np.column_stack((r.uniform(80,125,k),r.uniform(-40,40,k)));g=np.exp(r.normal(0,.35,k))
        rho=[.5,.9,1.][t%3];rp=[0.,.25,.8][(t//3)%3];sh=[0.,3.,6.][(t//2)%3]
        a,b=case(f'stress_{t:02}',ue,g,[0.,3.,12.],rho,rp,sh,.003);out+=a;summary.append(b)
    save('EXP13_continuous',out);save('EXP13_summary',summary)
    for x in summary[:2]:print(x)
    x=summary[2:];print('stress positives',sum(z['gain_pct']>1e-8 for z in x),'mean',np.mean([z['gain_pct'] for z in x]),'max',max(z['gain_pct'] for z in x));print('certificate max',max(z['max_cert_gap'] for z in summary),'grid error max',max(z['max_grid_error'] for z in summary));print('time ratio solver/grid',[(k,np.median([z['solver_s']/z['grid_s'] for z in summary if z['k']==k])) for k in [2,4]])
if __name__=='__main__':main()
