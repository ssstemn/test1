"""EXP19: posterior chance-constrained rate selection, held-out evaluation."""
from run import *

def posterior(train,T,kind):
    if kind=='none':return B[None,:]@T
    col=0 if kind=='passive' else 1; size=16 if col==0 else 64
    L=np.stack([np.bincount(x[:,col].astype(int),minlength=size) for x in train]);L=(L+.25)/(TRAIN+.25*size)
    q=(B[:,None]*L).T@T;return q/q.sum(1,keepdims=True)

def choose(q,R,eps,mode):
    # Candidate coding rates are achievable rates of discrete states, plus zero.
    # For every split and user select max expected goodput under P(outage)<=eps.
    q=q.copy()
    if mode=='point':q=np.eye(len(B))[q.argmax(1)]
    rates=np.concatenate((np.zeros((*R.shape[:1],1,2)),R),axis=1)
    ok=(R[:,:,None,:]>=rates[:,None,:,:]-1e-10)
    succ=np.einsum('bs,asku->baku',q,ok,optimize=True)
    good=succ*rates[None,:,:,:];good=np.where(succ>=1-eps-1e-10,good,-np.inf)
    ix=good.argmax(2); val=good.max(2).sum(2); act=val.argmax(1)
    chosen=rates[act[:,None],ix[np.arange(len(q)),act],np.arange(2)]
    return act,chosen

def test_policy(te,T,R,act,coding,kind):
    obs=np.zeros(te.shape[:2],int) if kind=='none' else te[:,:,0 if kind=='passive' else 1].astype(int)
    rr=R[act[obs]]; code=coding[obs]; ok=rr>=code[:,:,None,:]-1e-10
    good=np.einsum('ij,itjk->itk',T,ok*code[:,:,None,:]);out=np.einsum('ij,itjk->itk',T,~ok)
    return good.sum(2),out.mean(),np.mean(code),np.mean(code<.5)

def main():
    data=np.load(O/'observations.npz');rows=[];feas=[];_,R=task(0,0)
    for rcs in [.1,1.]:
        tr,te=data[f'{rcs}_0.0_0'],data[f'{rcs}_0.0_1']
        for rho in [.5,.9,1.]:
            for rp in [.25,.8]:
                T=transition(rho,rp)
                for eps in [.1,.2]:
                    methods={}
                    for name,kind,mode in [('none','none','robust'),('passive','passive','robust'),('joint','joint','robust'),('point','joint','point')]:
                        q=posterior(tr,T,kind);act,coding=choose(q,R,eps,mode);g,o,c,z=test_policy(te,T,R,act,coding,kind);methods[name]=(g,o,c,z)
                        if mode=='robust':
                            obs=np.zeros(te.shape[:2],int) if kind=='none' else te[:,:,0 if kind=='passive' else 1].astype(int)
                            for target in [.5,1.]:
                                # Existence of a split meeting BOTH per-user chance constraints for fixed target.
                                prob=np.einsum('bs,ask->bak',q,(R>=target),optimize=True)
                                feasible=np.any(np.all(prob>=1-eps-1e-10,axis=2),axis=1)
                                feas.append(dict(rcs=rcs,rho=rho,rp=rp,eps=eps,method=name,target=target,feasible_fraction=feasible[obs].mean()))
                    for name,(g,o,c,z) in methods.items():
                        d=g-methods['passive'][0];se=np.sqrt(np.sum(d.var(1,ddof=1)/TEST))/len(B)
                        rows.append(dict(rcs=rcs,rho=rho,rp=rp,eps=eps,method=name,goodput=g.mean(),outage=o,mean_code_rate=c,below_half=z,delta_passive=d.mean(),ci95=1.96*se))
    df=pd.DataFrame(rows);df.to_csv(O/'EXP19_reliability.csv',index=False);pd.DataFrame(feas).to_csv(O/'EXP19_feasibility.csv',index=False)
    print(df.groupby('method')[['goodput','outage','mean_code_rate','below_half','delta_passive']].mean().to_string());print(df[(df.rho==1)&(df.rp==.25)&(df.eps==.1)].to_string(index=False));print(pd.DataFrame(feas).groupby(['method','target','eps']).feasible_fraction.mean().to_string()); print('positive joint vs passive',sum((df.method=='joint')&(df.delta_passive>0)), 'CI positive',sum((df.method=='joint')&(df.delta_passive>df.ci95)))
    plt.figure();x=df[df.eps==.1].groupby('method')[['goodput','outage']].mean();plt.scatter(100*x.outage,x.goodput)
    for name,r in x.iterrows():plt.annotate(name,(100*r.outage,r.goodput),xytext=(4,4),textcoords='offset points')
    plt.axvline(10,linestyle='--');plt.xlabel('Held-out marginal outage (%)');plt.ylabel('Expected goodput (bit/s/Hz)');plt.tight_layout();plt.savefig(O/'reliability.png',dpi=160);plt.close()
if __name__=='__main__':main()
