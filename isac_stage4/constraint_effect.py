"""EXP21: coherent nested observation laws and conditional reliability effects."""
from sensitivity import posterior_equal
from reliability import *

def main():
    data=np.load(O/'observations.npz');_,R=task(0,0);rows=[]
    for rcs in [.1,1.]:
        tr,te=data[f'{rcs}_0.0_0'],data[f'{rcs}_0.0_1']
        cnt=np.stack([np.bincount(x[:,1].astype(int),minlength=64) for x in tr]); L=(cnt+4/64)/(TRAIN+4)
        # Joint observation index = 16*active+passive, exactly coherent marginal.
        assert np.allclose(L.reshape(len(B),4,16).sum(1),(np.stack([np.bincount(x[:,0].astype(int),minlength=16) for x in tr])+4/16)/(TRAIN+4))
        w=(B@L); idx=np.arange(64)%16
        for rho in [.5,.9,1.]:
            for rp in [.25,.8]:
                T=transition(rho,rp);qj=posterior_equal(tr,T,'joint',4);qp=posterior_equal(tr,T,'passive',4)
                for eps in [.1,.2]:
                    ap,cp=choose(qp,R,eps,'robust');aj,cj=choose(qj,R,eps,'robust');ap=ap[idx];cp=cp[idx]
                    def stats(a,c):
                        ok=R[a]>=c[:,None,:]-1e-10;out=np.einsum('bs,bsk->bk',qj,~ok);gp=np.sum((1-out)*c,axis=1)
                        return out,gp
                    op,gp=stats(ap,cp);oj,gj=stats(aj,cj)
                    assert np.max(oj)<=eps+1e-8
                    # A coarse policy lifted to the joint alphabet still uses no extra info.
                    assert np.allclose((w[:,None]*op).sum(0),(B@L.reshape(len(B),4,16).sum(1))@np.einsum('bs,bsk->bk',qp,~(R[ap[:16]]>=cp[:16,None,:]-1e-10)))
                    obs=te[:,:,1].astype(int)
                    gp_test,_,_,_=test_policy(te,T,R,ap,cp,'joint');gj_test,_,_,_=test_policy(te,T,R,aj,cj,'joint')
                    rows.append(dict(rcs=rcs,rho=rho,rp=rp,eps=eps,model_delta=w@(gj-gp),heldout_delta=(gj_test-gp_test).mean(),coarse_violates_fine_mass=w@np.any(op>eps+1e-8,axis=1),coarse_fine_max_out=op.max(),model_passive_out=np.sum(w[:,None]*op)/2,model_joint_out=np.sum(w[:,None]*oj)/2))
    df=pd.DataFrame(rows);df.to_csv(O/'EXP21_constraint_effect.csv',index=False)
    print(df.groupby(['rp','eps'])[['model_delta','heldout_delta','coarse_violates_fine_mass','model_passive_out','model_joint_out']].mean().to_string());print(df[df.model_delta<-1e-8].to_string(index=False)); print('negative model',sum(df.model_delta<-1e-8),'with changed feasible sets',sum((df.model_delta<-1e-8)&(df.coarse_violates_fine_mass>1e-10)))
if __name__=='__main__':main()
