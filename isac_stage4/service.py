"""EXP22: fixed positive user-service targets, identical reliability metric for all information sets."""
from sensitivity import posterior_equal
from reliability import *

def main():
    data=np.load(O/'observations.npz');_,R=task(0,0);rows=[]
    for rcs in [.1,1.]:
        tr,te=data[f'{rcs}_0.0_0'],data[f'{rcs}_0.0_1']
        for rho in [.5,.9,1.]:
            for rp in [.25,.8]:
                T=transition(rho,rp)
                for target in [.25,.5,1.,2.]:
                    success=R>=target;U=success.sum(2);allok=success.all(2).astype(float)
                    # Reward delivery of both fixed-rate messages; ties prefer equal power.
                    # State cost and feasible set do not depend on the information alphabet.
                    for kind in ['none','passive','joint','point']:
                        obs_kind='joint' if kind=='point' else kind
                        q=posterior(tr,T,'none') if kind=='none' else posterior_equal(tr,T,obs_kind,4.)
                        if kind=='point':q=np.eye(len(B))[q.argmax(1)]
                        val=q@allok.T; ix=(val+1e-9*(q@U.T)-1e-12*abs(np.arange(len(R))-100)[None,:]).argmax(1)
                        obs=np.zeros(te.shape[:2],int) if kind=='none' else te[:,:,0 if obs_kind=='passive' else 1].astype(int)
                        chosen=success[ix[obs]];ind=np.einsum('ij,itjk->itk',T,chosen);joint=np.einsum('ij,itj->it',T,chosen.all(3))
                        rows.append(dict(rcs=rcs,rho=rho,rp=rp,target=target,method=kind,success1=ind[:,:,0].mean(),success2=ind[:,:,1].mean(),joint_success=joint.mean(),goodput=target*ind.sum(2).mean()))
    df=pd.DataFrame(rows);df.to_csv(O/'EXP22_fixed_service.csv',index=False)
    print(df.groupby(['target','method'])[['joint_success','goodput']].mean().to_string());print(df[(df.rcs==1)&(df.rho==1)&(df.rp==.25)].to_string(index=False))
if __name__=='__main__':main()
