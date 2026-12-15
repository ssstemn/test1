"""EXP20: compare equal-total Dirichlet smoothing and a hard-service feasibility screen."""
from reliability import *

def posterior_equal(train,T,kind,mass):
    col=0 if kind=='passive' else 1; size=16 if col==0 else 64
    L=np.stack([np.bincount(x[:,col].astype(int),minlength=size) for x in train]);L=(L+mass/size)/(len(train[0])+mass)
    q=(B[:,None]*L).T@T;return q/q.sum(1,keepdims=True)

def main():
    data=np.load(O/'observations.npz');_,R=task(0,0);rows=[]
    for rcs in [.1,1.]:
        tr,te=data[f'{rcs}_0.0_0'],data[f'{rcs}_0.0_1']
        for rho in [.5,.9,1.]:
            for rp in [.25,.8]:
                T=transition(rho,rp)
                for eps in [.1,.2]:
                    for mass in [.5,4.,16.]:
                        rr=[]
                        for kind in ['passive','joint']:
                            q=posterior_equal(tr,T,kind,mass); act,code=choose(q,R,eps,'robust');g,o,_,_=test_policy(te,T,R,act,code,kind);rr.append((g,o))
                        d=rr[1][0]-rr[0][0];se=np.sqrt(np.sum(d.var(1,ddof=1)/TEST))/len(B)
                        rows.append(dict(rcs=rcs,rho=rho,rp=rp,eps=eps,mass=mass,passive=rr[0][0].mean(),joint=rr[1][0].mean(),out_passive=rr[0][1],out_joint=rr[1][1],delta=d.mean(),ci95=1.96*se))
    df=pd.DataFrame(rows);df.to_csv(O/'EXP20_smoothing.csv',index=False)
    print(df.groupby(['eps','mass'])[['passive','joint','delta','out_passive','out_joint']].mean().to_string());print(df.groupby(['mass','rp']).delta.agg(['mean','min','max']).to_string());print(df.groupby('mass').apply(lambda x: pd.Series(dict(positive=(x.delta>0).sum(),negative=(x.delta<0).sum(),passive_violation=(x.out_passive>x.eps+1e-9).sum(),joint_violation=(x.out_joint>x.eps+1e-9).sum())),include_groups=False).to_string())
if __name__=='__main__':main()
