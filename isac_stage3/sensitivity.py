"""Exploratory follow-up: controlled factors and matched stress sensitivity."""
from run import *

def main():
    rows=[]; controls=[]; upper=[]
    ue=np.array([[100,-20],[100,20]]); gain=np.ones(2)
    # One factor at a time from stage-2 high efficiency, persistent geometry baseline.
    factors=[('baseline',[3.,12.],1.,.25,0.,.1),('onoff_matched_mean_peak',[0.,10.5,12.],1.,.25,0.,.1)]
    factors += [(f'rho_{r}',[3.,12.],r,.25,0.,.1) for r in [.5,.75,.9]]
    factors += [(f'rp_{r}',[3.,12.],1.,r,0.,.1) for r in [0.,.8,1.]]
    factors += [(f'shadow_{v}',[3.,12.],1.,.25,v,.1) for v in [3.,6.]]
    factors += [(f'scale_{v}',[3.,12.],1.,.25,0.,v) for v in [.003,.01,.03,.3,1.]]
    for name,lev,rho,rp,sh,sc in factors:
        rs,ds,ss=evaluate_case(name,ue,gain,lev,rho,rp,sh,sc,power_grid=np.r_[np.arange(0,.1,.01),np.linspace(.1,3,30)]); controls+=rs
    # Repeat identical random topologies under higher assumed sensing efficiency.
    rr=np.random.default_rng(20261215)
    for t in range(24):
        k=2 if t<12 else 4; u=np.column_stack((rr.uniform(80,125,k),rr.uniform(-40,40,k)));g=np.exp(rr.normal(0,.35,k))
        rho=[.5,.9,1.][t%3];rp=[0.,.25,.8][(t//3)%3];sh=[0.,3.,6.][(t//2)%3]
        for sc in [.003,.01,.03]:
            r,_,info=evaluate_case(f'stress_{t:02}',u,g,[0.,3.,12.],rho,rp,sh,sc,power_grid=np.r_[np.arange(0,.1,.01),np.linspace(.1,3,30)]); rows+=r; upper.append(dict(scale=sc,**info))
    save('EXP12_controls',controls);save('EXP12_efficiency',rows);save('EXP12_upper_bound',upper)
    for r in controls:
        if r['method']=='dense': print(r['case'],'gain',r['gain_pct'],'s',r['s'])
    for sc in [.003,.01,.03]:
        x=[r for r in rows if r['method']=='dense' and r['scale']==sc]; print(sc,'positive',sum(r['gain_pct']>1e-8 for r in x),'mean',np.mean([r['gain_pct'] for r in x]),'max',max(r['gain_pct'] for r in x))
    plt.figure(figsize=(7,4)); scales=[.003,.01,.03];
    for k in [2,4]:
        y=[np.mean([r['gain_pct'] for r in rows if r['method']=='dense' and r['scale']==s and r['k']==k]) for s in scales];plt.semilogx(scales,y,'o-',label=f'K={k}')
    plt.xlabel('Assumed measurement noise scale');plt.ylabel('Mean two-frame gain (%)');plt.legend();plt.tight_layout();plt.savefig(OUT/'efficiency.png',dpi=160);plt.close()
if __name__=='__main__':main()
