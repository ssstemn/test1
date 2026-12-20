"""B physical-budget isolated D1 diagnostics, ideal direction and same-source white interference."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from scipy.stats import ncx2
ROOT=Path(__file__).resolve().parents[2];O=Path(__file__).parent/'results'
sys.path[:0]=[str(ROOT/'isac_v14')]
import scan as s
from capture_t2 import configure
configure('T2',4)
r=s.r;C=r.C;N0=10**((-174+7-30)/10);DF=120e3;M=128;NR=8;NT=8;DT=1e-5;F=(np.arange(M)-(M-1)/2)*DF
ranges=r.RANGES;vels=r.VELOCITIES;delay=np.exp(-4j*np.pi*ranges[:,None]*F/C).astype(np.complex64)
_,_,_,V=s.topology('T2');K=V.shape[1]
rng=np.random.default_rng(28029201)
bits=2*rng.integers(0,2,(2,M,K,1024))-1
symbols=((bits[0]+1j*bits[1])/np.sqrt(2*K)).astype(np.complex64)
X0=(V@symbols).astype(np.complex64)
def make(n):
    X=X0[:,:,:n].copy()
    # Rank-k transmitted symbol subspace; projection onto orthogonal complement.
    Q=np.linalg.qr(symbols[:,:,:n].conj().swapaxes(-1,-2),mode='reduced')[0]
    def proj(y):return y-np.einsum('...mk,mnk->...mn',np.einsum('...mn,mnk->...mk',y,Q,optimize=True),Q.conj(),optimize=True)
    return X,proj
CON=[('P',3.5e9,256,.1),('P_f',30e9,256,.1),('P_T_equal_energy',3.5e9,1024,.025),('P_T_equal_power',3.5e9,1024,.1)]
def energy(x):return float(np.vdot(x,x).real)
def make_match(tx,project,lam,t):
    phase=np.exp(4j*np.pi*vels[:,None]*t/lam).astype(np.complex64)
    tpl=project(tx[None]*phase[:,None,:]);norms=np.sum(abs(tpl)**2,axis=(1,2))
    def basis(rr,vr):return project(tx*np.exp(4j*np.pi*vr*t/lam).astype(np.complex64))*np.exp(-4j*np.pi*F*rr/C).astype(np.complex64)[:,None]
    def search(y):
        sc=abs(np.einsum('vmn,mn->vm',tpl.conj(),y)@delay.conj().T)**2/np.maximum(norms[:,None],1e-12)
        i,j=np.unravel_index(sc.argmax(),sc.shape);p=np.array([ranges[j],vels[i]])
        def score(p):
            b=basis(*p);d=energy(b);return abs(np.vdot(b,y))**2/d if d>1e-8 else 0.
        best=score(p);step=np.array([2.5,2.5])
        for _ in range(6):
            for axis in (0,1):
                prev=p.copy()
                for sign in (-1,1):
                    z=prev.copy();z[axis]+=sign*step[axis]
                    if (50<=z[0]<=110 and -15<=z[1]<=15):
                        a=score(z)
                        if a>best:p,best=z,a
            step*=.5
        return p,float(best)
    return basis,search
def main():
    old=dict(np.load(ROOT/'isac_v14/results/T2_cal.npz'));rows=[];configs=[];checks=[]
    for name,f,n,power in CON:
        lam=C/f;t=(np.arange(n)-(n-1)/2)*DT;X,project=make(n)
        noise=N0*DF
        pow_avg=np.mean(np.sum(abs(X)**2,axis=1))
        noise_sim=r.cn(np.random.default_rng(28029202),(M,n))
        checks.append(dict(config=name,symbol_power=pow_avg,projection_error=np.linalg.norm(project(X.transpose(1,0,2)))/np.linalg.norm(X),noise_variance_before=energy(noise_sim)/(M*n),noise_variance_after=energy(project(noise_sim))/(M*(n-K))))
        configs.append(dict(config=name,fc=f,M=M,N=n,NT=NT,NR=NR,spacing_hz=DF,bandwidth_hz=M*DF,useful_s=1/DF,cp_s=DT-1/DF,cpi_s=n*DT,power_W=power,total_energy_J=power*n*DT,per_tone_power_W=power/M,noise_psd_W_Hz=N0,per_bin_noise_W=noise,range_resolution_m=C/(2*M*DF),unambiguous_range_m=C/(2*DF),max_delay_s=2*110/C,unambiguous_speed_mps=lam/(4*DT),df=int(M*(n-K)),rx_spacing_m=lam/2))
        for i,seed in enumerate(old['seeds']):
            motion=r.MOTIONS[i//12]
            for frame,(pos,rr,a,vr,jbs,rcs) in enumerate(r.states(int(seed),motion,16)):
                # Common normalized noise cells and symbols: identical seeds for each configuration.
                rng=np.random.default_rng(np.random.SeedSequence([28029203,int(seed),frame]))
                noise_raw=r.cn(rng,(M,1024))[:,:n];jam_raw=r.cn(rng,(M,1024))[:,:n];phi=np.exp(2j*np.pi*rng.random())
                # Recover 40m equivalent historical reference band received power, then free-space EIRP.
                Pj=jbs*(rr/40)**2.5*r.NOISE*(4*np.pi*40/r.LAM)**2
                jnorm=Pj/M*(lam/(4*np.pi*rr))**2/noise
                enorm=power/M*lam**2*rcs/((4*np.pi)**3*rr**4*noise)
                tx=np.einsum('t,mtn->mn',r.steering(a,NT).conj(),X).astype(np.complex64)
                basis,search=make_match(tx,project,lam,t)
                b=basis(rr,vr);sig=np.sqrt(enorm)*phi*b
                # Known-angle spatial matched output, exact jammer covariance along a: var=1/NR+jnorm.
                var=1/NR+jnorm
                y0=project(noise_raw/np.sqrt(NR)+np.sqrt(jnorm)*jam_raw)/np.sqrt(var);y1=y0+sig/np.sqrt(var)
                p,score=search(y1);_,null=search(y0)
                rho=energy(sig)/var
                rows.append(dict(config=name,seed=int(seed),frame=frame,motion=motion,split='select' if i%12<6 else 'accept',range_true=rr,velocity_true=vr,range_est=p[0],velocity_est=p[1],active=jbs>0,rcs=rcs,jammer_eirp_W=Pj,jammer_jnr_per_tone=jnorm,echo_power_ratio_per_tone=enorm,illumination=energy(tx)/energy(X),rho=rho,retention=energy(b)/energy(tx),post_sijnr_db=10*np.log10(max(energy(sig),1e-30)/(M*(n-K)*var)),score=score,null=null,known_template_pd=ncx2.sf(-2*np.log(.05),2,2*rho)))
            if i%6==5:print('B',name,i+1,flush=True)
        pd.DataFrame(rows).to_csv(O/'b_physics_frames.csv',index=False)
        pd.DataFrame(configs).to_csv(O/'b_configs.csv',index=False)
        pd.DataFrame(checks).to_csv(O/'b_unit_checks.csv',index=False)
    d=pd.DataFrame(rows);summary=[]
    for name,g in d.groupby('config',sort=False):
        th=np.quantile(g[g.split=='select']['null'],.95,method='higher');h=g[g.split=='accept'].copy();h['det']=h.score>th;h['valid']=h.det&(abs(h.range_est-h.range_true)<=5);h['wrong']=h.det&~h.valid;h['fa']=h['null']>th
        for label,q in [('all',h),*h.groupby('motion'),*[(f'active_{k}',v) for k,v in h.groupby('active')]]:
            summary.append(dict(config=name,group=label,frames=len(q),threshold=th,pfa=q.fa.mean(),pd=q.det.mean(),valid=q.valid.mean(),wrong=q.wrong.mean(),median_rho_db=10*np.log10(np.median(q.rho)),theory_pd=q.known_template_pd.mean(),retention=q.retention.median(),post_sijnr_db=q.post_sijnr_db.median()))
    pd.DataFrame(summary).to_csv(O/'b_physics_summary.csv',index=False)
if __name__=='__main__':main()
