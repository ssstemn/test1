"""EXP29-A historical diagnostic. Replays v2.4 T2 calibration tracks; not a blind test."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'isac_v15'),str(ROOT/'isac_v14')]
from front import match, configure, r
import numpy as np,pandas as pd
from scipy.stats import ncx2
O=Path(__file__).parent/'results'; NEW='--new' in sys.argv; O=O/'independent_dev' if NEW else O; O.mkdir(parents=True,exist_ok=True)
configure('T2',4)
eye=np.eye(r.NR,dtype=np.complex64)
def energy(x): return float(np.vdot(x,x).real)
def cov(y):
    z=y.reshape(r.NR,-1);return z@z.conj().T/r.DF
def weight(y,kind):
    R=cov(y)
    if kind=='old':return eye
    if kind=='scalar':return eye/(R.trace().real/r.NR)
    if kind=='s20':return np.linalg.inv(.8*R+.2*R.trace().real/r.NR*eye)
    vals,vec=np.linalg.eigh(R);noise=max(float(vals[:-1].mean()),1e-6);a=vec[:,-1];power=max(float(vals[-1])-noise,0)
    return (eye-power/(noise+power)*np.outer(a,a.conj()))/noise
def basis(q):
    rr,a,v=q;return r.steering(a,r.NR).astype('complex64')[:,None,None]*r.project(r.template(rr,a,v))
def calc(y,W,q):
    b=basis(q); wb=(W@b.reshape(r.NR,-1)).reshape(b.shape)
    nn= np.vdot(b,wb).real; dot=np.vdot(wb,y)
    return (float(abs(dot)**2/nn),dot/nn,nn) if nn>1e-8 else (0.,0j,0.)
def fixed(y,W,a):
    # Same historical coarse range/velocity grid and refinement schedule, exact supplied angle.
    if a is None:
        p,s,_=match(y,W);score,coef,q=calc(y,W,p);return p,s,coef,q
    ar=r.steering(a,r.NR).astype('complex64')
    beam=np.einsum('r,rs,smn->mn',ar.conj(),W,y,optimize=True)
    tx=np.einsum('t,mtn->mn',r.steering(a,r.NT).conj(),r.X)
    tpl=r.project((tx[None]*r.phase[:,None,:]).astype('complex64'))
    w=np.vdot(ar,W@ar).real
    nn=np.sum(abs(tpl)**2,axis=(1,2))*w
    s=abs(np.einsum('vmn,mn->vm',tpl.conj(),beam)@r.delay.conj().T)**2/np.maximum(nn[:,None],1e-7)
    vi,ri=np.unravel_index(s.argmax(),s.shape);p=np.array([r.RANGES[ri],a,r.VELOCITIES[vi]])
    best,coef,q=calc(y,W,p);step=np.array([2.5,0,2.5]);bounds=np.array([[50,-30,-15],[110,30,15]])
    for _ in range(6):
        for axis in (0,2):
            p0=p.copy()
            for sign in (-1,1):
                z=p0.copy();z[axis]+=sign*step[axis]
                if bounds[0,axis]<=z[axis]<=bounds[1,axis]:
                    sc,c,n=calc(y,W,z)
                    if sc>best:p,best,coef,q=z,sc,c,n
        step*=.5
    return p,best,coef,q
def db(x,y):return 10*np.log10(max(x,1e-30)/max(y,1e-30))
def unit():
    out=[]
    def test(name,val,tol):out.append(dict(check=name,value=val,tolerance=tol,passed=bool(val<=tol)))
    U=np.linalg.svd(r.Q,full_matrices=True)[0][:,:,r.Q.shape[-1]:]
    test('XU relative norm',np.linalg.norm(r.X@U)/np.linalg.norm(r.X),1e-5)
    test('UHU identity max',np.max(abs(U.conj().swapaxes(-1,-2)@U-np.eye(U.shape[-1]))),1e-5)
    test('static clutter retained energy',energy(r.project(r.clutter))/energy(r.clutter),1e-10)
    test('zero radial echo retained energy',energy(basis([80,0,0]))/energy(r.template(80,0,0))/r.NR,1e-10)
    for p in ([80,0,10],[82,1.4,8.7]):
        y=basis(p);pp,_,_,_=fixed(y,eye,p[1]);test('noiseless fixed angle range '+str(p),abs(pp[0]-p[0]),.2)
        test('noiseless fixed angle velocity '+str(p),abs(pp[2]-p[2]),.2)
    rng=np.random.default_rng(28029001);y=r.project(r.cn(rng,r.clutter.shape))+basis([82,1.4,8.7]);p,s,c,_=fixed(y,eye,None);p2,s2,c2,_=fixed(y,.37*eye,None)
    test('scalar search position max diff',np.max(abs(p-p2)),1e-8);test('scalar score relative deviation',abs(s2-.37*s)/max(s2,1e-12),1e-5);test('scalar coefficient relative diff',abs(c-c2)/max(abs(c),1e-12),1e-5)
    df=pd.DataFrame(out);df.to_csv(O/'a0_unit_checks.csv',index=False);print(df.to_string(index=False),flush=True)
    assert df.passed.all()
def main():
    unit()
    old=dict(np.load(ROOT/'isac_v14/results/T2_cal.npz'))
    count=12
    if NEW:
        ledger=pd.read_csv(O.parent/'seed_ledger.csv'); count=40
        old={'seeds':np.array([seed for motion in r.MOTIONS for split in ('select','accept') for seed in ledger.loc[ledger.source==f'A_new_{split}_{motion}','seed']],dtype=np.int64)}
    rows=[]
    # paired H0/H1; historic seed stream exactly matches e2.py.
    for i,seed in enumerate(old['seeds']):
        motion=r.MOTIONS[i//count];rng=np.random.default_rng(int(seed)+70000);r.cn(rng,r.clutter.shape)
        for t,(pos,rr,a,vr,jbs,rcs) in enumerate(r.states(int(seed),motion,16)):
            ar=r.steering(a,r.NR).astype('complex64')
            amp=np.sqrt(r.PT*r.LAM**2*rcs/((4*np.pi)**3*rr**4*r.NOISE))*np.exp(2j*np.pi*rng.random())
            echo=amp*ar[:,None,None]*r.template(rr,a,vr)
            noise=r.cn(rng,r.clutter.shape);jam=ar[:,None,None]*r.cn(rng,(r.M,r.N))*np.sqrt(jbs)
            cl=np.complex64(np.exp(1j*.35*(2*((seed//2)%2)-1)*t/15))*r.clutter
            en,ej,ec,ep=map(r.project,(noise,jam,cl,echo));null=r.project(noise+jam+cl);y=r.project(noise+jam+echo+cl);ideal=eye+jbs*np.outer(ar,ar.conj());W=np.linalg.inv(ideal)
            p0,a0=r.passive(y);pnull,anull=r.passive(null);p_angle=a0 if p0>=.12 else None; n_angle=anull if pnull>=.12 else None
            s1,coef,q=calc(y,W,[rr,a,vr]);n1,_,_=calc(null,W,[rr,a,vr]);rho=abs(amp)**2*q
            b=basis([rr,a,vr]);cos=abs(np.vdot(b,ep))/max(np.sqrt(energy(b)*energy(ep)),1e-30)
            assert cos>0.99999
            off=[abs(np.vdot(b,basis([rr+d,a,vr])))**2/(energy(b)*energy(basis([rr+d,a,vr]))) for d in (-10,-5,5,10)]
            base=dict(seed=int(seed),frame=t,motion=motion,split='select' if i%count<count//2 else 'accept',range_true=rr,angle_true=a,velocity_true=vr,jbs=jbs,rcs=rcs,active=jbs>0,echo_energy=energy(echo),echo_projected=energy(ep),clutter_projected=energy(ec),jam_projected=energy(ej),noise_projected=energy(en),retention=energy(ep)/energy(echo),sijnr_pre_db=db(energy(echo),energy(cl)+energy(jam)+energy(noise)),sijnr_post_db=db(energy(ep),energy(ec)+energy(ej)+energy(en)),rho=rho,q=q,pd_theory=ncx2.sf(-2*np.log(.05),2,2*rho),template_correlation=cos,range_offset_corr_max=max(off),passive_power=p0,passive_angle=a0,cov_error=np.linalg.norm(cov(y)-ideal)/np.linalg.norm(ideal),illumination=np.sum(abs(np.einsum('t,mtn->mn',ar.conj(),r.X))**2)/np.sum(abs(r.X)**2))
            rows.append(dict(**base,method='D1a',score=s1,null=n1,range_est=np.nan,angle_est=np.nan,velocity_est=np.nan,amp_re=coef.real,amp_im=coef.imag))
            for name,h1,h0,w1,w0,ang,ang0 in [('D0',r.project(noise+cl+echo),r.project(noise+cl),eye,eye,a,a),('D1',y,null,W,W,a,a),('D2',y,null,W,W,p_angle,n_angle),('D3_s20',y,null,weight(y,'s20'),weight(null,'s20'),p_angle,n_angle),('D4_old',y,null,eye,eye,None,None),('D4_scalar',y,null,weight(y,'scalar'),weight(null,'scalar'),None,None),('D4_rank1',y,null,weight(y,'rank1'),weight(null,'rank1'),None,None)]:
                assert np.linalg.eigvalsh(w1).min()>0 and np.linalg.eigvalsh(w0).min()>0
                p,s,c,_=fixed(h1,w1,ang);_,ns,_,_=fixed(h0,w0,ang0)
                rec=c*basis(p);p1,a1=r.passive(y-rec)
                rows.append(dict(**base,method=name,score=s,null=ns,range_est=p[0],angle_est=p[1],velocity_est=p[2],amp_re=c.real,amp_im=c.imag,power_after=p1,angle_after=a1,cov_error_after=np.linalg.norm(cov(y-rec)-ideal)/np.linalg.norm(ideal),boundary=bool(np.any(np.isclose(p,[50,-30,-15])|np.isclose(p,[110,30,15])))))
        print('A seed',seed,flush=True)
        pd.DataFrame(rows).to_csv(O/'a_detectability_frames.csv',index=False)
    summary()
def summary():
    d=pd.read_csv(O/'a_detectability_frames.csv');rows=[];tracks={}
    for m,g in d.groupby('method'):
        g=g.copy();th=-np.log(.05) if m=='D1a' else np.quantile(g[g.split=='select']['null'],.95,method='higher')
        g['det']=g.score>th;g['fa']=g['null']>th;g['valid']=g.det&(abs(g.range_est-g.range_true)<=5);g['wrong']=g.det&~g.valid
        g.loc[g.det==False,['range_est','angle_est','velocity_est','amp_re','amp_im']]=np.nan
        h=g[g.split=='accept'];tracks[m]=h.groupby(['motion','seed'])[['valid','wrong','fa','det']].mean()
        for label,k in [('all',h),*h.groupby('motion'),*[(f'active_{active}',v) for active,v in h.groupby('active')]]:
            rows.append(dict(method=m,group=label,frames=len(k),threshold=th,pfa=k.fa.mean(),pd=k.det.mean(),valid=np.nan if m=='D1a' else k.valid.mean(),wrong=np.nan if m=='D1a' else k.wrong.mean(),range_rmse=np.sqrt(np.mean((k.range_est-k.range_true)**2)),theory_pd=k.pd_theory.mean(),median_rho_db=10*np.log10(np.median(k.rho)),retention=k.retention.median(),sijnr_post_db=k.sijnr_post_db.median()))
        g['threshold']=th;g.to_csv(O/('a_'+m+'_gated.csv'),index=False)
    pd.DataFrame(rows).to_csv(O/'a_summary.csv',index=False)
    rng=np.random.default_rng(28029002);n=len(tracks['D1'])//3;draw=np.concatenate([rng.integers(i*n,(i+1)*n,(4000,n)) for i in range(3)],1);out=[]
    for m,ref in [('D1','D0'),('D2','D1'),('D3_s20','D2'),('D4_rank1','D4_old'),('D4_scalar','D4_old')]:
        diff=tracks[m]-tracks[ref]
        for col in diff:
            x=diff[col].values;lo,hi=np.quantile(x[draw].mean(1),[.025,.975]);out.append(dict(method=m,base=ref,metric=col,delta=x.mean(),lo=lo,hi=hi))
    pd.DataFrame(out).to_csv(O/'a_pair_ci.csv',index=False)
if __name__=='__main__':main()
