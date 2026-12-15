"""Synthetic frequency-domain OFDM snapshots, finite-state held-out decisions."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).parent/'results';O.mkdir(exist_ok=True)
SEED=20261215; M=16; N=64; NT=NR=8; C=3e8; LAM=C/3.5e9; PT=.1; BW=20e6; TS=36e-6
NOISE=10**((-174+10*np.log10(BW)+7-30)/10); F=(np.arange(M)-(M-1)/2)*1.23e6; DOP=2*10/LAM
UE=np.array([[100.,-20.],[100.,20.]]); XY=np.array([[x,y] for x in [65.,95.] for y in [-12.,12.]])
POS=np.repeat(XY,3,axis=0); J=np.tile([0.,3.,12.],4); DIST=np.linalg.norm(POS,axis=1); B=np.ones(len(J))/len(J)
SENSE=[0.,.01,.03,.06,.12,.24]; RCS=[.1,1.,10.]; TRAIN=100; TEST=150

def a(x,n):return np.exp(1j*np.pi*(x[...,1]/np.linalg.norm(x,axis=-1))[...,None]*np.arange(n))
def cn(rng,shape):return ((rng.standard_normal(shape,dtype=np.float32)+1j*rng.standard_normal(shape,dtype=np.float32))/np.sqrt(2)).astype('complex64')
H=a(UE,NT).conj(); V=np.linalg.pinv(H); V/=np.linalg.norm(V,axis=0)
G=PT/NOISE*(LAM/(4*np.pi))**2/np.linalg.norm(UE,axis=1)**3*np.abs(np.diag(H@V))**2
w=(np.eye(NT)-np.linalg.pinv(H)@H)@a(np.array([80.,0.]),NT);w/=np.linalg.norm(w)
JBS=J*(40/DIST)**2.5; I=J[:,None]*(40/np.linalg.norm(POS[:,None,:]-UE,axis=2))**2.5
A=(a(XY,NR)/np.sqrt(NR)).astype('complex64'); AT=a(XY,NT); RANGE=np.linalg.norm(XY,axis=1)

def wave(s):
    rng=np.random.default_rng(SEED); streams=np.linalg.qr(cn(rng,(N,3)))[0].T*np.sqrt(N)
    X=np.column_stack((V,w))@(np.sqrt([(1-s)/2,(1-s)/2,s])[:,None]*streams)
    _,sv,vh=np.linalg.svd(X,full_matrices=False);Q=vh[sv>1e-6].conj().T
    def proj(y):return y-(y@Q)@Q.conj().T
    raw=(AT.conj()@X)[:,None,:]*np.exp(-2j*np.pi*F[None,:,None]*2*RANGE[:,None,None]/C)*np.exp(2j*np.pi*DOP*TS*np.arange(N))[None,None,:]
    t=proj(raw);norm=(abs(t)**2).sum((1,2))
    cl=a(np.array([70.,35.]),NR)[:,None]*(a(np.array([70.,35.]),NT).conj()@X)[None,:]*.25
    assert np.linalg.norm(proj(cl))/np.linalg.norm(cl)<1e-8
    assert abs(np.mean(np.sum(abs(X)**2,axis=0))-1)<1e-6 and np.max(abs(H@w))<1e-10
    return raw.astype('complex64'),t.astype('complex64'),norm,Q.astype('complex64'),cl.astype('complex64')

def calibrate(s,rcs):
    raw,t,norm,Q,cl=wave(s); rank=Q.shape[1]; ne=M*(N-rank); tr=[];te=[];metrics=[]
    # Orthonormal nullspace coordinates preserve noise statistics and all matched scores.
    U=np.linalg.svd(Q.conj().T,full_matrices=True)[2][rank:].conj().T.astype('complex64')
    tc=(raw@U).astype('complex64'); assert np.allclose(np.sum(abs(tc)**2,axis=(1,2)),norm,rtol=1e-5)
    assert np.linalg.norm(cl@U)<1e-5
    gram=A.conj()@A.T; ev,vec=np.linalg.eigh(gram); L=(vec*np.sqrt(np.maximum(ev,0))).astype('complex64')
    # Verify exact projection and beam-domain residual on one explicit raw array snapshot.
    rng0=np.random.default_rng(SEED); Y0=cn(rng0,(M,NR,N))+cl[None,:,:]+a(XY[0],NR)[None,:,None]*raw[0,:,None,:]
    direct=np.einsum('qr,mrn->qmn',A.conj(),Y0-(Y0@Q)@Q.conj().T)@U
    compressed=np.einsum('qr,mrn->qmn',A.conj(),Y0@U)
    assert np.max(abs(direct-compressed))<2e-5
    for j in range(len(J)):
        rng=np.random.default_rng(SEED+100+j); ar=a(POS[j],NR).astype('complex64'); k=j//3
        amp=np.sqrt(PT*LAM**2*rcs/((4*np.pi)**3*DIST[j]**4*NOISE)); obs=[]; direction=A.conj()@ar
        for start in range(0,TRAIN+TEST,25):
            b=min(25,TRAIN+TEST-start); phase=np.exp(2j*np.pi*rng.random(b)).astype('complex64')
            # Simulate projected frequency-domain array noise in beam coordinates exactly.
            noise=cn(rng,(b,M,N-rank,4))@L.T
            jam=cn(rng,(b,M,N-rank))*np.sqrt(JBS[j]); echo=amp*phase[:,None,None]*tc[k][None,:,:]
            beams=np.moveaxis(noise+(jam+echo)[...,None]*direction,3,1).astype('complex64')
            dots=np.einsum('qmn,bqmn->bq',tc.conj(),beams,optimize=True);ah=(abs(dots)**2/norm).argmax(1)
            coef=dots[np.arange(b),ah]/norm[ah]; rb=beams-coef[:,None,None,None]*gram.T[ah,:,None,None]*tc[ah,None,:,:]
            pw=(abs(rb)**2).sum((2,3))/ne; ph=pw.argmax(1);pe=np.maximum((pw.max(1)-1)/NR,0)
            pb=np.digitize(pe,[.08,.5,1.5]); passive=ph*4+pb;joint=ah*16+passive
            obs.append(np.column_stack((passive,joint,ah,ph,pe)))
        obs=np.concatenate(obs);tr.append(obs[:TRAIN]);te.append(obs[TRAIN:]);e=obs[TRAIN:]
        metrics.append(dict(rcs=rcs,s=s,state=j,position_correct=np.mean(e[:,2]==k),position_mse=np.mean(np.sum((XY[e[:,2].astype(int)]-XY[k])**2,axis=1)),power_mse=np.mean((e[:,4]-JBS[j])**2),power_bias=np.mean(e[:,4]-JBS[j]),passive_pos_correct=np.mean(e[:,3]==k),echo_snr=amp**2*NR*norm[k]/(1+NR*JBS[j]),retention=norm[k]/np.sum(abs(raw[k])**2)))
    return np.array(tr),np.array(te),metrics

def transition(rho,rp):
    T=np.prod(np.where(POS[:,None,:]==POS[None,:,:],(1+rho)/2,(1-rho)/2),axis=2)*(rp*(J[:,None]==J[None,:])+(1-rp)/3)
    assert np.allclose(T.sum(1),1) and np.allclose(B@T,B);return T

def task(s,qos):
    p=np.linspace(0,1-s,201);P=np.stack((p,1-s-p),axis=1);R=np.log2(1+P[:,None,:]*G/(1+I));return R.sum(2)-2*np.maximum(qos-R,0).sum(2),R

def evaluate(tr,te,T,U,R,kind,qos):
    col=0 if kind=='passive' else 1;size=16 if col==0 else 64
    L=np.stack([np.bincount(x[:,col].astype(int),minlength=size) for x in tr]);L=(L+.25)/(TRAIN+.25*size)
    pred=(B[:,None]*L).T@T;pol=(pred@U.T).argmax(1);chosen=pol[te[:,:,col].astype(int)]
    u=np.einsum('ij,itj->it',T,U[chosen]);r=np.einsum('ij,itjk->itk',T,R[chosen]);out=np.einsum('ij,itjk->itk',T,(R[chosen]<qos).astype(float))
    return np.sum(pred*U[pol]),u,r.sum(2),out.mean()

def main():
    cal={};metrics=[]
    for rcs in RCS:
        for s in SENSE:
            tr,te,m=calibrate(s,rcs);cal[rcs,s]=(tr,te);metrics+=m
        print('calibrated',rcs,flush=True)
    pd.DataFrame(metrics).to_csv(O/'EXP14_16_measurements.csv',index=False)
    np.savez_compressed(O/'observations.npz',**{f'{r}_{s}_{i}':v[i] for (r,s),v in cal.items() for i in [0,1]})
    rows=[];selected=[]
    for rcs in RCS:
        for rho in [.5,.9,1.]:
            T=transition(rho,.25)
            for qos in [0.,.5,1.]:
                U,R=task(0,qos);cand=[]
                for s in SENSE:
                    tr,te=cal[rcs,s];cu,cr=task(s,qos)
                    for kind in ['passive','joint']:
                        tv,u,r,out=evaluate(tr,te,T,U,R,kind,qos);cand.append((s,kind,tv+cu[100]@B,u+cu[100]@B,r+cr[100].sum(1)[:,None],out))
                base=cand[1];best=max((c for c in cand if c[1]=='joint'),key=lambda c:c[2])
                def rec(c):
                    d=c[3]-base[3];se=np.sqrt(np.sum(d.var(1,ddof=1)/TEST))/len(J)
                    return dict(rcs=rcs,rho=rho,qos=qos,s=c[0],kind=c[1],utility=c[3].mean(),rate=c[4].mean(),future_outage=c[5],delta=d.mean(),ci95=1.96*se,train=c[2])
                rows.extend(rec(c) for c in cand)
                for name,c in [('passive_only',cand[0]),('shared',base),('selected',best)]:selected.append(dict(method=name,**rec(c)))
    pd.DataFrame(rows).to_csv(O/'EXP17_18_candidates.csv',index=False);df=pd.DataFrame(selected);df.to_csv(O/'EXP17_18_selected.csv',index=False)
    mm=pd.DataFrame(metrics).groupby(['rcs','s']).mean(numeric_only=True).reset_index();mm['position_rmse']=np.sqrt(mm.position_mse);mm['power_rmse']=np.sqrt(mm.power_mse);mm.to_csv(O/'measurements_summary.csv',index=False)
    print('G',G,'noise',NOISE,'JBS',JBS);print(mm[['rcs','s','position_correct','position_rmse','power_rmse','retention']].to_string(index=False));print(df[(df.rho==1)&(df.qos==0)].to_string(index=False));print(df[df.method=='selected'].to_string(index=False))
    for metric in ['position_correct','power_rmse']:
        plt.figure()
        for rcs in RCS:
            x=mm[mm.rcs==rcs];plt.plot(x.s,x[metric],'o-',label=f'RCS={rcs} m²')
        plt.xlabel('Dedicated sensing power fraction');plt.ylabel(metric);plt.legend();plt.tight_layout();plt.savefig(O/(metric+'.png'),dpi=160);plt.close()
    plt.figure();x=df[(df.method=='selected')&(df.rho==1)]
    for rcs in RCS:
        v=x[x.rcs==rcs];plt.errorbar(v.qos,v.delta,yerr=v.ci95,marker='o',label=f'RCS={rcs} m²')
    plt.axhline(0);plt.xlabel('Soft rate target');plt.ylabel('Held-out two-frame utility difference');plt.legend();plt.tight_layout();plt.savefig(O/'utility.png',dpi=160);plt.close()
if __name__=='__main__':main()
