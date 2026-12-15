import numpy as np
from scipy.special import ndtr
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).parent/'results'; O.mkdir(exist_ok=True)
# normalized power: noise=1, reference JNR at 40 m = 3 or 12
P=10.; alpha=2.5; bs=np.array([0.,0.]); ue=np.array([[100.,-20.],[100.,20.]])
xy=np.array([[x,y] for x in [65.,95.] for y in [-12.,12.]])
z=np.array([[x,y,j] for x,y in xy for j in [3.,12.]])
b=np.ones(len(z))/len(z); d=np.linalg.norm(z[:,:2],axis=1)
I=z[:,2,None]*(40/np.linalg.norm(z[:,None,:2]-ue,axis=2))**alpha
# symmetric UE channel gains normalized to one (fixed ZF equivalent channel)
n=1+I; g=np.linspace(0,1,201)
M=np.eye(2)-np.ones((2,2))/2

def rate_matrix(s):
 p=(P-s)*g[:,None]; return np.log2(1+p/n[:,0])+np.log2(1+(P-s-p)/n[:,1])
R=rate_matrix(0); oracle=R.max(0)
def bins(mu,sd,edges):
 c=ndtr((np.asarray(edges)[None,:]-mu[:,None])/sd[:,None]); return np.diff(c,axis=1)
# Passive observation: calibrated received power in dB and DOA, independently noisy conditional on state.
ang=np.arctan2(z[:,1],z[:,0]); db=10*np.log10(z[:,2]*(40/d)**alpha)
B=bins(db,np.full(len(z),2.),[-np.inf,-5,0,5,np.inf]); A=bins(ang,np.full(len(z),.12),[-np.inf,0,np.inf]); passive=(B[:,:,None]*A[:,None,:]).reshape(len(z),-1)
def trans(rg,rp):
 return np.prod(np.where(z[:,None,:]==z[None,:,:],(1+np.array([rg,rg,rp]))/2,(1-np.array([rg,rg,rp]))/2),axis=2)
def likelihood(s,mode,scale):
 if s==0:return passive
 # surrogate effective range/angle measurement noise, not a calibrated radar CRB
 mu=d if mode=='range' else ang
 sd=np.full(len(z),(8. if mode=='range' else .08)*np.sqrt(scale/s))*np.sqrt(1+z[:,2]*(40/d)**alpha)
 edges=[-np.inf,72,84,96,np.inf] if mode=='range' else [-np.inf,-.12,0,.12,np.inf]
 L=bins(mu,sd,edges);return (passive[:,:,None]*L[:,None,:]).reshape(len(z),-1)
def eval_obs(L,T):
 joint=b[:,None]*L; w=joint.sum(0); good=w>1e-15; w=w[good]; post=joint[:,good].T/w[:,None]; pred=post@T
 val=w@np.max(pred@R.T,axis=1)
 diff=n[:,0]-n[:,1]; var=pred@(diff**2)-(pred@diff)**2
 # fixed reference water level, local proxy only
 proxy=w@var/(4*np.log(2)*((P+n.mean()*2)/2)**2)
 mse=w@(post@np.sum(z[:,:2]**2,axis=1)-np.sum((post@z[:,:2])**2,axis=1))
 return val,proxy,mse

def save(name,header,rows):
 with (O/(name+'.csv')).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(header);w.writerows(rows)
# H1: physically induced equal position-error amplitude, evaluate plug-in allocation
rows=[]
for idx in range(len(z)):
 for a in [1,2,4,8]:
  for axis in [0,1]:
   losses=[]
   for sign in [-1,1]:
    est=z[idx,:2].copy();est[axis]+=sign*a
    nh=1+z[idx,2]*(40/np.linalg.norm(est-ue,axis=1))**alpha
    p=np.clip((P+nh[1]-nh[0])/2,0,P); true=n[idx]; opt=np.clip((P+true[1]-true[0])/2,0,P)
    r=lambda p:np.log2(1+p/true[0])+np.log2(1+(P-p)/true[1]);losses.append(r(opt)-r(p))
   rows.append([idx,a,axis,np.mean(losses)])
save('H1',['state','position_error_m','axis','loss'],rows)
# H2-H4 exact finite-state Bayesian benchmark, shared passive measurements
rows2=[]; rows3=[]; rows4=[]
for scale in [.1,1.,10.]:
 for rho in [0.,.25,.5,.75,1.]:
  T=trans(rho,.25); base=eval_obs(passive,T)[0]; candidates=[]
  for s in np.linspace(0,3,31):
   cur=np.max(rate_matrix(s)@b)
   for mode in ['range','angle']:
    v,l,m=eval_obs(likelihood(s,mode,scale),T);candidates.append((cur+v,cur-l,m,s,mode,cur,v))
    if abs(s-.5)<1e-9:rows2.append([scale,rho,mode,m,v, b@oracle-v])
  for method,c in [('myopic',candidates[0]),('fixed',next(c for c in candidates if c[3]==.5 and c[4]=='range')),('mse',min((c for c in candidates if c[3]==.5),key=lambda c:c[2])),('exact',max(candidates,key=lambda c:c[0])),('proxy',max(candidates,key=lambda c:c[1]))]:rows4.append([scale,rho,method,c[3],c[4],c[5],c[6],c[0]])
  rows3.append([scale,rho,eval_obs(likelihood(.5,'angle',scale),T)[0]-base])
save('H2',['scale','rho','mode','position_mse','future_rate','regret'],rows2);save('H3',['scale','rho','gain'],rows3);save('H4',['scale','rho','method','sensing_power','mode','current_rate','future_rate','total'],rows4)
for name,rs in [('H1',rows),('H2',rows2),('H3',rows3),('H4',rows4)]:
 plt.figure()
 if name=='H1':
  for axis in [0,1]:plt.plot([1,2,4,8],[np.mean([r[3] for r in rs if r[1]==a and r[2]==axis]) for a in [1,2,4,8]],'o-',label=['x','y'][axis])
  plt.xlabel('Position error (m)');plt.ylabel('Rate loss')
 elif name=='H2':
  for mode in ['range','angle']:
   rr=[r for r in rs if r[2]==mode and r[1]==1];plt.plot([r[3] for r in rr],[r[5] for r in rr],'o-',label=mode)
  plt.xlabel('Position MSE (m²)');plt.ylabel('Decision regret')
 else:
  for method in ([.1,1.,10.] if name=='H3' else ['myopic','fixed','mse','exact','proxy']):
   rr=[r for r in rs if (r[0]==method if name=='H3' else r[0]==.1 and r[2]==method)];plt.plot([r[1] for r in rr],[r[-1] for r in rr],'o-',label=str(method))
  plt.xlabel('Geometry correlation');plt.ylabel('Future gain' if name=='H3' else 'Two-frame rate')
 plt.legend();plt.tight_layout();plt.savefig(O/(name+'.png'),dpi=160);plt.close()
print('H1 at 4m:',[np.mean([r[3] for r in rows if r[1]==4 and r[2]==a]) for a in [0,1]])
print('H2', [r for r in rows2 if r[1]==1]); print('H4',[r for r in rows4 if r[1]==1]);print('H3',rows3)
