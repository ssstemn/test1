import numpy as np
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).parent/'results'; OUT.mkdir(exist_ok=True)
P=10.
def rate(p,n): return np.log2(1+p/n[...,0])+np.log2(1+(P-p)/n[...,1])
def wf(n): return np.clip((P+n[...,1]-n[...,0])/2,0,P)
def save(name,header,rows):
 with (OUT/(name+'.csv')).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(header);w.writerows(rows)
def plot(name,x,ys,xlabel,ylabel):
 plt.figure()
 for label,y in ys.items(): plt.plot(x,y,'o-',label=label)
 plt.xlabel(xlabel);plt.ylabel(ylabel);plt.legend();plt.tight_layout();plt.savefig(OUT/(name+'.png'),dpi=160);plt.close()
n=np.array([4.,3.]); rows=[]
for a in np.linspace(0,2.5,11):
 for label,e in [('common',np.array([a,a])),('differential',np.array([a,-a]))]:
  loss=rate(wf(n),n)-rate(wf(n+e),n); approx=np.sum((e-e.mean())**2)/(2*np.log(2)*8.5**2)
  rows.append((a,label,np.mean(e**2),loss,approx))
save('H1',['amplitude','mode','mse','loss','approx'],rows);plot('H1',np.linspace(0,2.5,11),{k:[r[3] for r in rows if r[1]==k] for k in ['common','differential']},'Error amplitude','Rate loss')
states=np.array([[c,d] for c in [-2,2] for d in [-3,3]]); noises=np.column_stack((5+states.sum(1),5+states[:,0]-states[:,1]))+1
prior=np.ones(4)/4; grid=np.linspace(0,P,401); R=rate(grid[:,None],noises[None,:,:]); oracle=R.max(0)
def transition(rc,rd):
 return np.prod(np.where(states[:,None,:]==states[None,:,:],(1+np.array([rc,rd]))/2,(1-np.array([rc,rd]))/2),axis=2)
def obs(mode,q):
 return np.stack([np.where(states[:,mode]>0,q,1-q),np.where(states[:,mode]>0,1-q,q)],axis=1)
def value(b): return np.max(R@b)
def future(mode,q,T):
 O=obs(mode,q); out=0.; mse=0.; proxy=0.
 for j in range(2):
  joint=prior*O[:,j]; prob=joint.sum(); b=joint/prob; pred=b@T
  out+=prob*value(pred)
  m=b@states; mse+=prob*np.sum(b*np.sum((states-m)**2,axis=1))
  nd=noises[:,0]-noises[:,1]; mu=pred@nd; var=pred@((nd-mu)**2)
  proxy+=prob*var/(4*np.log(2)*11**2)
 return out,mse,proxy
T=transition(1,1); rows=[]
for mode,q in [(0,.99),(1,.75)]:
 v,m,l=future(mode,q,T);rows.append(('common' if mode==0 else 'differential',q,m,v,prior@oracle-v,l))
save('H2',['mode','accuracy','state_mse','future_rate','decision_loss','proxy'],rows)
rows=[]
for rho in np.linspace(0,1,11):
 T=transition(.9,rho);v,m,l=future(1,.95,T);rows.append((rho,v-value(prior),l))
save('H3',['rho','information_gain','proxy_loss'],rows);plot('H3',np.linspace(0,1,11),{'Exact Bayesian gain':[r[1] for r in rows]},'State correlation','Future rate gain')
rows=[]; ss=np.linspace(0,4,81)
for scale in [.05,.1,.5]:
 for rho in np.linspace(0,1,11):
  T=transition(.9,rho); candidates=[]
  for mode in [0,1]:
   for s in ss:
    q=.5+.49*(1-np.exp(-s/scale)); budget=P-s; p=np.linspace(0,budget,401)
    cur=np.max((np.log2(1+p[:,None]/noises[:,0])+np.log2(1+(budget-p[:,None])/noises[:,1]))@prior)
    v,m,l=future(mode,q,T); candidates.append((cur+v,cur-l,mode,s,cur,v))
  exact=max(candidates,key=lambda x:x[0]); proxy=max(candidates,key=lambda x:x[1]); greedy=candidates[0]; fixed=min((x for x in candidates if x[2]==1),key=lambda x:abs(x[3]-1))
  for name,x in [('myopic',greedy),('fixed',fixed),('exact',exact),('proxy',proxy)]: rows.append((scale,rho,name,x[2],x[3],x[4],x[5],x[0]))
save('H4',['measurement_scale','rho','method','mode','sensing_power','current_rate','future_rate','total_rate'],rows);plot('H4',np.linspace(0,1,11),{k:[r[-1] for r in rows if r[0]==.1 and r[2]==k] for k in ['myopic','fixed','exact','proxy']},'State correlation','Two-frame sum rate')
for f in ['H1','H2','H3','H4']: print(f,(OUT/(f+'.csv')).read_text()[-1200:])
