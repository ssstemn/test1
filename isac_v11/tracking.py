"""Exploratory causal range+passive-bearing EKF on the archived frontend pilot.
Uses original projection output, not weighted variant. Fixed physical priors, no test tuning.
Truth only enters oracle diagnostics and evaluation; measured values reconstructed from recorded errors.
"""
from run import *
from collections import defaultdict
DT=.1; F4=np.eye(4);F4[:2,2:]=DT*np.eye(2);B=np.vstack((.5*DT**2*np.eye(2),DT*np.eye(2)));Q4=36*B@B.T; EYE=np.eye(4)

def update(x,c,z,h,J,R,angular=False,gate=False):
 innovation=z-h
 if angular:innovation=(innovation+np.pi)%(2*np.pi)-np.pi
 S=float(J@c@J+R)
 if gate and innovation**2/S>9:return x,c,False
 K=c@J/S;x=x+K*innovation;A=EYE-np.outer(K,J);c=A@c@A.T+R*np.outer(K,K)
 return x,c,True

def run_track(rows,mode,schedule=None):
 x=np.array([79.5,0.,0.,0.]);cov=np.diag([12.**2,15.**2,8.**2,8.**2]);history=[];last=None
 for t,row in enumerate(rows):
  if t:x=F4@x;cov=F4@cov@F4.T+Q4
  rhat=row['range']+row['range_error'];ahat=row['angle']+row['angle_error'];pb=row['passive_power'];ab=row['passive_doa'];good=row['detected']>0 and 51<rhat<109 and (pb<.12 or abs(ahat-ab)<=8)
  # No use of the true position for gate or filter. The previous candidate must also be credible.
  permitted=good and last is not None and last[0] and abs(rhat-last[1])<=5 and abs(ahat-last[2])<=5;last=(good,rhat,ahat)
  if pb>=.12:
   r2=x[:2]@x[:2];j=np.array([-x[1]/r2,x[0]/r2,0,0]);x,cov,_=update(x,cov,np.deg2rad(ab),np.arctan2(x[1],x[0]),j,np.deg2rad(2.)**2,angular=True,gate=True)
  accepted=False
  if (mode=='actual' and permitted) or (mode=='sparse_ideal' and schedule[t]) or mode=='ideal':
   r=np.linalg.norm(x[:2]);j=np.r_[x[:2]/r,0.,0.];z=rhat if mode=='actual' else row['range'];x,cov,accepted=update(x,cov,z,r,j,25. if mode=='actual' else .01,gate=(mode=='actual'))
  r=np.linalg.norm(x[:2]);j=np.r_[x[:2]/r,0.,0.];sd=np.sqrt(j@cov@j);history.append((r,sd,accepted))
 return np.array(history)

def main():
 with (O/'frontend_matching_frames.csv').open() as f:rows=list(csv.DictReader(f))
 groups=defaultdict(list)
 for row in rows:
  if row['weighted']!='0':continue
  row={k: (v if k=='motion' else float(v)) for k,v in row.items()};groups[int(row['seed'])].append(row)
 records=[]
 for seed,rr in groups.items():
  rr=sorted(rr,key=lambda r:r['frame']);actual=run_track(rr,'actual');schedule=actual[:,2].astype(bool)
  for name,estimate in [('passive',run_track(rr,'passive')),('actual',actual),('sparse_ideal',run_track(rr,'sparse_ideal',schedule)),('ideal',run_track(rr,'ideal'))]:
   anchored=np.cumsum(estimate[:,2])>0
   for t,(r,sd,used) in enumerate(estimate):records.append(dict(seed=seed,motion=rr[t]['motion'],frame=t,method=name,range_error=r-rr[t]['range'],std=sd,accepted=used,anchored=int(anchored[t]),cover90=int(abs(r-rr[t]['range'])<=1.644854*sd)))
 save('tracking_frames',records);out=[]
 for m in ['all']+MOTIONS:
  for method in ['passive','actual','sparse_ideal','ideal']:
   rr=[r for r in records if r['method']==method and (m=='all' or r['motion']==m)];out.append(dict(motion=m,method=method,frames=len(rr),rmse=np.sqrt(np.mean([r['range_error']**2 for r in rr])),coverage90=np.mean([r['cover90'] for r in rr]),mean_std=np.mean([r['std'] for r in rr]),accepted_fraction=np.mean([r['accepted'] for r in rr]),anchored_fraction=np.mean([r['anchored'] for r in rr]),tracks_with_anchor=len(set(r['seed'] for r in rr if r['anchored']))))
 save('tracking_summary',out)
 for r in out:print(r)
if __name__=='__main__':main()
