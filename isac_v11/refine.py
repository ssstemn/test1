"""Grid refinement on fixed reconstructed observations; no new waveforms."""
import run as m
from run import *
d=np.load(O/'replay.npz');tr,ts,te,ss=(d[k] for k in ('train','train_seeds','test','test_seeds'));rows=[]
for shadow in (3.,6.):
 truth=target(te,ss,shadow)[:,3:];pred,amb=predict(tr,target(tr,ts,shadow),te,truth)
 for units in (20,80,200):
  m.P=np.column_stack((np.linspace(0,1,units+1),np.linspace(1,0,units+1)))
  for name in ['geometry_prior','passive','ideal_range','future_oracle']:
   # Chunk to limit memory.
   pieces=[decisions(pred[name][i:i+8],truth[i:i+8])[0] for i in range(0,len(truth),8)];rr=np.concatenate(pieces)
   rows.append(dict(shadow=shadow,power_actions=units+1,method=name,sumrate=rr.mean()))
 n=(1+truth)/G;ideal_p=np.clip((1+n[...,1]-n[...,0])/2,0,1);p=np.stack((ideal_p,1-ideal_p),axis=-1);rc=np.log2(1+p/n).sum(-1);eq=np.log2(1+.5/n).sum(-1);print('shadow',shadow,'effective gain',G,'n median',np.median(n),'continuous oracle',rc.mean(),'equal loss',(rc-eq).mean(),'oracle p1 within 0.4 to 0.6',np.mean((ideal_p>=.4)&(ideal_p<=.6)))
 m.P=np.column_stack((np.linspace(0,1,21),np.linspace(1,0,21)))
save('refine',rows)
for r in rows:print(r)
