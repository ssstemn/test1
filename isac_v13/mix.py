"""Calibration-only choice of one conservative mixture; exact mass by record repetition."""
import experiment as z
import numpy as np,json

def mix(a,b,age,schedule):
 # 4 equally weighted blocks, no independent per-user sampling.
 n=np.where(age<0,0,np.where(age==0,schedule[0],np.where(age<=3,schedule[1],schedule[2])))
 return np.concatenate([np.where((n>i)[...,None,None],a,b) for i in range(4)],axis=-2)

def choose():
 train,cal,test,tt,ct,st,th,rr,ra,sc=z.setup();p,_,y,_,_=z.predict(train,cal,tt,ct,th,sc,3.);age=ct['actual']['age'][:,2:-1];out=[]
 for s in [(4,2,1),(4,1,0)]:
  cr=z.e.metrics(mix(p['actual'],p['physical_passive'],age,s),y)[0];out.append(dict(schedule=s,crps=float(cr.mean())))
 pick=min(out,key=lambda r:r['crps']);path=z.O/'mix_config.json';obj=dict(candidates=out,selected=pick,selection='min calibration 3dB CRPS; age 0,1-3,>=4; quarter units');assert not path.exists() or json.loads(path.read_text())==json.loads(json.dumps(obj));path.write_text(json.dumps(obj,indent=2));print(obj,flush=True)
if __name__=='__main__':choose()
