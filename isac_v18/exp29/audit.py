"""Postprocessing only: exact A replay, known-template MC, physical comparison CIs."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import ncx2
O=Path(__file__).parent/'results'
root=Path(__file__).resolve().parents[2]
a=pd.read_csv(O/'a_detectability_frames.csv')
old=pd.read_csv(root/'isac_v17/e2_frames.csv')
checks=[]
for name in ('old','scalar','rank1'):
    z=a[a.method=='D4_'+name].merge(old[old.method==name],on=['seed','frame'],suffixes=('_new','_old'),validate='one_to_one')
    for col,x in [('score',z.score_new-z.score_old),('null',z.null_new-z.null_old),('range_error',z.range_est-z.range_true-z.range_error)]:
        checks.append(dict(method=name,field=col,rows=len(z),max_abs=np.max(abs(x))))
x=a[a.method=='D4_old'];y=a[a.method=='D4_scalar']
for axis in ('range_est','angle_est','velocity_est'):
    checks.append(dict(method='scalar_equivalence',field=axis,rows=len(x),max_abs=np.max(abs(x[axis].values-y[axis].values))))
pd.DataFrame(checks).to_csv(O/'a_reproduction_checks.csv',index=False)
# A1 analytic fixed candidate GLRT check in correctly whitened sufficient coordinate.
# This tests distribution, not multi-candidate search or front-end actual ROC.
rng=np.random.default_rng(28029301);n=100000;z=(rng.standard_normal(n)+1j*rng.standard_normal(n))/np.sqrt(2);tau=-np.log(.05);rows=[]
for rho in (0,.01,.1,1,3,10):
    empir=np.mean(abs(z+np.sqrt(rho))**2>tau);theory=ncx2.sf(2*tau,2,2*rho);se=np.sqrt(theory*(1-theory)/n)
    rows.append(dict(rho=rho,mc=n,threshold=tau,empirical=empir,theory=theory,standard_error=se,error=empir-theory))
pd.DataFrame(rows).to_csv(O/'a1_known_template_mc.csv',index=False)
# Historical E2 and independent A comparison: check pfa equivalence interval as prespecified.
for directory in [O,O/'independent_dev']:
    if not (directory/'a_pair_ci.csv').exists():continue
    ci=pd.read_csv(directory/'a_pair_ci.csv');ci['equal_pfa_ci_within_2pp']=np.where(ci.metric=='fa',(ci.lo>=-.02)&(ci.hi<=.02),False);ci.to_csv(directory/'a_pair_ci.csv',index=False)
# B comparisons aligned by held-out historical trajectory. Separate thresholds per config.
if (O/'b_physics_summary.csv').exists():
    d=pd.read_csv(O/'b_physics_frames.csv');tracks={}
    for m,g in d.groupby('config'):
        th=np.quantile(g[g.split=='select']['null'],.95,method='higher');h=g[g.split=='accept'].copy();h['fa']=h['null']>th;h['valid']=(h.score>th)&(abs(h.range_est-h.range_true)<=5);h['wrong']=(h.score>th)&~h.valid
        tracks[m]=h.groupby(['motion','seed'])[['fa','valid','wrong']].mean()
    rng=np.random.default_rng(28029302);idx=np.concatenate([rng.integers(i*6,(i+1)*6,(4000,6)) for i in range(3)],1);out=[]
    for m,h in tracks.items():
        diff=h-tracks['P']
        for metric in diff:
            val=diff[metric].values;lo,hi=np.quantile(val[idx].mean(1),[.025,.975]);out.append(dict(config=m,base='P',metric=metric,delta=val.mean(),lo=lo,hi=hi))
    pd.DataFrame(out).to_csv(O/'b_pair_ci.csv',index=False)
