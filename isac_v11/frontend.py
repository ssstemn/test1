"""Original projection matched filter and same-frame covariance-weighted comparison.
Reconstructs numerical path of Stage5 EXP23a and EXP26a1, plus component-level metrics.
"""
from run import *
RANGES=np.arange(50.,111.,5.);VELOCITIES=np.arange(-15.,16.,5.)
tx=np.einsum('at,mtn->amn',steering(ANGLES,NT).conj(),X);delay=np.exp(-4j*np.pi*RANGES[:,None]*F/C).astype('complex64');phase=np.exp(4j*np.pi*VELOCITIES[:,None]*SLOW/LAM)
raw=(tx[:,None,:,:]*phase[None,:,None,:]).astype('complex64');templates=project(raw);norms=np.einsum('avmn,avmn->av',templates.conj(),templates).real

def match(y,weighted):
 n=norms
 if weighted:
  flat=y.reshape(NR,-1).astype('complex128');cov=flat@flat.conj().T/DF;loaded=.85*cov+.15*cov.trace().real/NR*np.eye(NR);iv=np.linalg.solve(loaded,np.eye(NR));y=np.einsum('rs,smn->rmn',iv,y,optimize=True);weights=np.einsum('ar,rs->as',A.conj(),iv);n=n*np.einsum('ar,ar->a',weights,A).real[:,None]
 beam=np.einsum('ar,rmn->amn',A.conj(),y,optimize=True);products=np.einsum('avmn,amn->avm',templates.conj(),beam);scores=abs(products@delay.conj().T)**2/np.maximum(n[:,:,None],1e-7);ai,vi,ri=np.unravel_index(scores.argmax(),scores.shape);par=np.array([RANGES[ri],ANGLES[ai],VELOCITIES[vi]])
 def score(q):
  r,a,v=q;t=project(template(r,a,v));ar=steering(a,NR).astype('complex64')/np.sqrt(NR);basis=ar[:,None,None]*t;nn=np.vdot(basis,basis).real
  if weighted:nn*=np.vdot(ar,iv@ar).real
  if nn<=1e-7:return 0.,0j
  dot=np.vdot(basis,y);return float(abs(dot)**2/nn),dot/nn
 best,coef=score(par);step=np.array([2.5,1.5,2.5]);bounds=np.array([[50,-30,-15],[110,30,15]])
 for _ in range(6):
  for axis in range(3):
   prev=par.copy()
   for sign in (-1,1):
    candidate=prev.copy();candidate[axis]+=sign*step[axis]
    if not bounds[0,axis]<=candidate[axis]<=bounds[1,axis]:continue
    s,c=score(candidate)
    if s>best:par,best,coef=candidate,s,c
  step*=.5
 rec=coef*steering(par[1],NR)[:,None,None]/np.sqrt(NR)*template(*par)
 return par,best,project(rec)

def passive(y):
 beam=np.einsum('ar,rmn->amn',A.conj(),y,optimize=True);power=np.einsum('amn,amn->a',beam.conj(),beam).real/DF;ix=power.argmax();return float((power[ix]-1)/NR),float(ANGLES[ix])
def cohort(base,count,cal):
 rows=[]
 for i,motion in enumerate(MOTIONS):
  for j in range(count):
   seed=base+100*i+j;rng=np.random.default_rng(seed+70000);cn(rng,clutter.shape)
   for t,(pos,r,a,vr,jbs,rcs) in enumerate(states(seed,motion,12)):
    ar=steering(a,NR).astype('complex64');amp=np.sqrt(PT*LAM**2*rcs/((4*np.pi)**3*r**4*NOISE));echo=amp*np.exp(2j*np.pi*rng.random())*ar[:,None,None]*template(r,a,vr);noise=cn(rng,clutter.shape);jam=ar[:,None,None]*cn(rng,(M,N))*np.sqrt(jbs);base_signal=noise+jam;y=project(base_signal+echo+clutter);null=project(base_signal);p0,a0=passive(y);e=project(echo);ideal=np.eye(NR)+jbs*ar[:,None]*ar[None,:].conj()
    def cov_error(x):
     flat=x.reshape(NR,-1);return np.linalg.norm(flat@flat.conj().T/DF-ideal)/np.linalg.norm(ideal)
    for w in (False,True):
     par,score,rec=match(y,w);ns=match(null,w)[1] if cal or t%3==0 else np.nan;p1,a1=passive(y-rec);power=lambda q:np.vdot(q,q).real
     rows.append(dict(seed=seed,motion=motion,frame=t,weighted=int(w),range=r,angle=a,radial=vr,jbs=jbs,score=score,null=ns,range_error=par[0]-r,angle_error=par[1]-a,velocity_error=par[2]-vr,passive_power=p0,subtracted_power=p1,passive_doa=a0,subtracted_doa=a1,retained=power(e)/power(echo),echo_residual_ratio=power(e-rec)/max(power(e),1e-30),cov_before=cov_error(y),cov_after=cov_error(y-rec)))
  print('frontend cohort',base,motion,flush=True)
 return rows

def main():
 cal=cohort(466000,12,True);test=cohort(467000,18,False);rows=[]
 for w in (0,1):
  c=[r for r in cal if r['weighted']==w];threshold=np.quantile([r['null'] for r in c],.95,method='higher');off=[r for r in c if r['jbs']==0];pth=np.quantile([r['subtracted_power'] if r['score']>threshold else r['passive_power'] for r in off],.95,method='higher')
  for r in test:
   if r['weighted']!=w:continue
   r['detected']=int(r['score']>threshold);r['valid_range']=int(r['detected'] and abs(r['range_error'])<=5);r['false_alarm']=int(r['null']>threshold) if np.isfinite(r['null']) else np.nan;r['power_final']=r['subtracted_power'] if r['detected'] else r['passive_power'];r['doa_final']=r['subtracted_doa'] if r['detected'] else r['passive_doa'];r['cov_final']=r['cov_after'] if r['detected'] else r['cov_before'];r['activity']=int(r['power_final']>pth)
  for m in ['all']+MOTIONS:
   rr=[r for r in test if r['weighted']==w and (m=='all' or r['motion']==m)];d=[r for r in rr if r['detected']];active=[r for r in rr if r['jbs']>0];off=[r for r in rr if r['jbs']==0];mean=lambda group,k:np.mean([r[k] for r in group]);rmse=lambda group,k:np.sqrt(np.mean([r[k]**2 for r in group])) if group else np.nan
   rows.append(dict(weighted=w,motion=m,frames=len(rr),threshold=threshold,detect=mean(rr,'detected'),valid_range=mean(rr,'valid_range'),false_alarm=np.nanmean([r['false_alarm'] for r in rr]),range_rmse_detected=rmse(d,'range_error'),angle_rmse_detected=rmse(d,'angle_error'),velocity_rmse_detected=rmse(d,'velocity_error'),jnr_rmse_before=np.sqrt(np.mean([(max(0,r['passive_power'])-r['jbs'])**2 for r in rr])),jnr_rmse_after=np.sqrt(np.mean([(max(0,r['power_final'])-r['jbs'])**2 for r in rr])),cov_error_before=mean(rr,'cov_before'),cov_error_after=mean(rr,'cov_final'),echo_residual_ratio_detected_median=np.median([r['echo_residual_ratio'] for r in d]) if d else np.nan,activity_pd=mean(active,'activity'),activity_pfa=mean(off,'activity')))
 save('frontend_matching',rows);save('frontend_matching_frames',test);print(rows,flush=True)
if __name__=='__main__':main()
