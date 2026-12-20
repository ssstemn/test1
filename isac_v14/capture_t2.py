from scan import *
def configure(top,scale):
 ue,g,h,v=topology(top);k=len(g);r.UE=ue;r.G=g
 rng=np.random.default_rng(20261215);bits=2*rng.integers(0,2,size=(2,r.M,k,r.N))-1;symbols=(bits[0]+1j*bits[1])/np.sqrt(2);r.X=(v@symbols/np.sqrt(k)).astype('complex64');_,_,vh=np.linalg.svd(r.X,full_matrices=False);r.Q=vh[:,:k].conj().swapaxes(-1,-2);r.DF=r.M*(r.N-k);assert np.all(np.linalg.matrix_rank(r.X)==k)
 rr,a=r.geometry(np.array([70.,35.]));r.clutter=(.25*r.steering(a,r.NR)[:,None,None]*r.template(rr,a,0.)).astype('complex64');tx=np.einsum('at,mtn->amn',r.steering(r.ANGLES,r.NT).conj(),r.X);raw=(tx[:,None,:,:]*r.phase[None,:,None,:]).astype('complex64');r.templates=r.project(raw);r.norms=np.einsum('avmn,avmn->av',r.templates.conj(),r.templates).real
 orig=r.states
 def scaled(*args):
  for pos,rr,a,vr,jbs,rcs in orig(*args):yield pos,rr,a,vr,scale*jbs,rcs
 r.states=scaled
 print('configured',top,scale,'rank',k,'DF',r.DF,'mean total symbol power',np.mean(np.sum(abs(r.X)**2,axis=1)),flush=True)
if __name__=='__main__':
 configure('T2',4)
 for name,base,count,drift,cal in [('train',241000,36,0,False),('cal',466000,12,.35,True),('dev',246000,32,.35,False)]:
  path=O/('T2_'+name+'.npz')
  if not path.exists():np.savez_compressed(path,**r.capture(base,count,drift,cal))
