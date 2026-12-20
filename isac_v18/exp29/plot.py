"""Plot summary diagnostics (not blind-test claims)."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
O=Path(__file__).parent/'results'
fig,ax=plt.subplots(1,3,figsize=(15,4.7),constrained_layout=True)
a=pd.read_csv(O/'independent_dev/a_summary.csv');a=a[a.group=='all'].set_index('method').loc[['D0','D1','D2','D3_s20','D4_old','D4_rank1','D4_scalar']]
x=np.arange(len(a));ax[0].bar(x-.18,a.valid*100,.36,label='Valid range');ax[0].bar(x+.18,a.pfa*100,.36,label='PFA');ax[0].set_xticks(x,a.index,rotation=45,ha='right');ax[0].set_ylabel('% of frames');ax[0].set_title('A: independent development (960 frames)');ax[0].legend()
b=pd.read_csv(O/'b_physics_summary.csv');b=b[b.group=='all'].set_index('config').loc[['P','P_f','P_T_equal_energy','P_T_equal_power']];x=np.arange(len(b));ax[1].bar(x-.18,b.valid*100,.36);ax[1].bar(x+.18,b.pfa*100,.36);ax[1].set_xticks(x,['P','30 GHz','Long / equal E','Long / equal P'],rotation=35,ha='right');ax[1].axhline(70,color='gray',ls='--',lw=1);ax[1].set_title('B: ideal direction, historical development')
c=pd.read_csv(O/'c_information_rates.csv');c=c[(c.top=='T2')&(c.method=='WMMSE')].set_index('info').loc[['actual','G','R','C_learn','U_current','C','F']];x=np.arange(len(c));ax[2].errorbar(x,c.delta_B,yerr=[c.delta_B-c.lo,c.hi-c.delta_B],fmt='o',capsize=3);ax[2].axhline(0,color='gray',lw=1);ax[2].axhline(.05,color='gray',ls='--',lw=1);ax[2].set_xticks(x,c.index,rotation=45,ha='right');ax[2].set_ylabel('Rate difference (bit/s/Hz)');ax[2].set_title('C1: T2 WMMSE vs strong passive')
fig.savefig(O/'exp29_summary.png',dpi=180)
