"""Plot post-hoc diagnostic, without selecting or optimizing a strategy."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
s=pd.read_csv(p/'A02_dgp_signal_summary.csv').set_index('item').value
g=pd.read_csv(p/'A02_dgp_population_sharpe_grid.csv').pop_sharpe
z=pd.read_csv(p/'A02_frozen_selections_population_sharpe.csv')
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','text.color':'#173750'})
fig,axs=plt.subplots(1,2,figsize=(10,4.6));fig.subplots_adjust(left=.085,right=.97,top=.73,bottom=.20,wspace=.32)
fig.text(.085,.95,'INDEPENDENT AUDIT  /  EXPLORATORY DIAGNOSTIC',fontsize=9,color='#287e81',weight='bold')
fig.text(.085,.89,'Small differences in long-run strategy quality',fontsize=16,weight='bold')
fig.text(.085,.83,'Four 40,000-session paths; 444 grid points; fixed selections; hypothetical 5 bps costs',fontsize=9)
a,b=axs
a.hist(g,bins=32,color='#527baf',alpha=.8);a.axvline(s['fixed_20_60_65_population'],color='#287e81',ls='--',label='Fixed rule');a.axvline(s['passive100_population_sharpe'],color='#173750',ls=':',label='Passive');a.set(xlabel='Estimated long-run net Sharpe',ylabel='Grid points',title='A | Strategy family');a.legend(frameon=False,fontsize=8)
for m,c in [('bo','#287e81'),('random','#b66a56'),('sobol','#527baf')]:
 v=z[z.method==m];b.scatter(v.train,v.pop_sharpe,s=19,alpha=.72,color=c,label=m.upper() if m=='bo' else m.title())
b.set(xlabel='Selected in-sample Sharpe',ylabel='Estimated long-run net Sharpe',title='B | Frozen selections');b.legend(frameon=False,fontsize=8)
fig.text(.085,.055,f'Grid IQR: {g.quantile(.25):.3f}–{g.quantile(.75):.3f}. Fixed-rule 500-session Sharpe sampling SD: {s["sd_500d_sharpe_fixed_rule"]:.3f}. Finite simulations; no re-selection.',fontsize=8)
for ext in ['pdf','png','svg']:fig.savefig(p/f'signal_diagnostic.{ext}',dpi=180)
