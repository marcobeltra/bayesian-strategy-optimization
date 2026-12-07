"""All predeclared groups, no outcome-based example selection."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
O=Path(__file__).resolve().parents[1]/'evidence/B03S'; F=O/'figures';F.mkdir(exist_ok=True)
G=pd.read_csv(O/'group_metrics.csv'); P=pd.read_csv(O/'paired.csv'); E=pd.read_csv(O/'evaluations.csv'); arms=['single900','multi900','multi1800']; labels=['1 × 900','3 × 900','3 × 1,800']; methods=['bo','random','sobol']; names={'bo':'Bayesian','random':'Random','sobol':'Sobol'}; navy='#173750';teal='#287e81';gray='#647584';colors={'bo':teal,'random':'#b66a56','sobol':'#527baf'}
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','text.color':navy,'axes.labelcolor':navy,'xtick.color':gray,'ytick.color':gray,'axes.edgecolor':'#c3cdd5','figure.facecolor':'white','savefig.facecolor':'white','axes.titleweight':'bold','axes.titlelocation':'left'})
def header(fig,kicker,title,sub):
    fig.text(.07,.96,kicker,fontsize=8,fontfamily='DejaVu Sans',weight='bold',color=teal);fig.text(.07,.91,title,fontsize=14,weight='bold');fig.text(.07,.865,sub,fontsize=8.5,color=gray)
def save(fig,name,foot):
    fig.text(.07,.028,foot,fontsize=7.6,color=gray)
    for ext in ['pdf','svg','png']:fig.savefig(F/f'{name}.{ext}',dpi=180)
    plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(10,4.7),sharey=True);fig.subplots_adjust(left=.085,right=.97,bottom=.22,top=.76,wspace=.10);header(fig,'ROBUST STRATEGY SELECTION  /  HOLDOUT','More training data did not guarantee better generalization','Ten independent groups; each observation is the mean Sharpe across three common 500-day holdouts')
for ax,arm,label in zip(axs,arms,labels):
    for i,method in enumerate(methods):
        x=G[(G.arm==arm)&(G.method==method)].sort_values('group').sharpe.to_numpy();ax.scatter(i+np.linspace(-.13,.13,len(x)),x,color=colors[method],alpha=.68,s=22,edgecolors='white',linewidth=.3);ax.plot([i-.22,i+.22],[np.median(x)]*2,color=navy,lw=2.3)
    for method,ls in [('fixed','--'),('equal_weight',':')]:
        v=G[(G.arm=='benchmark')&(G.method==method)].sharpe.median();ax.axhline(v,color=gray,ls=ls,lw=1.2,label='Fixed trend median' if method=='fixed' else 'Equal-weight median')
    ax.axhline(0,color='#b5bec4',lw=.8);ax.set(xticks=range(3),xticklabels=['BO','Random','Sobol']);ax.set_title(label,fontsize=11);ax.grid(axis='y',alpha=.14)
axs[0].set_ylabel('Group-average annualized net Sharpe');fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.09),ncol=2,frameon=False,fontsize=8);save(fig,'robust_holdout','Dark bars: medians across groups. Fixed and equal-weight benchmarks are identical for all arms.')
fig,axs=plt.subplots(2,2,figsize=(10,7.4));fig.subplots_adjust(left=.18,right=.97,bottom=.12,top=.81,wspace=.50,hspace=.48);header(fig,'ROBUST STRATEGY SELECTION  /  PAIRED EFFECTS','The same holdouts permit direct comparisons','All ten group differences per comparison; positive values favor the first-named design or method')
ax=axs[0,0]; comps=[('multi900','single900','3 × 900 − 1 × 900'),('multi1800','multi900','3 × 1,800 − 3 × 900'),('multi1800','single900','3 × 1,800 − 1 × 900')]
for i,(a,b,label) in enumerate(comps):
    v=P[(P.comparison=='training_design')&(P.arm==a)&(P.comparator==b)&(P.method=='bo')].sort_values('group').delta.to_numpy();ax.scatter(v,i+np.linspace(-.14,.14,len(v)),color=teal,s=26,alpha=.72);ax.plot([np.median(v)]*2,[i-.24,i+.24],color=navy,lw=2.2)
ax.set(yticks=range(3),yticklabels=[x[2] for x in comps],xlabel='Paired OOS Sharpe difference');ax.invert_yaxis();ax.set_title('A | BO training design',fontsize=10)
for ax,arm,label,letter in zip(axs.flat[1:],arms,labels,'BCD'):
    for i,b in enumerate(['random','sobol','fixed','equal_weight']):
        v=P[(P.comparison=='optimizer')&(P.arm==arm)&(P.comparator==b)].sort_values('group').delta.to_numpy();ax.scatter(v,i+np.linspace(-.14,.14,len(v)),color=colors.get(b,gray),s=26,alpha=.72);ax.plot([np.median(v)]*2,[i-.24,i+.24],color=navy,lw=2.2)
    ax.set(yticks=range(4),yticklabels=['BO − Random','BO − Sobol','BO − Fixed','BO − Equal W.'],xlabel='Paired OOS Sharpe difference');ax.invert_yaxis();ax.set_title(f'{letter} | {label}',fontsize=10)
limits=[ax.get_xlim() for ax in axs.flat]
for ax in axs.flat:
    ax.set_xlim(min(x[0] for x in limits),max(x[1] for x in limits));ax.axvline(0,color=gray,lw=1,ls='--');ax.grid(axis='x',alpha=.12);ax.tick_params(axis='y',labelsize=8)
save(fig,'robust_paired','Dark bars: medians of paired differences (not differences of marginal medians). Descriptive, not causal inference.')
