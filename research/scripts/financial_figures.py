"""Vector figures from frozen B03 outputs; example seed fixed before results."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bayes_strategy.synthetic import generate_stationary
from bayes_strategy.strategy import Market
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'evidence/B03R'; DEST=OUT/'figures'; DEST.mkdir(exist_ok=True)
N='#173750'; T='#287e81'; O='#b66a56'; B='#527baf'; G='#647584'; P={'bo':T,'random':O,'sobol':B,'fixed':'#8c7798','equal_weight':N,'cash':'#a0a9af'}; L={'bo':'Bayesian','random':'Random','sobol':'Sobol','fixed':'Fixed trend','equal_weight':'Equal weight','cash':'Cash'}
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','text.color':N,'axes.labelcolor':N,'xtick.color':G,'ytick.color':G,'axes.edgecolor':'#c3cdd5','figure.facecolor':'white','savefig.facecolor':'white','axes.titleweight':'bold','axes.titlelocation':'left'})
def header(fig,kicker,title,sub):
    fig.text(.055,.965,kicker,fontsize=8,fontfamily='DejaVu Sans',weight='bold',color=T); fig.text(.055,.91,title,fontsize=15,weight='bold'); fig.text(.055,.868,sub,fontsize=8.5,color=G)
def save(fig,name,foot):
    fig.text(.055,.025,foot,fontsize=7.6,color=G)
    for ext in ['pdf','svg','png']: fig.savefig(DEST/f'{name}.{ext}',dpi=190,metadata={'Title':name} if ext=='pdf' else None)
    plt.close(fig)
e=pd.read_csv(OUT/'evaluations.csv'); m=pd.read_csv(OUT/'metrics.csv'); d=pd.read_csv(OUT/'daily.csv.gz'); p=pd.read_csv(OUT/'paired.csv'); gen=pd.read_csv(OUT/'generalization.csv'); main=m[m.scenario=='stationary_regime']; seed=42001
frames=generate_stationary(seed,1500); market=Market(frames)
# Market process and chronological separation.
fig,ax=plt.subplots(figsize=(8,4.2)); fig.subplots_adjust(left=.10,right=.96,bottom=.25,top=.76); header(fig,'FINANCIAL DESIGN  /  SYNTHETIC SCENARIOS','Same law; realized regimes differ','Predeclared example · market seed 42001 · four correlated synthetic assets')
ax.axvspan(0,100,color='#f3e8cc',alpha=.8); ax.axvspan(1000,1499,color=T,alpha=.09)
for i,(a,f) in enumerate(frames.items()): ax.plot(np.arange(len(f)),100*f.Close/f.Close.iloc[0],lw=1.15,label=a,color=[N,T,O,B][i]);
reg=frames['Asset A'].Regime.to_numpy()
for a,b in zip(np.r_[0,np.flatnonzero(reg[1:]!=reg[:-1])+1],np.r_[np.flatnonzero(reg[1:]!=reg[:-1])+1,len(reg)]):
    if reg[a] in ('stress','expansion','sideways'): ax.axvspan(a,b,color={'stress':O,'expansion':B,'sideways':'#aaaab0'}[reg[a]],alpha=.10)
ax.axvline(1000,color=G,ls='--',lw=1); ax.text(105,.98,'Training',transform=ax.get_xaxis_transform(),va='top',fontsize=8); ax.text(1008,.98,'Holdout',transform=ax.get_xaxis_transform(),va='top',fontsize=8); ax.set(xlabel='Synthetic business-day index',ylabel='Rebased closing price',xlim=(0,1499)); fig.legend(*ax.get_legend_handles_labels(),frameon=False,ncol=4,loc='lower center',bbox_to_anchor=(.5,.075),fontsize=8); ax.grid(axis='y',alpha=.15); save(fig,'financial_design','Shaded regimes: orange = stress; blue = expansion. Cream = warm-up; gray = sideways; holdout begins at index 1000.')
# Training convergence and all paired holdout deltas.
fig,axs=plt.subplots(1,2,figsize=(8,4.55)); fig.subplots_adjust(left=.10,right=.96,bottom=.18,top=.76,wspace=.31); header(fig,'FINANCIAL RESULTS  /  OPTIMIZATION','Search quality and future performance are different','Ten stationary-regime paths · same initial observations and 48 calls per method')
for method in ['bo','random','sobol']:
    v=e[(e.scenario=='stationary_regime')&(e.method==method)].pivot(index='evaluation',columns='seed',values='best_so_far'); q=v.quantile([.25,.5,.75],axis=1); axs[0].fill_between(v.index,q.loc[.25],q.loc[.75],color=P[method],alpha=.14); axs[0].plot(v.index,q.loc[.5],color=P[method],label=L[method],lw=1.7)
axs[0].axvline(16,color=G,ls='--',lw=.8); axs[0].set(xlabel='Objective evaluations',ylabel='Best training Sharpe',xticks=[1,16,24,32,40,48]); axs[0].set_title('A  |  Training convergence',fontsize=10); axs[0].legend(frameon=False,fontsize=8)
for i,method in enumerate(['random','sobol']):
    v=p[(p.scenario=='stationary_regime')&(p.comparator==method)]; axs[1].scatter(v.train_delta,v.holdout_delta,color=P[method],s=33,alpha=.8,label='BO − '+L[method],marker=['o','s'][i],edgecolor='white',lw=.35)
axs[1].axhline(0,color=G,lw=.8); axs[1].axvline(0,color=G,lw=.8); axs[1].set(xlabel='Training Sharpe difference',ylabel='Holdout Sharpe difference'); axs[1].set_title('B  |  Paired differences',fontsize=10); axs[1].legend(frameon=False,fontsize=8)
for ax in axs: ax.grid(alpha=.12)
save(fig,'financial_convergence','Bands: descriptive interquartile ranges. Each point compares methods on one identical market path.')
# Generalization: all trajectories, fixed same y axis.
fig,axs=plt.subplots(1,3,figsize=(8,4.6),sharey=True); fig.subplots_adjust(left=.09,right=.96,bottom=.15,top=.76,wspace=.13); header(fig,'FINANCIAL RESULTS  /  GENERALIZATION','Training winners need not be future winners','All ten independent regime and innovation paths · selected parameters frozen before holdout scoring')
for ax,method in zip(axs,['bo','random','sobol']):
    v=gen[(gen.scenario=='stationary_regime')&(gen.method==method)];
    for row in v.itertuples(): ax.plot([0,1],[row.train,row.holdout],color=P[method],alpha=.50,lw=1,marker='o',ms=3)
    ax.plot([0,1],[v.train.median(),v.holdout.median()],color=N,lw=2.3,marker='D',ms=5); ax.axhline(0,color=G,lw=.7,ls='--'); ax.set(xticks=[0,1],xticklabels=['Train','Holdout'],xlim=(-.2,1.2)); ax.set_title(L[method],fontsize=10); ax.grid(axis='y',alpha=.12)
axs[0].set_ylabel('Annualized net Sharpe'); save(fig,'financial_generalization','Dark line joins marginal medians, not a single path. Thin lines show every paired realization.')
# Example equity/drawdown curves.
fig,axs=plt.subplots(2,1,figsize=(8,5.5),sharex=True); fig.subplots_adjust(left=.10,right=.96,bottom=.22,top=.77,hspace=.22); header(fig,'FINANCIAL RESULTS  /  PORTFOLIO PATH','What the selected strategies actually experienced','Predeclared seed 42001 · holdout only · 5 bps on one-way turnover')
for method in P:
    v=d[(d.seed==seed)&(d.method==method)&(d.window=='holdout')]; w=np.r_[1,np.cumprod(1+v.net.to_numpy())]; x=np.arange(len(w)); axs[0].plot(x,w,color=P[method],lw=1.35,label=L[method]); axs[1].plot(x,100*(w/np.maximum.accumulate(w)-1),color=P[method],lw=1.2)
axs[0].set_ylabel('Net wealth (initial = 1)'); axs[1].set(xlabel='Holdout business days',ylabel='Drawdown (%)'); fig.legend(*axs[0].get_legend_handles_labels(),frameon=False,fontsize=8,ncol=3,loc='lower center',bbox_to_anchor=(.5,.075));
for ax in axs: ax.grid(axis='y',alpha=.15)
save(fig,'financial_equity','Fixed example: Random and Sobol curves coincide; aggregate evidence appears separately.')
# Cost sensitivity and exposures: all main paths, no retuning.
s=pd.read_csv(OUT/'cost_summary.csv'); s=s[s.scenario=='stationary_regime']; fig,axs=plt.subplots(1,2,figsize=(8,4.4)); fig.subplots_adjust(left=.10,right=.96,bottom=.26,top=.75,wspace=.34); header(fig,'FINANCIAL RESULTS  /  ROBUSTNESS','Execution costs and capital exposure','Ten stationary-regime paths · frozen strategy parameters across cost assumptions')
for method in P:
    v=s[s.method==method]; axs[0].plot(v.cost_bps,v.sharpe,marker='o',ms=4,color=P[method],label=L[method]);
    v=main[(main.method==method)&(main.window=='holdout')]; i=list(P).index(method); axs[1].scatter(v.exposure*100,np.full(len(v),i),s=19,color=P[method],alpha=.7); axs[1].plot([v.exposure.median()*100]*2,[i-.2,i+.2],color=N,lw=2)
axs[0].set(xlabel='Cost per one-way traded notional (bps)',ylabel='Median holdout Sharpe',xticks=[0,5,10]); fig.legend(*axs[0].get_legend_handles_labels(),frameon=False,fontsize=8,ncol=3,loc='lower center',bbox_to_anchor=(.5,.075)); axs[1].set(yticks=range(6),yticklabels=[L[k] for k in P],xlabel='Mean target exposure (%)',xlim=(-3,103)); axs[1].invert_yaxis(); axs[1].tick_params(axis='y',labelsize=8); axs[0].grid(alpha=.12); axs[1].grid(axis='x',alpha=.12); save(fig,'financial_robustness','Cost scenarios are descriptive, not retuned. Exposure is average fraction of capital targeted at each open.')
# Deterministic mechanics example: first 160 training days, first asset, fixed trend rule.
# This is a strategy explanation, not a selection or extra optimization experiment.
fixed=(20,60,65); start,stop=100,260; f=frames['Asset A']; v=market.run(fixed,100,1000,5); idx=np.arange(start,stop); held=v.positions['Asset A'].iloc[:stop-start].to_numpy().astype(int); prev=np.r_[0,held[:-1]]; enter=idx[(held==1)&(prev==0)]; exit_=idx[(held==0)&(prev==1)]
fig,axs=plt.subplots(3,1,figsize=(8,5.8),sharex=True,gridspec_kw={'height_ratios':[2.2,1.2,.65]}); fig.subplots_adjust(left=.10,right=.96,bottom=.18,top=.79,hspace=.18); header(fig,'FINANCIAL METHOD  /  SIGNAL MECHANICS','A close signal becomes a next-open position','Fixed trend rule (20, 60, 65) · Asset A · seed 42001 · first 160 training days')
a,b,c=axs; a.plot(idx,f.Close.iloc[start:stop],color=N,lw=1.2,label='Close'); a.plot(idx,market.sma[20][start:stop,0],color=T,lw=1.2,label='Fast SMA'); a.plot(idx,market.sma[60][start:stop,0],color=B,lw=1.2,label='Slow SMA'); a.scatter(enter,f.Open.iloc[enter],marker='^',s=42,color=T,label='Entry at open',zorder=4); a.scatter(exit_,f.Open.iloc[exit_],marker='v',s=42,color=O,label='Exit at open',zorder=4); a.set_ylabel('Synthetic price'); a.legend(frameon=False,fontsize=7.6,ncol=3,loc='best'); b.plot(idx,market.rsi[start:stop,0],color=N,lw=1.1); b.axhline(65,color=O,ls='--',lw=1,label='Entry RSI threshold'); b.set(ylabel='RSI (14)',ylim=(0,100)); b.legend(frameon=False,fontsize=7.5); c.step(idx,held*.25,where='post',color=T,lw=1.2); c.fill_between(idx,0,held*.25,step='post',color=T,alpha=.16); c.set(xlabel='Synthetic business-day index',ylabel='Target',yticks=[0,.25],yticklabels=['0%','25%'],ylim=(-.02,.29));
for ax in axs: ax.grid(axis='y',alpha=.14)
save(fig,'financial_mechanics','Signals use previous close only. Markers are executed open prices; target is one quarter of portfolio NAV.')
