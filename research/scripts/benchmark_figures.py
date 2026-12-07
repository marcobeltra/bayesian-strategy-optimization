"""Editorial vector figures, traced to B02 results; independent 1D demonstration."""
from pathlib import Path
import numpy as np, pandas as pd, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from bayes_strategy.search import fit_gp,expected_improvement
from benchmark import branin
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'evidence/B02'; DEST=OUT/'figures'; DEST.mkdir(exist_ok=True)
NAVY='#173750'; TEAL='#287e81'; OCHRE='#b66a56'; BLUE='#527baf'; GREY='#647584'; PALETTE={'bo':TEAL,'random':OCHRE,'sobol':BLUE}; LABEL={'bo':'Bayesian','random':'Random','sobol':'Sobol'}
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','text.color':NAVY,'axes.labelcolor':NAVY,'xtick.color':GREY,'ytick.color':GREY,'axes.edgecolor':'#c3cdd5','figure.facecolor':'white','savefig.facecolor':'white','axes.titleweight':'bold','axes.titlelocation':'left'})
def save(fig,name):
    for ext in ['pdf','svg','png']: fig.savefig(DEST/f'{name}.{ext}',dpi=190,metadata={'Title':name} if ext=='pdf' else None)
    plt.close(fig)
def header(fig,kicker,title,sub):
    fig.text(.055,.965,kicker,fontsize=8,fontfamily='DejaVu Sans',weight='bold',color=TEAL)
    fig.text(.055,.91,title,fontsize=15,weight='bold'); fig.text(.055,.868,sub,fontsize=8.5,color=GREY)
def foot(fig,s): fig.text(.055,.025,s,fontsize=7.6,color=GREY)
ev=pd.read_csv(OUT/'evaluations.csv'); runs=pd.read_csv(OUT/'runs.csv')
# Predeclared seed 21001; contour shows actual positive Branin value (minimize).
fig,axs=plt.subplots(1,3,figsize=(8,4.35),sharex=True,sharey=True); fig.subplots_adjust(left=.085,right=.97,bottom=.30,top=.76,wspace=.10)
header(fig,'CONTROLLED BENCHMARK  /  SEARCH GEOMETRY','How each method explores the same domain','Branin function · seed 21001 · 16 common observations + 32 method-specific evaluations')
x=np.linspace(-5,10,250); y=np.linspace(0,15,250); xx,yy=np.meshgrid(x,y); zz=branin((xx,yy)); levels=[.398,1,3,6,12,24,48,96,192,320]
for ax,m in zip(axs,PALETTE):
    ax.contourf(xx,yy,zz,levels=levels,cmap='Blues',alpha=.65,extend='max'); ax.contour(xx,yy,zz,levels=levels[1:-1],colors='white',linewidths=.55,alpha=.8)
    v=ev[(ev.seed==21001)&(ev.method==m)]; a=v.iloc[:16]; b=v.iloc[16:]; best=v.loc[v.objective.idxmax()]
    ax.scatter(a.x,a.y,s=17,facecolors='white',edgecolors=GREY,lw=.8,zorder=3); ax.scatter(b.x,b.y,s=19,c=PALETTE[m],edgecolors='white',linewidths=.35,zorder=4)
    ax.scatter([-np.pi,np.pi,3*np.pi],[12.275,2.275,2.475],marker='+',s=75,color=NAVY,lw=1.5,zorder=6); ax.scatter(best.x,best.y,marker='o',s=85,facecolors='none',edgecolors=PALETTE[m],lw=1.5,zorder=7)
    ax.set_title(LABEL[m],fontsize=10); ax.set(xlabel='$x_1$',xticks=[-5,0,5,10],yticks=[0,5,10,15],xlim=(-5,10),ylim=(0,15)); ax.text(.03,.97,f'Final regret: {v.regret.iloc[-1]:.3g}',transform=ax.transAxes,va='top',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',alpha=.88,pad=2))
axs[0].set_ylabel('$x_2$'); fig.legend(handles=[Line2D([],[],marker='o',mfc='white',mec=GREY,ls='',label='Common design'),Line2D([],[],marker='o',mfc=TEAL,mec='white',ls='',label='New evaluations (method color)'),Line2D([],[],marker='+',color=NAVY,ls='',label='Global minima'),Line2D([],[],marker='o',mfc='none',mec=TEAL,ls='',label='Best observed')],loc='lower center',bbox_to_anchor=(.5,.075),ncol=2,frameon=False,fontsize=8)
foot(fig,'Shading: lower Branin values are lighter. Optimizer maximizes negative Branin; minima are analytic.'); save(fig,'branin_search_geometry')
# All-run convergence plus paired final values, no selected seeds.
fig,axs=plt.subplots(1,2,figsize=(8,4.65),gridspec_kw={'width_ratios':[1.45,1]}); fig.subplots_adjust(left=.11,right=.96,bottom=.19,top=.76,wspace=.33)
header(fig,'CONTROLLED BENCHMARK  /  EQUAL BUDGETS','Search efficiency, not financial predictability','10 paired runs · descriptive median and interquartile range · all final regrets shown')
ax=axs[0]
for m in PALETTE:
    v=ev[ev.method==m].pivot(index='evaluation',columns='seed',values='regret'); q=v.quantile([.25,.5,.75],axis=1); ax.fill_between(v.index,q.loc[.25],q.loc[.75],color=PALETTE[m],alpha=.14); ax.plot(v.index,q.loc[.5],color=PALETTE[m],lw=1.8,label=LABEL[m])
ax.axvline(16,color=GREY,ls='--',lw=.8); ax.text(16.6,.97,'Common design ends',transform=ax.get_xaxis_transform(),fontsize=7,va='top'); ax.set(yscale='log',xlabel='Objective evaluations',ylabel='Best-so-far regret',xlim=(1,48),xticks=[1,16,24,32,40,48]); ax.set_title('A  |  Convergence',fontsize=10); ax.grid(axis='y',alpha=.18); ax.legend(frameon=False,fontsize=8,loc='lower left')
ax=axs[1]; piv=runs.pivot(index='seed',columns='method',values='final_regret'); methods=list(PALETTE)
for _,row in piv.iterrows(): ax.plot(range(3),[row[m] for m in methods],color='#a6b3be',alpha=.65,lw=.8,zorder=1)
for i,m in enumerate(methods): ax.scatter(np.full(len(piv),i),piv[m],s=23,c=PALETTE[m],edgecolor='white',linewidth=.4,zorder=3); ax.plot([i-.17,i+.17],[piv[m].median()]*2,color=NAVY,lw=2.2,zorder=4)
ax.set(yscale='log',xticks=range(3),xticklabels=['Bayesian','Random','Sobol'],xlim=(-.28,2.28),ylabel='Final regret'); ax.tick_params(axis='x',labelsize=8); ax.set_title('B  |  Paired outcomes',fontsize=10); ax.grid(axis='y',alpha=.18)
foot(fig,'Regret = best observed Branin − 0.3978873577. Bands are descriptive, not confidence intervals.'); save(fig,'branin_convergence')
# Independent pedagogical 1D example: fixed initial points, deterministic EI grid, no benchmark claims.
def f(x): return np.sin(2*np.pi*x)+.45*np.cos(5*np.pi*x)+.3*x
u=np.linspace(0,1,501); x0=np.array([.05,.30,.57,.88]); y0=f(x0); gp0=fit_gp(x0[:,None],y0,42001); mu0,s0=gp0.predict(u[:,None],return_std=True); ei0=expected_improvement(mu0,s0,y0.max()); idx=int(np.argmax(ei0)); xn=u[idx]; x1=np.r_[x0,xn]; y1=f(x1); gp1=fit_gp(x1[:,None],y1,42002); mu1,s1=gp1.predict(u[:,None],return_std=True); ei1=expected_improvement(mu1,s1,y1.max()); nn=int(np.argmax(ei1))
pd.DataFrame({'x':u,'true_function':f(u),'mu_before':mu0,'sd_before':s0,'ei_before':ei0,'mu_after':mu1,'sd_after':s1,'ei_after':ei1}).to_csv(OUT/'gp_ei_illustration.csv',index=False)
(OUT/'gp_ei_illustration.json').write_text(json.dumps({'function':'sin(2*pi*x)+0.45*cos(5*pi*x)+0.3*x','initial_x':x0.tolist(),'initial_y':y0.tolist(),'next_x':float(xn),'next_y':float(f(xn)),'following_proposal':float(u[nn]),'gp_seeds':[42001,42002],'kernel_before':str(gp0.kernel_),'kernel_after':str(gp1.kernel_),'grid_n':501,'xi':.01},indent=2))
fig,axs=plt.subplots(2,2,figsize=(8,5.4),sharex=True,sharey='row',gridspec_kw={'height_ratios':[2,1]}); fig.subplots_adjust(left=.09,right=.96,bottom=.22,top=.79,wspace=.19,hspace=.22)
header(fig,'METHOD  /  GAUSSIAN PROCESS & EXPECTED IMPROVEMENT','One observation changes the next decision','Independent one-dimensional illustration · fixed domain · Matérn 5/2 GP · maximization')
for i,(xobs,yobs,mu,s,ei,nextx) in enumerate([(x0,y0,mu0,s0,ei0,xn),(x1,y1,mu1,s1,ei1,u[nn])]):
    a,b=axs[:,i]; a.fill_between(u,mu-1.96*s,mu+1.96*s,color=TEAL,alpha=.15); a.plot(u,f(u),color=GREY,ls='--',lw=1); a.plot(u,mu,color=TEAL,lw=1.7); a.scatter(xobs,yobs,c=NAVY,s=25,zorder=5); a.axvline(nextx,color=OCHRE,ls=':',lw=1.2); b.plot(u,ei,color=OCHRE,lw=1.5); b.fill_between(u,0,ei,color=OCHRE,alpha=.12); b.axvline(nextx,color=OCHRE,ls=':',lw=1.2); b.scatter(nextx,ei[np.argmin(abs(u-nextx))],color=OCHRE,s=25); b.set(xlabel='Normalized input',ylim=(0,None)); a.set_title(['A  |  Before evaluation','B  |  After evaluation'][i],fontsize=10); a.grid(alpha=.12); b.grid(alpha=.12)
axs[0,0].set_ylabel('Objective value'); axs[1,0].set_ylabel('Expected improvement'); fig.legend(handles=[Line2D([],[],color=GREY,ls='--',label='True function'),Line2D([],[],color=TEAL,label='GP mean'),Line2D([],[],marker='o',color=NAVY,ls='',label='Observations'),Line2D([],[],color=OCHRE,ls=':',label='Next EI proposal')],loc='lower center',bbox_to_anchor=(.5,.055),ncol=4,frameon=False,fontsize=8)
foot(fig,'Band: pointwise latent GP mean ± 1.96 posterior SD, conditional on fitted model; not a financial interval.'); save(fig,'gp_ei_illustration')
