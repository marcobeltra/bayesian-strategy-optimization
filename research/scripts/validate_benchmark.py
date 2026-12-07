"""Independent checks of the B02 result files and numerical conventions."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.stats import qmc
from bayes_strategy.domain import BRANIN
ROOT=Path(__file__).resolve().parents[1]; out=ROOT/'evidence/B02'; protocol=ROOT/'protocols/B02_predeclared.json'; cfg=json.loads(protocol.read_text())
runs=pd.read_csv(out/'runs.csv'); ev=pd.read_csv(out/'evaluations.csv'); meta=json.loads((out/'run_metadata.json').read_text())
assert meta['protocol_sha256']==hashlib.sha256(protocol.read_bytes()).hexdigest()
assert len(runs)==30 and len(ev)==1440
assert set(zip(runs.seed,runs.method))=={(s,m) for s in cfg['search_seeds'] for m in cfg['methods']}
assert (runs[['attempted','successful','unique']]==48).all().all() and (runs.failed==0).all()
assert ev.status.eq('ok').all() and np.isfinite(ev[['x','y','objective','regret']]).all().all()
assert ev.x.between(-5,10).all() and ev.y.between(0,15).all()
# Independently express the conventional Branin function using its squared residual.
opt=5/(4*np.pi); val=-(ev.y-(5.1/(4*np.pi**2)*ev.x**2-5/np.pi*ev.x+6))**2-10*(1-1/(8*np.pi))*np.cos(ev.x)-10
np.testing.assert_allclose(ev.objective,val,atol=1e-10,rtol=0)
assert (ev.regret>=-1e-12).all()
for seed in cfg['search_seeds']:
    group=ev[ev.seed==seed]; prefixes=[]
    # reconstruct the actual unmodified Sobol sequence independently
    ss=np.random.SeedSequence(seed).spawn(3)[0]; u=qmc.Sobol(2,scramble=True,rng=np.random.default_rng(ss)).random_base2(6)[:48]; pts=np.round(BRANIN.lower+u*(BRANIN.upper-BRANIN.lower),12)
    for method in cfg['methods']:
        v=group[group.method==method].sort_values('evaluation'); assert list(v.evaluation)==list(range(1,49)); assert not v.duplicated(['x','y']).any(); assert (v.regret.diff().dropna()<=1e-12).all()
        np.testing.assert_allclose(v.regret,-opt-v.objective.cummax(),rtol=0,atol=1e-10)
        prefixes.append(v[['x','y','objective']].iloc[:16].to_numpy()); assert v.stage.iloc[:16].eq('initial').all()
        if method=='sobol': np.testing.assert_allclose(v[['x','y']],pts,rtol=0,atol=2e-12)
        row=runs[(runs.seed==seed)&(runs.method==method)].iloc[0]; np.testing.assert_allclose(row.final_regret,v.regret.iloc[-1],rtol=0,atol=1e-12)
        ledger=json.loads((out/f'ledger_{seed}_{method}.json').read_text()); assert len(ledger['rows'])==48 and len(ledger['warnings'])==row.warning_count
        np.testing.assert_allclose(v.objective,[x['value'] for x in ledger['rows']],rtol=0,atol=1e-10)
    for p in prefixes[1:]: np.testing.assert_array_equal(prefixes[0],p)
print('PASS: protocol hash, complete paired design, 1440 successful unique-per-run calls, objective recomputation, regret, exact common prefixes, Sobol sequence, ledger reconciliation.')
summary=[]
for m,v in runs.groupby('method',sort=False):
    row=dict(method=m,n=len(v),median_regret=v.final_regret.median(),q25=v.final_regret.quantile(.25),q75=v.final_regret.quantile(.75),min_regret=v.final_regret.min(),max_regret=v.final_regret.max(),median_wall_s=v.elapsed_seconds.median(),median_model_s=v.model_seconds.median(),median_acquisition_s=v.acquisition_seconds.median(),median_objective_s=v.objective_seconds.median(),warnings=int(v.warning_count.sum()),fallbacks=int(v.fallback.sum()),local_failures=int(v.local_failures.sum()),at_regret_001=int((v.final_regret<=.01).sum()))
    summary.append(row)
pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
piv=runs.pivot(index='seed',columns='method',values='final_regret'); piv['bo_minus_random']=piv.bo-piv.random; piv['bo_minus_sobol']=piv.bo-piv.sobol; piv.to_csv(out/'paired.csv')
print(pd.DataFrame(summary).to_string(index=False)); print('BO wins random:',(piv.bo_minus_random<0).sum(),'BO wins Sobol:',(piv.bo_minus_sobol<0).sum())
