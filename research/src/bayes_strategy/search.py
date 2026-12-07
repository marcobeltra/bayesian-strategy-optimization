"""Equal-budget maximization with canonical evaluation ledger and GP/EI.

Candidate rejections never call the objective. A failed objective aborts the run.
Continuous domains use EI multistart refinement; mixed strategy domains score the
actual rounded feasible pool directly, avoiding differentiation through rounding.
"""
from dataclasses import dataclass, field
from time import perf_counter
import warnings
import numpy as np
from scipy.stats import norm, qmc
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern


def expected_improvement(mu, sigma, best, xi=0.01):
    mu,sigma = np.broadcast_arrays(np.asarray(mu,float),np.asarray(sigma,float))
    if not np.isfinite(mu).all() or not np.isfinite(sigma).all() or np.any(sigma<0) or not np.isfinite(best) or not np.isfinite(xi) or xi<0:
        raise ValueError('Invalid EI inputs')
    gain = mu-best-xi
    z = np.divide(gain,sigma,out=np.zeros_like(gain),where=sigma>0)
    return np.maximum(0,np.where(sigma>0,gain*norm.cdf(z)+sigma*norm.pdf(z),np.maximum(gain,0)))

@dataclass
class Ledger:
    rows: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    models: list = field(default_factory=list)
    proposals: int = 0
    invalid: int = 0
    duplicates: int = 0
    pool_duplicates: int = 0
    fallback: int = 0
    local_failures: int = 0
    model_seconds: float = 0.
    acquisition_seconds: float = 0.
    elapsed_seconds: float = 0.
    seen: set = field(default_factory=set,repr=False)

    @property
    def successful(self): return [r for r in self.rows if r['status']=='ok']
    @property
    def best(self): return max(self.successful,key=lambda r:r['value'])
    def summary(self):
        return dict(proposals=self.proposals,invalid=self.invalid,duplicates=self.duplicates,pool_duplicates=self.pool_duplicates,
                    attempted=len(self.rows),unique=len(self.seen),successful=len(self.successful),failed=len(self.rows)-len(self.successful),
                    fallback=self.fallback,local_failures=self.local_failures,model_seconds=self.model_seconds,acquisition_seconds=self.acquisition_seconds,
                    objective_seconds=sum(r['seconds'] for r in self.rows),elapsed_seconds=self.elapsed_seconds)

class SearchFailure(RuntimeError):
    def __init__(self,message,ledger):
        super().__init__(message); self.ledger=ledger


def fit_gp(x,y,seed,ledger=None):
    x,y=np.asarray(x,float),np.asarray(y,float)
    gp=GaussianProcessRegressor(kernel=ConstantKernel(1.,(1e-3,1e3))*Matern(np.ones(x.shape[1]),(0.03,20.),nu=2.5),
                               normalize_y=True,alpha=1e-6,n_restarts_optimizer=1,random_state=int(seed))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        gp.fit(x,y)
    if ledger is not None:
        ledger.warnings.extend(dict(stage='gp',evaluation=len(ledger.rows),category=w.category.__name__,message=str(w.message)) for w in caught)
    else:
        for w in caught: warnings.warn(str(w.message),w.category,stacklevel=2)
    return gp


def search(objective,domain,method,seed,budget=48,n_initial=16,pool_size=512):
    """Independent replay of common initial Sobol observations per method.
    Failure is fatal and exposes ledger. Rejected proposals are separately counted.
    """
    if method not in ('bo','random','sobol') or not isinstance(n_initial,int) or n_initial<2 or n_initial&(n_initial-1) or not isinstance(budget,int) or budget<n_initial or not isinstance(pool_size,int) or pool_size<8:
        raise ValueError('Invalid search configuration')
    ss=np.random.SeedSequence(seed); sobol_ss,rand_ss,gp_ss=ss.spawn(3)
    rng=np.random.default_rng(rand_ss); gp_rng=np.random.default_rng(gp_ss)
    sobol=qmc.Sobol(domain.dim,scramble=True,rng=np.random.default_rng(sobol_ss))
    ledger=Ledger(); start=perf_counter()
    # Draw power-of-two blocks; continuation consumes the same unmodified sequence.
    block=iter(sobol.random_base2(int(np.log2(n_initial))))
    power=int(np.log2(n_initial))
    def next_sobol():
        nonlocal block,power
        try: return next(block)
        except StopIteration:
            block=iter(sobol.random_base2(power)); power+=1
            return next(block)
    def accept(u,pool=None):
        ledger.proposals+=1
        try: p=domain.from_unit(u)
        except ValueError:
            ledger.invalid+=1; return None
        if p in ledger.seen:
            ledger.duplicates+=1; return None
        if pool is not None and p in pool:
            ledger.pool_duplicates+=1; return None
        return p
    def fresh(draw):
        for _ in range(10000):
            p=accept(draw())
            if p is not None: return p
        raise SearchFailure('Candidate generation exhausted',ledger)
    def evaluate(p,stage,ei=None):
        if p in ledger.seen: raise AssertionError('Duplicate objective call')
        ledger.seen.add(p); t=perf_counter()
        row=dict(evaluation=len(ledger.rows)+1,stage=stage,params=p,scaled=domain.scale(p).tolist(),ei=ei)
        try:
            y=float(objective(p))
            if not np.isfinite(y): raise ValueError('Non-finite objective')
            row.update(status='ok',value=y)
        except Exception as exc:
            row.update(status='failed',value=None,error=f'{type(exc).__name__}: {exc}')
            raise SearchFailure(row['error'],ledger) from exc
        finally:
            row['seconds']=perf_counter()-t; ledger.rows.append(row)
    try:
        while len(ledger.rows)<n_initial: evaluate(fresh(next_sobol),'initial')
        while len(ledger.rows)<budget:
            if method=='sobol': evaluate(fresh(next_sobol),'search'); continue
            if method=='random': evaluate(fresh(lambda:rng.random(domain.dim)),'search'); continue
            x=np.array([r['scaled'] for r in ledger.successful]); y=np.array([r['value'] for r in ledger.successful]); t=perf_counter()
            try:
                gp_seed=int(gp_rng.integers(0,2**31-1))
                gp=fit_gp(x,y,gp_seed,ledger)
                ledger.models.append(dict(evaluation=len(ledger.rows),seed=gp_seed,kernel=str(gp.kernel_),log_theta=gp.kernel_.theta.tolist()))
            except (ValueError,np.linalg.LinAlgError,FloatingPointError) as exc:
                ledger.warnings.append(dict(stage='gp_fallback',evaluation=len(ledger.rows),category=type(exc).__name__,message=str(exc)))
                ledger.fallback+=1; ledger.model_seconds+=perf_counter()-t
                evaluate(fresh(lambda:rng.random(domain.dim)),'fallback'); continue
            ledger.model_seconds+=perf_counter()-t; t=perf_counter()
            pool=set()
            for u in rng.random((pool_size,domain.dim)):
                p=accept(u,pool)
                if p is not None: pool.add(p)
            if not pool:
                ledger.fallback+=1; ledger.acquisition_seconds+=perf_counter()-t
                evaluate(fresh(lambda:rng.random(domain.dim)),'fallback'); continue
            def score(points):
                mu,sigma=gp.predict(np.atleast_2d(domain.scale(points)),return_std=True)
                return expected_improvement(mu,sigma,float(y.max()))
            points=sorted(pool); scores=score(points)
            if not domain.ordered_ma and min(domain.decimals)>=10:
                def neg_ei(u):
                    mu,sigma=gp.predict(np.atleast_2d(u),return_std=True)
                    return -float(expected_improvement(mu,sigma,float(y.max()))[0])
                for i in np.argsort(-scores,kind='stable')[:3]:
                    result=minimize(neg_ei,domain.scale(points[i]),method='L-BFGS-B',bounds=[(0,1)]*domain.dim,options={'maxiter':40})
                    if not result.success:
                        ledger.local_failures+=1
                        ledger.warnings.append(dict(stage='acquisition',evaluation=len(ledger.rows),category='LocalOptimization',message=str(result.message)))
                        continue
                    p=accept(result.x,pool)
                    if p is not None: pool.add(p)
                points=sorted(pool); scores=score(points)
            i=int(np.argmax(scores)); p=points[i]; ei=float(scores[i])
            ledger.acquisition_seconds+=perf_counter()-t
            evaluate(p,'search',ei)
        return ledger
    except SearchFailure:
        raise
    except Exception as exc:
        ledger.warnings.append(dict(stage='search_abort',evaluation=len(ledger.rows),category=type(exc).__name__,message=str(exc)))
        raise SearchFailure(f'{type(exc).__name__}: {exc}',ledger) from exc
    finally:
        ledger.elapsed_seconds=perf_counter()-start
