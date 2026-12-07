import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from bayes_strategy.domain import STRATEGY, BRANIN, Domain
from bayes_strategy.search import expected_improvement, search, SearchFailure, fit_gp
from bayes_strategy.synthetic import generate, CORR
from bayes_strategy.strategy import Market, sharpe


def test_domain():
    assert STRATEGY.canonical([10.1,30.4,53.126]) == (10,30,53.13)
    assert np.allclose(STRATEGY.scale([5,20,50]),0)
    assert np.allclose(STRATEGY.scale([50,100,75]),1)
    for p in ([20.4,20.49,55],[51,70,55],[10,30,np.nan],[10,30,55,2]):
        with pytest.raises(ValueError): STRATEGY.canonical(p)


def test_ei_formula():
    assert expected_improvement(1,1,1,0)==pytest.approx(norm.pdf(0))
    np.testing.assert_allclose(expected_improvement([2,0],[0,0],1,0),[1,0])
    assert expected_improvement(1,1,1,.1)<expected_improvement(1,1,1,0)
    with pytest.raises(ValueError): expected_improvement(0,-1,1)


def test_common_seeds_and_budget():
    out={}; calls={}
    for m in ['bo','random','sobol']:
        calls[m]=[]
        def obj(p):
            calls[m].append(p)
            return -sum((np.array(p)-[20,60,55])**2)
        out[m]=search(obj,STRATEGY,m,123,12,4,64)
        assert len(calls[m])==len(set(calls[m]))==12
        assert out[m].summary()['attempted']==out[m].summary()['successful']==12
        assert out[m].summary()['failed']==0
        for row,p in zip(out[m].rows,calls[m]):
            assert row['params']==p and row['value']==-sum((np.array(p)-[20,60,55])**2)
            assert p[0]<p[1] and np.allclose(row['scaled'],STRATEGY.scale(p))
    assert calls['bo'][:4]==calls['random'][:4]==calls['sobol'][:4]
    repeat=search(lambda p:-sum((np.array(p)-[20,60,55])**2),STRATEGY,'bo',123,12,4,64)
    assert [r['params'] for r in repeat.rows]==calls['bo']
    assert out['bo'].summary()['proposals']>12


def test_sobol_continuation():
    a=search(sum,BRANIN,'sobol',4,16,4)
    b=search(sum,BRANIN,'sobol',4,8,4)
    assert [r['params'] for r in a.rows[:8]]==[r['params'] for r in b.rows]


def test_dedup_rounding():
    d=Domain(((0,2),(0,2)),(0,0))
    calls=[]
    l=search(lambda p:calls.append(p) or sum(p),d,'random',42,9,4,32)
    assert len(set(calls))==9 and l.duplicates>0
    assert l.summary()['attempted']==9


def test_failure_is_visible():
    with pytest.raises(SearchFailure) as e: search(lambda p:np.nan,BRANIN,'random',1,4,4)
    assert e.value.ledger.summary()['failed']==1
    assert e.value.ledger.summary()['attempted']==1
    assert 'Non-finite' in e.value.ledger.rows[0]['error']


def test_continuous_search():
    f=lambda p:-sum((np.array(p)-[2,3])**2)
    l=search(f,BRANIN,'bo',3,8,4,64)
    assert l.summary()['successful']==8
    assert all(r['ei']>=0 for r in l.rows[4:])


def test_synthetic_reproducibility():
    a,b,c=generate(1,300),generate(1,300),generate(2,300)
    assert np.linalg.eigvalsh(CORR).min()>0
    for k in a:
        pd.testing.assert_frame_equal(a[k],b[k])
        assert not a[k].equals(c[k])
        f=a[k]; assert (f.Low>0).all() and (f.High>=f[['Open','Close']].max(axis=1)).all() and (f.Low<=f[['Open','Close']].min(axis=1)).all()
    assert set(generate(1,300,'gbm')['Asset A'].Regime)=={'base'}


def test_forward_data_invariance():
    f=generate(17,300); a=Market(f); truncated=Market({k:v.iloc[:200] for k,v in f.items()})
    p=(10,40,65)
    r=a.run(p,100,200); t=truncated.run(p,100,200)
    pd.testing.assert_frame_equal(r.daily,t.daily); pd.testing.assert_frame_equal(r.positions,t.positions)
    altered={k:v.copy() for k,v in f.items()}
    for v in altered.values(): v.loc[v.index[200:],['Open','High','Low','Close']]*=20
    pd.testing.assert_frame_equal(r.daily,Market(altered).run(p,100,200).daily)
    # Mutating current close cannot change this morning's positions.
    for v in altered.values(): v.loc[v.index[180],['Close','High']]*=3
    np.testing.assert_array_equal(a.run(p,100,181).positions.iloc[-1],Market(altered).run(p,100,181).positions.iloc[-1])


def test_inactive_and_sharpe():
    m=Market(generate(5,160)); p=(10,30,60)
    with pytest.raises(ValueError): m.run((*p,2))
    with pytest.raises(ValueError): m.run((30,20,60))
    with pytest.raises(ValueError): m.run((10,30,60.123))
    assert sharpe([0,0,0])==sharpe([.01,.01,.01])==0
    with pytest.raises(ValueError): sharpe([0,np.nan])
    cash=m.run(kind='cash'); assert cash.objective==0 and cash.metrics()['turnover']==0
    # Non-used OHLC fields cannot affect the default rule.
    f=generate(5,160); a=Market(f).run(p)
    for v in f.values(): v['High']*=5; v['Low']/=5; v['Regime']='other'
    pd.testing.assert_frame_equal(a.daily,Market(f).run(p).daily)


def test_accounting_overnight_and_cost():
    idx=pd.bdate_range('2000-01-03',periods=103)
    a=pd.DataFrame({'Open':100.,'Close':100.},index=idx)
    a.iloc[100]=[110,121]; a.iloc[101]=[133.1,133.1]; a.iloc[102]=[119.79,119.79]
    m=Market({'Asset A':a}); r=m.run(kind='equal_weight',cost_bps=0)
    np.testing.assert_allclose(r.daily.net,[.1,.1,-.1]) # flat before first open, no first gap captured
    c=m.run(kind='equal_weight',cost_bps=5)
    assert c.daily.cost.iloc[0]==pytest.approx(.0005/1.0005)
    assert c.daily.turnover.iloc[0]==pytest.approx(1/1.0005)
    assert c.daily.cost.iloc[1:].abs().max()<1e-12
    assert c.metrics()['net_return']<r.metrics()['net_return']
    assert c.metrics()['max_drawdown']==pytest.approx(-.1)


def test_benchmark_alignment_and_costs():
    m=Market(generate(9,240)); p=(5,20,75)
    a=m.run(p,100,200); b=m.run(kind='equal_weight',start=100,stop=200); c=m.run(kind='cash',start=100,stop=200)
    assert a.daily.index.equals(b.daily.index) and a.daily.index.equals(c.daily.index)
    assert (a.daily.net<=a.daily.gross+1e-12).all()
    assert np.isfinite(a.daily.to_numpy()).all()
    assert a.positions.to_numpy().dtype==bool
    assert a.metrics()['entries']>0


def test_bad_market():
    f=generate(1,120); f['Asset B']=f['Asset B'].iloc[:-1]
    with pytest.raises(ValueError): Market(f)


def test_gp_fallback(monkeypatch):
    import bayes_strategy.search as engine
    def fail(*args,**kwargs): raise np.linalg.LinAlgError('injected singular GP')
    monkeypatch.setattr(engine,'fit_gp',fail)
    l=engine.search(sum,BRANIN,'bo',1,8,4,32)
    assert l.fallback==4 and len(l.warnings)==4 and l.summary()['successful']==8
    assert all(r['stage']=='fallback' for r in l.rows[4:])


def test_explicit_cash_and_holdings_reference():
    # Independent dollar-ledger reference; two assets drift differently overnight.
    frames=generate(601,112); frames={k:frames[k] for k in ('Asset A','Asset B')}
    r=Market(frames).run(kind='equal_weight',cost_bps=5)
    shares=np.zeros(2); cash=1.; nav=1.; rate=.0005; vals=[]
    from scipy.optimize import brentq
    for i in range(100,112):
        op=np.array([v.Open.iloc[i] for v in frames.values()]); cl=np.array([v.Close.iloc[i] for v in frames.values()]); before=cash+shares@op
        # Solve post-cost wealth directly in dollars, not normalized weights.
        after=brentq(lambda w:w+rate*np.abs(w/2-shares*op).sum()-before,0,before,xtol=1e-14)
        shares=after/2/op; cash=0.; new_nav=cash+shares@cl
        vals.append(new_nav/nav-1); nav=new_nav
    np.testing.assert_allclose(r.daily.net,vals,atol=1e-13)


def test_strategy_next_open_entry_exit():
    # Inject deterministic features to isolate the state machine from indicator math.
    idx=pd.bdate_range('2000-01-03',periods=105)
    f=pd.DataFrame({'Open':100.,'Close':100.},index=idx)
    f.iloc[101]=[110,121]; f.iloc[102]=[133.1,133.1]; f.iloc[103]=[119.79,119.79]
    m=Market({'Asset A':f}); m.sma[10][:]=110; m.sma[30][:]=120; m.rsi[:]=50
    m.sma[10][100:102]=90; m.sma[30][100:102]=80 # entry at close 100; exit at close 102
    r=m.run((10,30,60),100,105,0)
    assert r.positions.iloc[:,0].tolist()==[False,True,True,False,False]
    np.testing.assert_allclose(r.daily.net,[0,.1,.1,-.1,0],atol=1e-12)
    assert r.metrics()['entries']==r.metrics()['exits']==1


def test_stationary_generator_prefix_and_independence():
    from bayes_strategy.synthetic import generate_stationary, REGIME_WEIGHTS, REGIME_SHIFT, REGIME_REFRESH
    assert np.isclose(REGIME_WEIGHTS.sum(),1)
    assert np.isclose(.09+REGIME_WEIGHTS@REGIME_SHIFT,.085)
    transition=(1-REGIME_REFRESH)*np.eye(4)+REGIME_REFRESH*np.tile(REGIME_WEIGHTS,(4,1))
    np.testing.assert_allclose(REGIME_WEIGHTS@transition,REGIME_WEIGHTS)
    a=generate_stationary(17,300); b=generate_stationary(17,500); c=generate_stationary(18,300)
    for k in a:
        pd.testing.assert_frame_equal(a[k],b[k].iloc[:300]); assert not a[k].equals(c[k]); Market(a)
    assert not a['Asset A'].Regime.equals(c['Asset A'].Regime)


def test_provider_neutral_contract():
    from bayes_strategy.synthetic import generate_stationary
    a=generate_stationary(24,150); m=Market(a); other={k:f[['Open','Close']].copy() for k,f in a.items()}
    pd.testing.assert_frame_equal(m.run((10,30,60)).daily,Market(other).run((10,30,60)).daily)
    k=next(iter(a)); bad={**a,k:a[k].copy()}; bad[k].iloc[0,bad[k].columns.get_loc('High')]=.01
    with pytest.raises(ValueError,match='OHLC'): Market(bad)
    with pytest.raises(ValueError,match='Unaligned'): Market({**a,k:a[k].iloc[1:]})
    with pytest.raises(ValueError,match='Invalid prices'): Market({**a,k:a[k].assign(Open=np.nan)})
