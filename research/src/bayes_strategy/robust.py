"""Path-averaged objective with vectorized accounting, equivalent to Market.run.
No cross-path feature fitting, no holdout use. The original engine is the reference.
"""
import numpy as np
from .strategy import sharpe
from .domain import STRATEGY

def fast_sharpe(market, params, start, stop, cost_bps=5.):
    p=STRATEGY.canonical(params)
    if tuple(params)!=p or not 100<=start<stop<=len(market.dates) or stop-start<2 or not np.isfinite(cost_bps) or not 0<=cost_bps<1000: raise ValueError('Invalid inputs')
    f,s,t=p; sl=slice(start-1,stop-1)
    entry=(market.sma[int(f)][sl]>market.sma[int(s)][sl])&(market.close[sl]>market.sma[int(f)][sl])&(market.rsi[sl]<t)
    exit_=market.sma[int(f)][sl]<market.sma[int(s)][sl]
    # Most recent entry/exit event determines the position, starting from cash.
    ix=np.arange(stop-start)[:,None]
    held=np.maximum.accumulate(np.where(entry,ix,-1),axis=0)>np.maximum.accumulate(np.where(exit_,ix,-1),axis=0)
    target=held.astype(float)/len(market.assets)
    intraday=market.close[start:stop]/market.open[start:stop]
    day=1+np.sum(target*(intraday-1),axis=1)
    old=np.vstack([np.zeros((1,target.shape[1])),(target*intraday/day[:,None])[:-1]])
    overnight=market.open[start:stop]/market.close[start-1:stop-1]
    ov=1+np.sum(old*(overnight-1),axis=1)
    pre=old*overnight/ov[:,None]
    rate=cost_bps/10000.; c=np.zeros(len(target)); active=np.ones(len(target),dtype=bool)
    for _ in range(30):
        nxt=rate*np.abs(target*(1-c[:,None])-pre).sum(axis=1)
        converged=np.abs(nxt-c)<1e-14
        c=np.where(active,nxt,c); active &= ~converged
        if not active.any(): break
    else: raise ArithmeticError('Transaction-cost solver did not converge')
    net=ov*(1-c)*day-1
    if not np.isfinite(net).all() or np.any(net<=-1): raise ArithmeticError('Invalid portfolio accounting')
    return sharpe(net)

def path_objective(markets, params, start, stop, cost_bps=5.):
    if not markets: raise ValueError('At least one training path is required')
    return float(np.mean([fast_sharpe(m,params,start,stop,cost_bps) for m in markets]))
