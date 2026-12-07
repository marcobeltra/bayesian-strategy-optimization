"""Causal trend strategy and self-financing open-rebalanced portfolio.
Long-only moving-average and RSI entry/exit rules.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .domain import STRATEGY
from .data import validate_frames


def sharpe(r):
    r=np.asarray(r,float)
    if r.ndim!=1 or len(r)<2 or not np.isfinite(r).all(): raise ValueError('Invalid return series')
    sd=r.std(ddof=0)
    return 0. if sd<=1e-12 else float(np.sqrt(252)*r.mean()/sd)

@dataclass
class Backtest:
    daily: pd.DataFrame
    positions: pd.DataFrame
    @property
    def objective(self): return sharpe(self.daily.net.to_numpy())
    def metrics(self):
        d=self.daily; wealth=np.r_[1.,np.cumprod(1+d.net.to_numpy())]
        return dict(sharpe=self.objective,gross_return=float(np.prod(1+d.gross)-1),net_return=float(wealth[-1]-1),
                    max_drawdown=float(np.min(wealth/np.maximum.accumulate(wealth)-1)),turnover=float(d.turnover.sum()),
                    entries=int(d.entries.sum()),exits=int(d.exits.sum()),cost_fraction_sum=float(d.cost.sum()),
                    exposure=float(self.positions.mean().mean()),days=len(d))

class Market:
    def __init__(self,frames):
        self.dates=validate_frames(frames)
        self.assets=list(frames)
        self.close=np.column_stack([f.Close for f in frames.values()]).astype(float)
        self.open=np.column_stack([f.Open for f in frames.values()]).astype(float)
        c=pd.DataFrame(self.close)
        delta=c.diff().fillna(0); gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False).mean(); loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
        self.rsi=(100-100/(1+gain/(loss+1e-9))).to_numpy()
        self.sma={i:c.rolling(i).mean().to_numpy() for i in range(5,101)}

    def run(self,params=None,start=100,stop=None,cost_bps=5.,kind='strategy'):
        stop=len(self.dates) if stop is None else stop
        if not isinstance(start,int) or not isinstance(stop,int) or not 100<=start<stop<=len(self.dates) or stop-start<2 or not 0<=cost_bps<1000 or not np.isfinite(cost_bps):
            raise ValueError('Invalid backtest window/cost')
        if kind not in ('strategy','equal_weight','cash'): raise ValueError('Unknown strategy')
        if kind=='strategy':
            p=STRATEGY.canonical(params)
            if tuple(params)!=p: raise ValueError('Strategy requires canonical parameters')
            fast,slow,threshold=p; f=self.sma[int(fast)]; s=self.sma[int(slow)]
            entry=(f>s)&(self.close>f)&(self.rsi<threshold); exit_=f<s
        elif params is not None: raise ValueError('Benchmark has no parameters')
        n=len(self.assets); rate=cost_bps/10000.; old=np.zeros(n); held=np.zeros(n,dtype=bool)
        records=[]; positions=[]
        for i in range(start,stop):
            # Old close weights carry overnight risk; signals use only previous close.
            overnight=self.open[i]/self.close[i-1]
            ov_factor=1+old@(overnight-1)
            pre=old*overnight/ov_factor
            prev=held.copy()
            if kind=='strategy': held=np.where(held,~exit_[i-1],entry[i-1])
            elif kind=='equal_weight': held=np.ones(n,dtype=bool)
            else: held=np.zeros(n,dtype=bool)
            target=held.astype(float)/n
            # Cost is charged on traded dollar notional, as fraction of pre-trade NAV.
            # Solve c = rate * |target*(1-c)-pre|_1 by contraction.
            c=0.
            for _ in range(30):
                nxt=rate*np.abs(target*(1-c)-pre).sum()
                if abs(nxt-c)<1e-14: c=nxt; break
                c=nxt
            else: raise ArithmeticError('Transaction-cost solver did not converge')
            turnover=float(np.abs(target*(1-c)-pre).sum())
            intraday=self.close[i]/self.open[i]; day_factor=1+target@(intraday-1)
            gross=ov_factor*day_factor-1; net=ov_factor*(1-c)*day_factor-1
            old=target*intraday/day_factor
            if not np.isfinite(net) or net<=-1 or old.sum()>1+1e-10: raise ArithmeticError('Invalid portfolio accounting')
            records.append((gross,net,turnover,c,int((held&~prev).sum()),int((prev&~held).sum())))
            positions.append(held.copy())
        dates=self.dates[start:stop]
        return Backtest(pd.DataFrame(records,index=dates,columns=['gross','net','turnover','cost','entries','exits']),pd.DataFrame(positions,index=dates,columns=self.assets))
