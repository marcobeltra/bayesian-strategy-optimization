"""Synthetic correlated jump-diffusion scenarios; not market-calibrated data."""
import numpy as np
import pandas as pd

ASSETS=('Asset A','Asset B','Asset C','Asset D')
CORR=np.array([[1,.75,.65,.60],[.75,1,.70,.65],[.65,.70,1,.55],[.60,.65,.55,1.]])

def generate(seed,n_days=1500,scenario='regime_jump'):
    """Test fixture for the prior exploratory design; not the main stationary generator."""
    if n_days<2 or scenario not in ('regime_jump','gbm'): raise ValueError('Invalid scenario')
    rng=np.random.default_rng(seed); n=4; dt=1/252
    mu=np.array([.08,.10,.12,.06]); sigma=np.array([.20,.24,.30,.18]); chol=np.linalg.cholesky(CORR)
    drift=np.tile(mu,(n_days,1)); vol=np.tile(sigma,(n_days,1)); regime=np.full(n_days,'base',dtype='U12')
    if scenario=='regime_jump':
        # Fixed fractions, independent of realized prices or optimization outcomes.
        for a,b,shift,mult,label in ((.22,.32,-.55,1.7,'stress'),(.50,.65,.15,.85,'expansion'),(.78,.88,-.35,1.5,'stress')):
            sl=slice(int(a*n_days),int(b*n_days)); drift[sl]+=shift; vol[sl]*=mult; regime[sl]=label
    log_drift=(drift-.5*vol**2)*dt
    overnight=.25*log_drift+vol*np.sqrt(.25*dt)*(rng.standard_normal((n_days,n))@chol.T)
    daytime=.75*log_drift+vol*np.sqrt(.75*dt)*(rng.standard_normal((n_days,n))@chol.T)
    if scenario=='regime_jump':
        count=rng.poisson(3*dt,(n_days,n)); daytime+=rng.normal(0,.03,(n_days,n))*np.sqrt(count)
    close=np.exp(np.log(100)+np.cumsum(overnight+daytime,axis=0)); op=close*np.exp(-daytime)
    high=np.maximum(op,close)*np.exp(np.abs(rng.normal(size=op.shape))*vol*np.sqrt(dt)*.3)
    low=np.minimum(op,close)*np.exp(-np.abs(rng.normal(size=op.shape))*vol*np.sqrt(dt)*.3)
    dates=pd.bdate_range('2000-01-03',periods=n_days)
    return {a:pd.DataFrame(dict(Open=op[:,i],High=high[:,i],Low=low[:,i],Close=close[:,i],Regime=regime),index=dates) for i,a in enumerate(ASSETS)}

# Stationary Markov regime process, independent of the split and optimizer.
REGIME_NAMES=np.array(['base','stress','expansion','sideways'])
REGIME_WEIGHTS=np.array([.60,.10,.20,.10])
REGIME_SHIFT=np.array([0.,-.32,.17,-.07])
REGIME_VOL=np.array([1.,1.5,.85,.85])
REGIME_REFRESH=1/100

def generate_stationary(seed,n_days=1500):
    """Hypothetical OHLC; stationary regime law, independent random streams.

    P = (1-p) I + p 1 pi'; initial state sampled from pi. No split input.
    Jump intensity 3/year, zero-mean normal log jump with sd .03 per event.
    Prices are uncalibrated; not estimates or historical observations.
    """
    if n_days<2: raise ValueError('Invalid horizon')
    state_rng,refresh_rng,ov_rng,day_rng,count_rng,jump_rng,high_rng,low_rng=(np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(8))
    candidates=state_rng.choice(4,size=n_days,p=REGIME_WEIGHTS)
    refresh=refresh_rng.random(n_days)<REGIME_REFRESH
    states=np.empty(n_days,dtype=int); states[0]=candidates[0]
    for i in range(1,n_days): states[i]=candidates[i] if refresh[i] else states[i-1]
    dt=1/252; mu=np.array([.08,.10,.12,.06]); sigma=np.array([.20,.24,.30,.18]); chol=np.linalg.cholesky(CORR)
    drift=mu[None,:]+REGIME_SHIFT[states,None]; vol=sigma[None,:]*REGIME_VOL[states,None]
    ld=(drift-.5*vol**2)*dt
    overnight=.25*ld+vol*np.sqrt(.25*dt)*(ov_rng.standard_normal((n_days,4))@chol.T)
    daytime=.75*ld+vol*np.sqrt(.75*dt)*(day_rng.standard_normal((n_days,4))@chol.T)
    daytime+=jump_rng.normal(0,.03,(n_days,4))*np.sqrt(count_rng.poisson(3*dt,(n_days,4)))
    close=np.exp(np.log(100)+np.cumsum(overnight+daytime,axis=0)); op=close*np.exp(-daytime)
    high=np.maximum(op,close)*np.exp(np.abs(high_rng.normal(size=op.shape))*vol*np.sqrt(dt)*.3)
    low=np.minimum(op,close)*np.exp(-np.abs(low_rng.normal(size=op.shape))*vol*np.sqrt(dt)*.3)
    dates=pd.bdate_range('2000-01-03',periods=n_days)
    return {a:pd.DataFrame(dict(Open=op[:,i],High=high[:,i],Low=low[:,i],Close=close[:,i],Regime=REGIME_NAMES[states]),index=dates) for i,a in enumerate(ASSETS)}
