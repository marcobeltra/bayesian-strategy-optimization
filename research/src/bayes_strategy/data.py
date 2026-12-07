"""Provider-neutral input contract. No network, vendor or private data dependency."""
from collections.abc import Mapping
import numpy as np
import pandas as pd

def validate_frames(frames):
    """Validate already aligned daily OHLC (or Open/Close) frames, without repair.

    External callers must supply consistent corporate-action adjustment, calendar,
    currency and investable universe; these cannot be inferred from price values.
    Missing bars are rejected, never forward-filled. No vendor retrieval.
    """
    if not isinstance(frames,Mapping) or not frames: raise ValueError('No assets')
    dates=None
    for a,f in frames.items():
        if not isinstance(a,str) or not a.strip() or not isinstance(f,pd.DataFrame): raise ValueError('Invalid asset/frame')
        idx=f.index
        if not isinstance(idx,pd.DatetimeIndex) or len(idx)<2 or idx.hasnans or not idx.is_unique or not idx.is_monotonic_increasing: raise ValueError('Invalid dates')
        if dates is None: dates=idx
        elif not idx.equals(dates): raise ValueError('Unaligned dates')
        if not f.columns.is_unique or not {'Open','Close'}<=set(f): raise ValueError('Missing or duplicate prices')
        if ('High' in f)!=('Low' in f): raise ValueError('Incomplete OHLC')
        cols=['Open','Close']+(['High','Low'] if 'High' in f else [])
        v=f[cols].to_numpy(float)
        if not np.isfinite(v).all() or (v<=0).any(): raise ValueError('Invalid prices')
        if len(cols)==4 and ((v[:,2]<v[:,:2].max(axis=1)).any() or (v[:,3]>v[:,:2].min(axis=1)).any()): raise ValueError('Invalid OHLC envelope')
    return dates.copy()
