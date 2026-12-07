"""A02 - Generator audit and DGP-level signal diagnostics (post-hoc, exploratory, clearly separated).

Run: python -I a02_generator_dgp.py --repo <candidate> --out <evidence_dir>
Part 1 verifies the generator against its stated law (Markov chain, drift/vol, correlation, overnight/intraday
split, jumps, OHLC, seeds, split-independence).
Part 2 (EXPLORATORY, post-hoc) characterises how much exploitable signal the DGP contains and evaluates the
*frozen* selected parameters of B03R/B03S under the population law using long simulated paths with seeds
fixed here in advance (990001-990004). Nothing here changes or re-selects any experiment.
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument('--repo', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
A = ap.parse_args(); A.out.mkdir(parents=True, exist_ok=True)
from bayes_strategy import synthetic as S
from bayes_strategy.synthetic import generate_stationary, REGIME_WEIGHTS, REGIME_SHIFT, REGIME_VOL, REGIME_REFRESH, CORR
from bayes_strategy.strategy import Market, sharpe
from bayes_strategy.robust import fast_sharpe
results = []
def check(name, ok, detail):
    results.append(dict(check=name, result='PASS' if ok else 'FAIL', detail=str(detail)[:600])); print(('PASS ' if ok else 'FAIL ') + name + ' | ' + str(detail)[:500])
mu = np.array([.08, .10, .12, .06]); sig = np.array([.20, .24, .30, .18]); dt = 1 / 252

# ======================================================== Part 1: generator law
N = 60_000  # pandas ns calendar limit (~2262) caps one path at ~68k business days; use 24 paths for the chain
names = list(S.REGIME_NAMES); paths = [generate_stationary(s, N) for s in range(777, 801)]
P_hat = np.zeros((4, 4)); occ = np.zeros(4)
for fp in paths:
    stp = np.array([names.index(r) for r in fp['Asset A'].Regime.to_numpy()]); np.add.at(P_hat, (stp[:-1], stp[1:]), 1); occ += np.bincount(stp, minlength=4)
P_hat /= P_hat.sum(1, keepdims=True); occ /= occ.sum()
P = (1 - REGIME_REFRESH) * np.eye(4) + REGIME_REFRESH * np.tile(REGIME_WEIGHTS, (4, 1))
check('Empirical transition matrix ~ (1-p)I + p 1 pi^T (24 x 60k days)', np.max(np.abs(P_hat - P)) < 0.002, f'max abs dev {np.max(np.abs(P_hat-P)):.4f}')
f = paths[0]; st = np.array([names.index(r) for r in f['Asset A'].Regime.to_numpy()])
# occupation SE with AR(1)-type inflation (1+rho)/(1-rho), rho = 1-p = 0.99 (regimes are persistent)
se_occ = np.sqrt(REGIME_WEIGHTS * (1 - REGIME_WEIGHTS) * (2 - REGIME_REFRESH) / REGIME_REFRESH / (N * len(paths)))
check('Occupation frequencies ~ stationary pi within 3 autocorrelation-adjusted SE (24 x 60k days)', np.all(np.abs(occ - REGIME_WEIGHTS) < 3 * se_occ), f'occ {np.round(occ, 4).tolist()} SE {np.round(se_occ, 4).tolist()}')
init = np.bincount([names.index(generate_stationary(s, 2)['Asset A'].Regime.iloc[0]) for s in range(5000)], minlength=4) / 5000
check('Initial state ~ pi (5000 seeds)', np.max(np.abs(init - REGIME_WEIGHTS)) < 0.025, np.round(init, 3).tolist())
dur = 1 / (REGIME_REFRESH * (1 - REGIME_WEIGHTS))
print('   expected regime spell length (days):', dict(zip(names, np.round(dur, 1))))
cl = np.column_stack([f[a].Close for a in f]); op = np.column_stack([f[a].Open for a in f])
lr = np.diff(np.log(cl), axis=0); ov = np.log(op[1:] / cl[:-1]); intra = np.log(cl / op)[1:]; s1 = st[1:]
drift_rows = []
for k, nm in enumerate(names):
    m = s1 == k; d_theory = (mu + REGIME_SHIFT[k] - .5 * (sig * REGIME_VOL[k]) ** 2)
    drift_rows.append(dict(regime=nm, est_log_drift_ann=np.round(lr[m].mean(0) * 252, 3).tolist(), theory_log_drift_ann=np.round(d_theory, 3).tolist(),
                           est_vol_ann=np.round(lr[m].std(0) * math.sqrt(252), 3).tolist(), theory_diffusion_vol=np.round(sig * REGIME_VOL[k], 3).tolist()))
D = pd.DataFrame(drift_rows); D.to_csv(A.out / 'A02_generator_regime_moments.csv', index=False); print(D.to_string(index=False))
# drift check on base regime (largest sample) with SE
m = s1 == 0; se = lr[m].std(0) / math.sqrt(m.sum()) * 252
check('Base-regime annual log drift within 3 SE of mu - sigma^2/2', np.all(np.abs(lr[m].mean(0) * 252 - (mu - .5 * sig ** 2)) < 3 * se), f'SE {np.round(se,3).tolist()}')
jump_var = 3 * dt * .03 ** 2
check('Base-regime daily variance = sigma^2 dt + jump var', np.all(np.abs(lr[m].var(0) / (sig ** 2 * dt + jump_var) - 1) < 0.03), np.round(lr[m].var(0) / (sig ** 2 * dt + jump_var), 3).tolist())
C = np.corrcoef(ov[m].T); Ci = np.corrcoef(intra[m].T)
check('Overnight innovations reproduce CORR (base regime)', np.max(np.abs(C - CORR)) < 0.02, f'max dev {np.max(np.abs(C-CORR)):.3f}')
check('Overnight / total diffusion variance share = 25% (base regime)', np.all(np.abs(ov[m].var(0) / (sig ** 2 * dt) - .25) < 0.01), np.round(ov[m].var(0) / (sig ** 2 * dt), 3).tolist())
check('Overnight and intraday innovations uncorrelated', np.max(np.abs([np.corrcoef(ov[m][:, i], intra[m][:, i])[0, 1] for i in range(4)])) < 0.01, 'ok')
hi = np.column_stack([f[a].High for a in f]); lo = np.column_stack([f[a].Low for a in f])
check('OHLC invariants on 60k x 4 bars (Low<=min(O,C)<=max(O,C)<=High, all >0)', (lo <= np.minimum(op, cl)).all() and (hi >= np.maximum(op, cl)).all() and (lo > 0).all(), 'ok')
check('Regime is common to all four assets (single chain)', all((f[a].Regime == f['Asset A'].Regime).all() for a in f), 'by construction')
# split independence & seeds
a = generate_stationary(42001, 1000); b = generate_stationary(42001, 1500)
check('Prefix invariance: first 1000 rows identical whether n_days=1000 or 1500 (no split input)', all(a[k].equals(b[k].iloc[:1000]) for k in a), 'ok')
r1 = np.diff(np.log(generate_stationary(42001, 5000)['Asset A'].Close)); r2 = np.diff(np.log(generate_stationary(42002, 5000)['Asset A'].Close))
check('Different seeds give uncorrelated innovations', abs(np.corrcoef(r1, r2)[0, 1]) < 0.05, f'corr {np.corrcoef(r1, r2)[0, 1]:.4f}')
# 8.5% claim
arith = 0.09 + REGIME_WEIGHTS @ REGIME_SHIFT; log_avg = np.mean([np.sum(REGIME_WEIGHTS * (mu[i] + REGIME_SHIFT - .5 * (sig[i] * REGIME_VOL) ** 2)) for i in range(4)])
jump_comp = 3 * (math.exp(.03 ** 2 / 2) - 1)
check('8.5% = asset-average stationary ARITHMETIC diffusion drift parameter (not log growth, not portfolio return)', abs(arith - .085) < 1e-12,
      f'arith diffusion drift {arith:.4f}; + jump compensator {jump_comp:.5f}; asset-average expected LOG drift {log_avg:.4f}')

# ======================================================== Part 2: DGP signal (EXPLORATORY, post-hoc)
LONG_SEEDS = [990001, 990002, 990003, 990004]; LONG_N = 40_100
t0 = time.time(); long = [Market(generate_stationary(s, LONG_N)) for s in LONG_SEEDS]
print(f'built {len(long)} long markets of {LONG_N} days in {time.time()-t0:.1f}s')
def pop_sharpe(p, bps=5):
    return float(np.mean([fast_sharpe(m, p, 100, LONG_N, bps) for m in long]))
def pop_passive(bps=5):
    return float(np.mean([m.run(None, 100, LONG_N, bps, 'equal_weight').objective for m in long]))
passive = pop_passive(); print(f'population Sharpe passive 100% (4 x 160y): {passive:.3f}')
# oracle regime timing: hold all four assets when previous-day regime != stress (uses hidden state; upper bound)
def oracle(m, regime, exclude=('stress',)):
    held = ~np.isin(regime, exclude)  # regime at close i-1 decides open i
    T = len(regime); n = 4; old = np.zeros(n); net = []
    for i in range(100, T):
        ovf = m.open[i] / m.close[i - 1]; of = 1 + old @ (ovf - 1); pre = old * ovf / of
        tgt = np.full(n, .25) if held[i - 1] else np.zeros(n); c = 0.
        for _ in range(50):
            c2 = .0005 * np.abs(tgt * (1 - c) - pre).sum()
            if abs(c2 - c) < 1e-15: break
            c = c2
        intr = m.close[i] / m.open[i]; df = 1 + tgt @ (intr - 1); net.append(of * (1 - c) * df - 1); old = tgt * intr / df
    return sharpe(np.array(net))
orc = np.mean([oracle(m, generate_stationary(s, LONG_N)['Asset A'].Regime.to_numpy()) for m, s in zip(long, LONG_SEEDS)])
orc2 = np.mean([oracle(m, generate_stationary(s, LONG_N)['Asset A'].Regime.to_numpy(), ('stress', 'sideways')) for m, s in zip(long, LONG_SEEDS)])
print(f'oracle regime timing (out of stress): {orc:.3f}; out of stress+sideways: {orc2:.3f}')
# grid of population Sharpe across the strategy family
grid = [(float(fa), float(sl), float(t)) for fa in range(5, 51, 5) for sl in range(20, 101, 10) for t in (50, 55, 60, 65, 70, 75) if fa < sl]
t0 = time.time(); G = pd.DataFrame([dict(fast=p[0], slow=p[1], rsi=p[2], pop_sharpe=pop_sharpe(p)) for p in grid]); print(f'grid {len(G)} points in {time.time()-t0:.0f}s')
G.to_csv(A.out / 'A02_dgp_population_sharpe_grid.csv', index=False)
print('population Sharpe over grid: min %.3f  q25 %.3f  median %.3f  q75 %.3f  max %.3f' % tuple(G.pop_sharpe.quantile([0, .25, .5, .75, 1])))
print('top 5 grid points:\n', G.sort_values('pop_sharpe', ascending=False).head(5).to_string(index=False))
# sampling noise of a 900-day and 500-day Sharpe for a fixed rule (20,60,65) across independent windows of the long paths
def window_sharpes(p, L):
    out = []
    for m in long:
        for s0 in range(100, LONG_N - L, L): out.append(fast_sharpe(m, p, s0, s0 + L, 5))
    return np.array(out)
w900 = window_sharpes((20.0, 60.0, 65.0), 900); w500 = window_sharpes((20.0, 60.0, 65.0), 500)
print(f'fixed rule: population {pop_sharpe((20.,60.,65.)):.3f}; SD of 900-day Sharpe {w900.std():.3f} (n={len(w900)}); SD of 500-day Sharpe {w500.std():.3f} (n={len(w500)})')
# frozen selections under the population law
ev = A.repo / 'research/evidence'; rows = []
for s in json.loads((ev / 'B03R/selection_frozen.json').read_text())['selected']:
    rows.append(dict(study='B03R', unit=s['seed'], arm='standard', method=s['method'], params=tuple(s['params']), train=s['train_objective'], pop_sharpe=pop_sharpe(tuple(s['params']))))
for s in json.loads((ev / 'B03S/selection_frozen.json').read_text())['selected']:
    rows.append(dict(study='B03S', unit=s['group'], arm=s['arm'], method=s['method'], params=tuple(s['params']), train=s['train_objective'], pop_sharpe=pop_sharpe(tuple(s['params']))))
Z = pd.DataFrame(rows); Z['fixed_pop'] = pop_sharpe((20., 60., 65.)); Z['passive_pop'] = passive
Z.to_csv(A.out / 'A02_frozen_selections_population_sharpe.csv', index=False)
summ = Z.groupby(['study', 'arm', 'method']).agg(median_train=('train', 'median'), median_pop=('pop_sharpe', 'median'), q25_pop=('pop_sharpe', lambda x: x.quantile(.25)), q75_pop=('pop_sharpe', lambda x: x.quantile(.75))).reset_index()
pairs = []
for (st_, arm), g in Z.groupby(['study', 'arm']):
    w = g.pivot(index='unit', columns='method', values='pop_sharpe')
    for c in ('random', 'sobol'):
        d = w.bo - w[c]; pairs.append(dict(study=st_, arm=arm, comparator=c, median_pop_delta=d.median(), wins=int((d > 1e-12).sum()), ties=int((d.abs() <= 1e-12).sum()), losses=int((d < -1e-12).sum()), n=len(d)))
PZ = pd.DataFrame(pairs); summ.to_csv(A.out / 'A02_population_sharpe_summary.csv', index=False); PZ.to_csv(A.out / 'A02_population_sharpe_paired.csv', index=False)
print(summ.to_string(index=False)); print(PZ.to_string(index=False))
print(f'reference: passive 100% population Sharpe {passive:.3f}; fixed (20,60,65) {pop_sharpe((20.,60.,65.)):.3f}; grid max {G.pop_sharpe.max():.3f}')
# correlation between training objective and population Sharpe of selected parameters (does IS search track expected OOS quality?)
from scipy.stats import spearmanr
for st_ in ('B03R', 'B03S'):
    z = Z[Z.study == st_]; rho = spearmanr(z.train, z.pop_sharpe).statistic
    print(f'{st_}: Spearman(train objective, population Sharpe) over {len(z)} selections = {rho:.3f}')
pd.DataFrame([dict(item='passive100_population_sharpe', value=passive), dict(item='oracle_out_of_stress', value=orc), dict(item='oracle_out_of_stress_and_sideways', value=orc2),
              dict(item='grid_min', value=G.pop_sharpe.min()), dict(item='grid_median', value=G.pop_sharpe.median()), dict(item='grid_max', value=G.pop_sharpe.max()),
              dict(item='fixed_20_60_65_population', value=pop_sharpe((20., 60., 65.))), dict(item='sd_900d_sharpe_fixed_rule', value=w900.std()), dict(item='sd_500d_sharpe_fixed_rule', value=w500.std())]
             ).to_csv(A.out / 'A02_dgp_signal_summary.csv', index=False)
pd.DataFrame(results).to_csv(A.out / 'A02_generator_checks.csv', index=False)
print('A02 generator done:', sum(r['result'] == 'PASS' for r in results), 'PASS /', len(results))
