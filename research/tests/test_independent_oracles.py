"""Independent micro-tests (pytest) for material risks; oracles are written here, not taken from the project.

Run against the installed package:  python -m pytest -q test_independent_oracles.py
They do not modify the baseline and do not depend on the archived evidence (except one optional test).
"""
import math
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq

from bayes_strategy.search import expected_improvement, fit_gp, search
from bayes_strategy.domain import STRATEGY, BRANIN
from bayes_strategy.strategy import Market, sharpe
from bayes_strategy.robust import fast_sharpe
from bayes_strategy.synthetic import generate_stationary
from bayes_strategy.data import validate_frames


def _ei(mu, s, best, xi):
    g = mu - best - xi
    if s == 0:
        return max(g, 0.0)
    z = g / s
    return g * 0.5 * (1 + math.erf(z / math.sqrt(2))) + s * math.exp(-z * z / 2) / math.sqrt(2 * math.pi)


def test_ei_matches_erf_oracle_and_monte_carlo():
    rng = np.random.default_rng(0)
    mu, sd = rng.normal(0, 2, 500), np.abs(rng.normal(0, 1, 500))
    ref = np.array([_ei(m, s, 0.2, 0.01) for m, s in zip(mu, sd)])
    np.testing.assert_allclose(expected_improvement(mu, sd, 0.2, 0.01), ref, atol=1e-12, rtol=0)
    f = rng.normal(0.4, 0.3, 1_000_000)
    assert abs(np.mean(np.maximum(f - 0.2 - 0.01, 0)) - _ei(0.4, 0.3, 0.2, 0.01)) < 2e-3


def test_gp_predict_is_in_original_units():
    """Posterior from fitted hyperparameters, computed by hand with normalize_y semantics."""
    from sklearn.gaussian_process.kernels import Matern
    rng = np.random.default_rng(1)
    X = rng.random((12, 2)); y = 50 + 10 * np.sin(6 * X[:, 0]) + 3 * X[:, 1]
    gp = fit_gp(X, y, 7)
    th = gp.kernel_.theta; amp = math.exp(th[0]); ls = np.exp(th[1:])
    ym, ys = y.mean(), y.std(); k = Matern(length_scale=ls, nu=2.5)
    K = amp * k(X) + 1e-6 * np.eye(len(X)); Xs = rng.random((5, 2)); Ks = amp * k(X, Xs)
    a = np.linalg.solve(K, (y - ym) / ys)
    mu = ym + ys * Ks.T @ a
    sd = ys * np.sqrt(np.maximum(amp - np.sum(Ks * np.linalg.solve(K, Ks), axis=0), 0))
    m2, s2 = gp.predict(Xs, return_std=True)
    np.testing.assert_allclose(m2, mu, rtol=1e-8); np.testing.assert_allclose(s2, sd, rtol=1e-6, atol=1e-9)


def test_best_tie_break_is_earliest_observation():
    vals = {(10.0, 30.0, 60.0): 1.0}
    led = search(lambda p: 1.0, STRATEGY, 'random', 3, 8, 4, 16)  # constant objective -> all ties
    assert led.best['evaluation'] == 1


def _dollar(op, cl, targets, start, stop, bps):
    k = bps / 1e4; sh = np.zeros(op.shape[1]); cash = 1.0; prev = 1.0; out = []
    for i in range(start, stop):
        hv = sh * op[i]; pre = cash + hv.sum(); w = targets(i)
        x = pre if k == 0 else brentq(lambda x: x + k * np.abs(w * x - hv).sum() - pre, pre * (1 - 2 * k), pre, xtol=1e-16, rtol=1e-15)
        cost = k * np.abs(w * x - hv).sum(); cash += (hv - w * x).sum() - cost; sh = w * x / op[i]
        nav = cash + sh @ cl[i]; out.append(nav / prev - 1); prev = nav
    return np.array(out)


@pytest.mark.parametrize('p', [(5.0, 20.0, 75.0), (20.0, 60.0, 65.0), (49.0, 50.0, 50.0), (12.0, 97.0, 58.31)])
def test_strategy_matches_share_cash_engine(p):
    m = Market(generate_stationary(4242, 700))
    ref = m.run(p, 100, 700, 5)
    held = ref.positions.to_numpy()
    mine = _dollar(m.open, m.close, lambda i: held[i - 100] / 4.0, 100, 700, 5)
    np.testing.assert_allclose(ref.daily.net.to_numpy(), mine, atol=1e-12, rtol=0)
    # positions follow the persistence rule from previous-close signals
    f, s, t = int(p[0]), int(p[1]), p[2]
    sf, ss = m.sma[f], m.sma[s]; h = np.zeros(4, bool)
    for i in range(100, 700):
        e = (sf[i - 1] > ss[i - 1]) & (m.close[i - 1] > sf[i - 1]) & (m.rsi[i - 1] < t); x = sf[i - 1] < ss[i - 1]
        h = np.where(h, ~x, e); assert (h == held[i - 100]).all()


def test_vectorized_objective_identity_random_cases():
    rng = np.random.default_rng(9)
    for _ in range(40):
        m = Market(generate_stationary(int(rng.integers(1, 10**6)), 400))
        f = int(rng.integers(5, 50)); s = int(rng.integers(max(f + 1, 20), 101)); p = (float(f), float(s), round(float(rng.uniform(50, 75)), 2))
        lo = int(rng.integers(100, 397)); hi = int(rng.integers(lo + 2, 401)); c = float(rng.choice([0, 5, 10, 100]))
        assert abs(fast_sharpe(m, p, lo, hi, c) - m.run(p, lo, hi, c).objective) < 1e-10


def test_future_prices_cannot_change_past_positions_or_returns():
    fr = generate_stationary(77, 600); base = Market(fr).run((10.0, 40.0, 70.0), 100, 600, 5)
    alt = {a: f.copy() for a, f in fr.items()}
    for f in alt.values():
        f.loc[f.index[350:], ['Open', 'High', 'Low', 'Close']] *= 3.0
    pert = Market(alt).run((10.0, 40.0, 70.0), 100, 600, 5)
    assert base.positions.iloc[:251].equals(pert.positions.iloc[:251])
    np.testing.assert_array_equal(base.daily.net.iloc[:250], pert.daily.net.iloc[:250])


def test_window_starts_from_cash_even_if_signal_state_was_long():
    m = Market(generate_stationary(42001, 1500)); p = (5.0, 100.0, 75.0)
    cont = m.run(p, 100, 1500, 5); win = m.run(p, 1000, 1500, 5)
    assert win.daily.turnover.iloc[0] <= 1.0 + 1e-12
    assert np.isclose(win.daily.net.iloc[0], (m.close[1000] / m.open[1000] - 1) @ win.positions.iloc[0].to_numpy() / 4 * (1 - win.daily.cost.iloc[0]) - win.daily.cost.iloc[0], atol=1e-12)


def test_passive_half_is_not_volatility_matched_but_same_sharpe():
    m = Market(generate_stationary(5, 1500))
    full = _dollar(m.open, m.close, lambda i: np.full(4, .25), 1000, 1500, 5)
    half = _dollar(m.open, m.close, lambda i: np.full(4, .125), 1000, 1500, 5)
    assert abs(sharpe(full) - sharpe(half)) < 0.02 and abs(half.std() / full.std() - 0.5) < 0.01


@pytest.mark.parametrize('bad', ['dup', 'nan', 'neg', 'unaligned', 'envelope'])
def test_contract_fail_fast(bad):
    fr = {a: f[['Open', 'High', 'Low', 'Close']].copy() for a, f in generate_stationary(3, 130).items()}
    f = fr['Asset A']
    if bad == 'dup': fr['Asset A'] = pd.concat([f.iloc[:5], f.iloc[4:]])
    if bad == 'nan': f.iloc[7, 0] = np.nan
    if bad == 'neg': f.iloc[7, 3] = -1
    if bad == 'unaligned': fr['Asset A'] = f.iloc[1:]
    if bad == 'envelope': f.iloc[7, 1] = f.iloc[7, 3] * 0.5
    with pytest.raises(ValueError):
        validate_frames(fr)


def test_generator_has_no_split_dependency():
    a, b = generate_stationary(11, 900), generate_stationary(11, 2400)
    for k in a:
        pd.testing.assert_frame_equal(a[k], b[k].iloc[:900])
