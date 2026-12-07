# Independent post-hoc signal diagnostic

Independent AI review (Claude), reproduced by ChatGPT without changing the research engine or frozen parameter selections. Four 40,000-session synthetic paths, 444 grid points, 5 bps; these are finite Monte Carlo estimates, not true population Sharpe ratios. The grid maximum is not a new selected strategy. The diagnostic is exploratory and not a confirmatory test of no signal. No trading recommendation.

From the repository root, after installation:

```bash
python supplementary/signal_diagnostic/a02_generator_dgp.py --repo . --out ../bo-signal-replay
```
