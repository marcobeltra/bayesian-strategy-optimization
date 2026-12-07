# Quantitative results

All financial evidence is synthetic. The tables below preserve the complete main-study aggregate and paired outcomes. See [methods](METHODS.md), [evidence tables](../final_evidence/tables/) and [technical report](research-technical-report.pdf).

## Results at a glance

| Study (independent units) | Bayesian | Random | Sobol |
|---|---:|---:|---:|
| Branin: median final regret (10 seeds) ↓ | 0.000203 | 1.863433 | 0.868834 |
| Main synthetic experiment: median IS Sharpe (10 paths) ↑ | 1.006 | 0.956 | 0.940 |
| Main synthetic experiment: median OOS Sharpe ↑ | 0.294 | 0.293 | 0.217 |
| Single-path training, 1 × 900: median group-mean OOS Sharpe (10 groups) ↑ | 0.190 | 0.193 | 0.269 |
| Multi-path training, 3 × 900: median group-mean OOS Sharpe ↑ | 0.127 | 0.020 | 0.032 |
| Extended multi-path training, 3 × 1,800: median group-mean OOS Sharpe ↑ | 0.161 | 0.054 | 0.078 |

On Branin, BO wins all ten paired runs, but it costs more wall time. In the main financial study, it wins 6/10 and 7/10 paired holdouts versus random and Sobol respectively; passive and fixed-rule benchmarks remain competitive. Median BO market exposure is 48.5% and beta is 0.494. The exact 50% passive benchmark improves the absolute-return comparison but is not a volatility-matched portfolio. All three robust training designs are reported; additional data did not establish a systematic improvement in holdout generalization.


### Paired results (BO minus comparator)

Median within-unit Sharpe difference (wins/ties/losses); 10 independent units per row. Marginal medians above are descriptive, not paired effects.

**Training**

| Study / arm | random | sobol |
|---|---:|---:|
| B03R / standard | +0.055 (7/0/3) | +0.028 (6/0/4) |
| B03S / multi1800 | +0.031 (8/1/1) | +0.033 (7/1/2) |
| B03S / multi900 | +0.027 (8/1/1) | +0.023 (6/0/4) |
| B03S / single900 | +0.053 (7/0/3) | +0.074 (8/0/2) |

**Holdout**

| Study / arm | random | sobol | fixed | equal_weight |
|---|---:|---:|---:|---:|
| B03R / standard | +0.087 (6/0/4) | +0.077 (7/0/3) | -0.043 (5/0/5) | -0.013 (5/0/5) |
| B03S / multi1800 | +0.036 (5/1/4) | -0.021 (3/1/6) | -0.082 (3/0/7) | -0.222 (2/0/8) |
| B03S / multi900 | +0.022 (6/1/3) | -0.057 (3/0/7) | -0.132 (3/0/7) | -0.235 (2/0/8) |
| B03S / single900 | +0.047 (7/0/3) | -0.009 (4/0/6) | -0.044 (4/0/6) | -0.140 (4/0/6) |

The multi-path arms do not establish OOS superiority over Sobol or simple benchmarks.

![Branin convergence and paired results](../final_evidence/figures/branin_convergence.png)
