# Research coverage and engineering capabilities

## Research and methodological coverage

- **Mathematical benchmark:** Branin with a known global optimum; paired regret and convergence under identical evaluation budgets.
- **Search design and feasibility:** physical bounds, scaling, canonicalization and rejection of invalid or duplicate candidates; shared scrambled Sobol initialization.
- **Surrogate modelling:** scikit-learn Gaussian-process regression with a normalized-output Matérn 5/2 ARD kernel and fixed input scaling.
- **Acquisition logic:** Expected Improvement, candidate-pool scoring and continuous refinement on Branin; feasible rounded pool in the mixed financial domain.
- **Comparator baselines:** random and Sobol continuation, using identical initial points and budgets; paired comparisons.
- **Synthetic financial objective:** validated four-asset OHLC paths, SMA/RSI rule family, next-open execution, self-financing accounting and net Sharpe objective. No vendor data or live trading.
- **Holdout and robustness:** frozen selections, 500-session holdouts, single-path and multi-path training, paired risk and return comparisons.
- **Reproducibility and evidence:** frozen protocols, ledgers, archived daily observations, two executed notebooks, figures and numerical registries.

Cross-cutting analyses include market exposure, beta, descriptive alpha, transaction-cost sensitivity, compute overhead and an independent post-hoc signal diagnostic.

## Engineering and research capabilities

### 01 / Design integrity

| Research scope | Executable BO lab |
|---|---|
| Expensive objectives, matched budgets, paired units | Protocol JSON, deterministic seeds, canonical search domains and a common evaluation ledger |
| Train/holdout separation, passive comparators, robustness | Causal data and accounting checks; frozen parameters; three extended training arms; archived daily records |

### 02 / Sequential optimization

| Research scope | Executable BO lab |
|---|---|
| Surrogate-guided exploration/exploitation, sample efficiency | GP regression, EI, common Sobol start, feasible candidate ranking, continuous refinement on Branin |
| Non-adaptive counterfactuals | Random and Sobol continuation, matched budgets, paired comparisons |

### 03 / Validation and interpretation

| Research scope | Executable BO lab |
|---|---|
| Does stronger search transfer out of sample? What are the risk and computational trade-offs? | Branin regret; training/holdout Sharpe; paired effects; exposure, beta and cost diagnostics; long-path signal diagnostic |

See [methods](METHODS.md), [validation](VALIDATION.md), [results](RESULTS.md) and the [technical report](research-technical-report.pdf). The graphics are conceptual documentation of the implemented framework, not investment-performance claims.
