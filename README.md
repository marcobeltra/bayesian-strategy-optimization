# Bayesian Strategy Optimization

**Sequential optimization · Financial strategy research · Out-of-sample generalization**

Bayesian Strategy Optimization is a standalone Python research project studying whether Gaussian-process Bayesian optimization can improve sample-efficient parameter search for systematic investment strategies—and whether in-sample search gains survive fresh observations. The repository separates optimization mechanics, financial generalization, exposure diagnostics and reproducible evidence. It is not a trading system and does not claim investable alpha.

**Version 1.0.0.** See [validation and release status](docs/RELEASE_STATUS.md) and the [Research & Technical Report (PDF)](docs/research-technical-report.pdf).

[Architecture](#platform-architecture) · [Research coverage](#optimization-and-experimental-coverage) · [Capabilities](#engineering-and-research-capabilities) · [Research notebooks](#research-notebooks) · [Selected results](#selected-research-results) · [Software structure](#software-structure) · [Validation](#validation-and-reproduction)

## Platform architecture

![Platform architecture: frozen protocols, search domains, synthetic inputs, common initialization, iterative GP/EI and baseline search, selection freeze, holdout and evidence archive](docs/assets/platform-architecture.png)

[View the vector diagram](docs/assets/platform-architecture.svg) · [Methods](docs/METHODS.md) · [Validation](docs/VALIDATION.md)

The diagram summarizes the executable research framework. Each run begins with 16 shared Sobol evaluations and continues to 48 unique objective evaluations. The Bayesian method fits a GP and scores candidates with Expected Improvement; the non-adaptive baselines use random or Sobol continuation. Financial parameters are frozen before holdout scoring. No external data platform is required.

## BO at a glance

| 2 | 3 | 4 | 48 | 7,200 |
| :---: | :---: | :---: | :---: | :---: |
| Executed research notebooks | Search methods compared | Financial training designs | Unique objective calls per run | Main-study objective evaluations |

*Bayesian Strategy Optimization · December 2026. Counts refer to the main benchmark and financial studies, including all three extended training arms; post-hoc diagnostics are excluded. Each study/arm uses ten independent seeds, paths or groups.*

## Optimization and experimental coverage

The project spans mathematical benchmarking, surrogate-based search, comparator baselines, synthetic financial objectives, holdout evaluation and reproducible evidence. The financial experiment is intentionally narrower than a general strategy platform.

![BO coverage: mathematical benchmark, search design, surrogate modelling, acquisition logic, comparators, financial objective, robustness and reproducibility](docs/assets/research-coverage.png)

[Full textual coverage](docs/RESEARCH_COVERAGE.md#research-and-methodological-coverage) · [Full-resolution image](docs/assets/research-coverage.png) · [Vector source](docs/assets/research-coverage.svg)

## Engineering and research capabilities

The capability map distinguishes the research questions from the capabilities implemented in the executable BO lab.

![BO capability map: design integrity, sequential optimization, validation and interpretation](docs/assets/engineering-capabilities.png)

[Detailed capabilities in text](docs/RESEARCH_COVERAGE.md#engineering-and-research-capabilities) · [Full-resolution image](docs/assets/engineering-capabilities.png) · [Vector source](docs/assets/engineering-capabilities.svg)

### Engineering design principles

- **Fair comparator budgets.** BO, random and Sobol share the same initial designs and overall evaluation budgets to keep paired comparisons interpretable.
- **Frozen experimental protocols.** Seeds, arms and holdout conventions are frozen before each corresponding experiment. The main financial design was revised after exploratory results, and extensions and diagnostics are explicitly exploratory.
- **Causal financial evaluation.** Strategy accounting uses validated OHLC inputs, self-financing portfolio logic and explicit train/holdout separation.
- **Optimization is not generalization.** Benchmark sample efficiency, in-sample performance and holdout outcomes are analysed separately.
- **Reproducible evidence.** Figures, CSV tables, notebooks, protocols and replay scripts are archived locally and regenerated without external data.

## Research notebooks

| Study | Research question | Notebook |
|---|---|---|
| Optimization engine | How does GP-based BO compare with random and Sobol search under matched budgets? | [Bayesian optimization engine](notebooks/01_bayesian_optimization_engine.ipynb) |
| Financial strategy optimization | Do search gains transfer to a synthetic financial strategy problem with train/holdout evaluation? | [Financial strategy optimization](notebooks/02_financial_strategy_optimization.ipynb) |

The broader evidence archive also contains supplementary diagnostics, robustness extensions and full figure/table registries. These support interpretation but do not change the headline scope of the two notebooks.

## Selected research results

All figures and results below are generated from the Bayesian Strategy Optimization.

### Optimization efficiency

On the Branin benchmark, Bayesian optimization wins all ten paired runs against both comparators. Median final regret is 0.000203 for BO, 1.863433 for random and 0.868834 for Sobol. BO requires more wall time: sample efficiency is not the same as computational efficiency. The continuous search trajectory can vary across numerical environments.

![Branin convergence and regret comparison](final_evidence/figures/branin_convergence.png)

### Financial experiment design and mechanics

The financial research design fixes a causal long-only strategy family, synthetic data-generating process, comparator benchmarks and train/holdout separation. Additional diagnostics clarify how exposure, timing and compounding affect interpretation.

![Financial design and mechanics](final_evidence/figures/financial_design.png)

### Holdout generalization and market exposure

In the main financial study, median training Sharpe is 1.006 for BO, 0.956 for random and 0.940 for Sobol; median holdout Sharpe is 0.294, 0.293 and 0.217. Paired holdout wins are 6/10 and 7/10 versus random and Sobol. Fixed-rule and passive benchmarks remain competitive. Across all three extended training designs, median paired holdout Sharpe differences versus Sobol and the simple benchmarks are negative; more data do not establish systematic generalization gains. These are descriptive synthetic results, not statistically established superiority.

![Paired holdout outcomes](final_evidence/figures/financial_paired_holdout.png)

### Market exposure and risk

Median BO market exposure is 48.5% and median beta is 0.494 in the main experiment. The exact passive 50% target provides a more comparable exposure reference, but is not a volatility-matched portfolio. Paired and marginal comparisons answer different questions; neither establishes alpha.

![Risk and exposure diagnostics](final_evidence/figures/financial_risk_exposure.png)

### Signal quality and parameter selection

An independent post-hoc diagnostic evaluates 444 parameter combinations on four 40,000-session synthetic paths. The long-run grid Sharpe interquartile range (0.376–0.415) is narrow relative to the sampling standard deviation (0.813) of the fixed-rule 500-session Sharpe. These are distinct dispersion measures and finite simulation estimates, not a proof of absent signal.

![Long-path signal diagnostic](supplementary/signal_diagnostic/signal_diagnostic.png)

[Complete quantitative results and paired comparisons](docs/RESULTS.md) · [Robust training outcomes](final_evidence/figures/robust_paired.png) · [GP/EI illustration](final_evidence/figures/gp_ei_illustration.png) · [Computational trade-offs](final_evidence/figures/computational_tradeoffs.png) · [Full research report](docs/research-technical-report.pdf)

## Software structure

| Path | Responsibility |
|---|---|
| [`research/src/bayes_strategy/`](research/src/bayes_strategy/) | Search domains, sequential optimization, synthetic data, accounting logic and robustness objective |
| [`research/tests/`](research/tests/) | Numerical checks, accounting checks and robustness tests |
| [`research/protocols/`](research/protocols/) | Frozen experiment designs and seeds |
| [`research/scripts/`](research/scripts/) | Benchmark, financial, robustness and figure-generation runners |
| [`notebooks/`](notebooks/) | Executed optimization and financial studies |
| [`research/evidence/`](research/evidence/) | Frozen experiment records, ledgers and daily observations |
| [`diagnostics/`](diagnostics/) | Exposure analysis and exact passive-half comparator |
| [`final_evidence/`](final_evidence/) | Vector figures, CSV tables and source registries |
| [`supplementary/`](supplementary/) | Exploratory and post-hoc diagnostics retained outside the headline product |
| [`docs/`](docs/) | Methods, validation and reproduction notes |

## Validation and reproduction

Verify the distributed snapshot before installation with `python scripts/verify_snapshot.py`. The source-only manifest covers code, protocols and documentation; the full manifest also covers saved notebooks and evidence.

Validation is organized by the property being tested, rather than by the number of tests executed.

- **Optimization logic.** Paired benchmarking, domain canonicalization and common-budget orchestration test whether the search methods are compared on equal footing.
- **Financial accounting.** OHLC checks, self-financing portfolio accounting and holdout replay support causal interpretation of the strategy objective.
- **Numerical robustness.** Unit tests, independent oracles and robustness checks challenge the optimization and accounting implementation.
- **Research integrity.** Frozen protocols, archived ledgers, figure registries and replay scripts preserve the evidence trail.
- **Interpretation discipline.** Benchmark regret, in-sample performance, holdout outcomes, exposure and compute cost are reported separately.

### Environment and quickstart

Use Python 3.13.x (tested 3.13.5). In the repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps ./research
python -m pytest -q research/tests
```

Open the notebooks with a Jupyter-compatible editor (e.g. VS Code or JupyterLab installed separately), using the `.venv` interpreter. `python -m ipykernel install --user --name bayes-strategy` can register that interpreter if needed. No API credentials, external data, or connection to another project are required. The package uses scikit-learn for GP regression; search orchestration, EI, candidate handling and portfolio accounting are implemented in the research package. The archived Linux dependency snapshot, `requirements-verified.txt`, is for provenance only; do not install it. Notebook export tools are not required for execution and are intentionally excluded from the standard installation. Jinja2 is explicitly declared for pandas DataFrame.style. See [dependency security and licensing](docs/DEPENDENCIES.md) before installing. An independent AI-assisted review achieved a fresh PyPI installation on Linux Python 3.13.18 and executed both notebooks after adding Jinja2 3.1.6. Both notebooks subsequently executed successfully on Linux Python 3.13.5. The final Windows installation and current dependency advisory scan were not completed; see [validation status](docs/VALIDATION.md).

### Reproduce without altering frozen evidence

The runner validates archived records or reruns the full main study in a new directory outside the repository.

```bash
python reproduce.py --out ../bo-validation --mode validate
python reproduce.py --out ../bo-replay --mode full --workers 4
```

The output directory must not exist. Reconciliation covers all 23 numerical tables and excludes machine-specific timing. Continuous BO on Branin can vary across platforms; the archived median regret is 0.000203 and the independent replay achieved 0.000144, with ten paired wins in both environments. Inspect the complete reconciliation results rather than the exit status alone. The post-hoc signal diagnostic has a separate [reproduction command](supplementary/signal_diagnostic/README.md).

See [Methods](docs/METHODS.md), [Validation](docs/VALIDATION.md), [Release status](docs/RELEASE_STATUS.md), [figure registry](final_evidence/figure_registry.csv) and [table registry](final_evidence/table_registry.csv).

## Scope and limitations

The project uses synthetic paths, one mathematical benchmark, a fixed strategy family and finite evaluation budgets. It is a research study, not an empirical claim about market alpha or live deployment readiness. The main synthetic design was revised after exploratory outcomes; the extensions and post-hoc diagnostics are not confirmatory evidence. The immediate train/holdout split retains regime dependence. Ten independent units per design limit inference. The exposure-matched benchmark uses a fixed target, not exact volatility matching. No live-trading readiness or empirical investment performance is claimed. See [methods and limitations](docs/METHODS.md), [contribution and rights](docs/RIGHTS.md) · [copyright notice](COPYRIGHT.md) and [release status](docs/RELEASE_STATUS.md).
