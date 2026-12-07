# Methods and evidence map

| Study | Design | Independent unit | Records |
|---|---|---|---|
| B02 | Branin, maximize negative function, known global min 5/(4π) | 10 paired seeds | 30 runs, 1,440 calls |
| B03R | Stationary synthetic generator, 100 warmup + 900 training + 500 holdout sessions | 10 paths | 30 runs, 1,440 calls, 84,000 daily rows |
| B03S | 1×900, 3×900, 3×1,800 training; all arms share 3 holdouts per group | 10 independent groups | 90 runs, 4,320 calls, 10,080 underlying training backtests, 180,000 daily rows |

All search methods receive 16 common initial scrambled Sobol observations and a total of 48 unique objective evaluations per run. BO fits a normalized-output Matérn 5/2 ARD GP with fixed physical input scaling; acquisition uses EI (xi=0.01). Continuous Branin permits local refinement; the mixed financial domain scores a feasible rounded pool. Candidate rejection and duplication occur before any call. Failed objective calls abort the run; warnings, timing and fallback are separate ledger fields. Training decisions are frozen before holdout scoring. Earliest observation breaks exact ties. In B03S, one-path training uses the first declared path, but all methods/arms are scored on the same three holdouts, then averaged within each group. The multi-path objective averages per-path net Sharpe.

## Financial model

Four correlated assets, stationary Markov transition P=(1-p)I+p1πᵀ with p=0.01 and stationary regime weights (base .60, stress .10, expansion .20, sideways .10). Diffusion drifts are hypothetical; asset-average stationary drift is 8.5% before the volatility correction to log drift. Separate RNG streams for regimes, overnight and daytime innovations and jump/candle generation. The synthetic business-day index is a labeling convention, not a real exchange calendar. External data adapters must supply already aligned, consistent corporate-action adjustment, calendar and currency; the validator cannot infer those properties.

Entry uses fast SMA > slow SMA, close > fast SMA, RSI < threshold. Exit uses fast SMA < slow SMA. Fast/slow in integer days 5–50/20–100 with fast < slow; RSI threshold 50–75, two decimals. RSI uses exponential smoothing alpha 1/14. Position is long-only, active assets targeted at 1/4 of equity; rest cash, no leverage. Prior close signals execute next open; existing holdings carry overnight return. Each evaluated window starts from cash and keeps causal indicator history; no terminal liquidation. Transaction cost 5 bps on one-way traded notional, solved by contraction in the self-financing accounting. Cash earns zero. Annualized Sharpe = sqrt(252)×mean(net daily returns)/population SD; zero variance assigned zero by convention. Costs at 0 and 10 bps are sensitivity checks with frozen parameters, not retuning.

## Comparisons and diagnostics

- Fixed parameters (20, 60, 65), passive 100% daily equally weighted, cash. Exact passive 50% daily target added post-hoc using identical accounting. The 50% benchmark controls fixed target exposure, not dynamic beta or volatility exactly.
- Beta = OLS slope against same-path net passive 100%; alpha = 252×daily OLS intercept, descriptive, not significant or investable alpha. Return and volatility medians are marginal medians. Paired effects are medians of differences, not differences of medians. IQRs are descriptive. All paths/groups and all robust arms are retained.
- Holdout metrics B03S: average each path metric within group then compute medians across the ten groups. The group mean is not a combined portfolio. No pseudoreplication of daily rows.
- Branin regret measures best observed value minus known optimum. The one-dimensional GP/EI example is pedagogical, not benchmark evidence. Runtime is measured per search under the recorded implementation/hardware; the accelerated B03S objective changes the relative cost of BO, and cross-study timing comparisons are not causal.

## Source records

`research/protocols/` contains the exact frozen JSON protocols, including seed lists, parameters and selection rules. `research/evidence/` contains the original output records, ledger JSONs, daily CSV.GZ and aggregate CSVs. `diagnostics/` has post-hoc outputs, including 20,000 passive-half daily observations. `final_evidence/table_registry.csv` and `figure_registry.csv` map all consolidated values and figures to reproducible code and sources. Reproduce in a separate directory; no observed outcomes are modified for presentation. `supplementary/` preserves prior exploratory results that prompted a design revision, not the original private implementation.

## Independent audit: interpretation limits

The main generator was revised after exploratory results; the multi-path extension and exposure analyses were motivated by observed outcomes. These are exploratory designs, not confirmatory preregistration. Runtime selection freeze was independently instrumented; artifact hashes alone cannot establish chronology. Holdouts immediately follow training without embargo; regimes persist for an expected 111–250 sessions, so IS and OOS are not independent. Windows reset to cash; the audit estimated median absolute Sharpe difference 0.025 versus continuous positions. The single-path arm trains on one of three paths evaluated in the common holdouts, whereas multi-path arms train on all three continuations: differences cannot be attributed causally to data volume alone. The integer rounding rule gives endpoints half the mass of interior values under uniform continuous sampling. Selection-file hashes include timing fields and need not match across replays; compare selected parameters/objectives instead.

The 8.5% drift is hypothetical arithmetic diffusion drift averaged over assets, not historical calibration. Costs are proportional 5 bps on daily traded notional, with no explicit spread/impact; sensitivity 0–10 bps. The passive 50% target is not volatility matching; under zero cash returns proportional scaling leaves Sharpe approximately invariant. GP boundary warnings and failed continuous acquisition refinements are logged, not suppressed. Runtime comparisons are only within experiments and machine-specific.

Independent post-hoc long-path diagnostic (not a new optimization): four 40,000-day paths, 444 grid points, estimated long-run Sharpe IQR 0.376–0.415, maximum 0.436; sampling SD for a fixed-rule 500-day Sharpe 0.813. These are finite Monte Carlo estimates, not true population values or a proof that no signal exists. The main design has no dedicated no-signal control; the family of SMA/RSI rules appears to have very little distinguishable signal under this generator. No reliable OOS superiority or causal claims are supported.
