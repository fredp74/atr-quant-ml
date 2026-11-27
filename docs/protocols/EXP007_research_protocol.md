# EXP007 - Reserved Historical Holdout Validation

ATR Quant ML | BUILD 014
AlgoTradingResearch.com

## Objective

Evaluate frozen model and portfolio decisions on a
historically reserved period without retrospective
parameter optimization.

## Chronological boundary

- Development starts on 1980-01-01.
- Holdout boundary: 2022-05-01.
- Data end: 2026-11-27, exclusive.
- Historical prediction archive ends on 2022-03-10.
- Prediction horizon: 21 trading sessions.
- All training label endpoints must precede the boundary.
- Inner validation must also use chronological label purging.

## Model

Reuse the EXP003 architecture and hyperparameters.
Train one final model using development observations only.
Fit normalization exclusively on the training partition.
Use development validation for early stopping.
Freeze model weights and normalization before evaluation.

## Portfolio selection

Reuse the EXP006 candidate universe and selection rules.
Select one candidate using the frozen development archive.
Retain the historical two-return calibration gap.
Freeze the selected candidate before holdout evaluation.
Use the existing fallback if no candidate is eligible.

No candidate reselection is permitted during the holdout.
Dynamic allocations remain causal.

A06_frozen is the single-selection extension of EXP006,
not a replication of its four-fold adaptive schedule.

## Economic evaluation

Use SPY as the execution instrument.
Signals must precede execution.
Use the existing open-to-next-open return convention.
Exclude execution returns crossing the holdout boundary.
Require holdout signal dates to be within the holdout.
Use common evaluation dates for all economic strategies.

Initial capital: USD 100000.
Commission: 5 basis points.
Slippage: 2 basis points.
Cash return: zero.
No leverage or short positions.
Start from cash and liquidate at the final observation.

## Benchmarks

- EXP003 baseline
- EXP004 frozen signal policy
- Buy and hold
- Passive 25 percent
- Passive 50 percent
- Passive 75 percent
- Development exposure-matched passive allocation

The exposure-matched benchmark must use the selected
candidate's mean development exposure only.

## Statistical evaluation

Primary endpoint: net annualized Sharpe ratio difference.

Use paired stationary block bootstrap:
- 50000 replications
- Mean block length: 63 observations
- Random seed: 42
- Two-sided centered bootstrap tests
- Marginal 95 percent percentile confidence intervals
- Holm adjustment across seven primary comparisons
- Strict invalid-replication policy

Use identical bootstrap indices for all strategies.

A positive observed difference and Holm-adjusted
p-value below 0.05 are required to establish statistical
superiority against an individual benchmark.

The primary research objective requires superiority
against both buy and hold and the development
exposure-matched benchmark.

CAGR, drawdown, volatility, turnover and other economic
metrics remain secondary descriptive endpoints.

Predictive metrics must use only matured 21-session labels.
Economic evaluation does not require future target labels.

## Research integrity

Archive the downloaded source data and SHA256 checksums.
Preserve existing historical research artifacts.
Freeze implementation and model artifacts before evaluation.
Do not optimize parameters using holdout results.
Publish positive, negative and inconclusive findings.

Original historical source data were not archived.
Complete historical data provenance cannot be certified.
This experiment is a reserved historical evaluation,
not a certified prospective validation.

A06 may select a strategy that does not use LSTM signals.
Portfolio superiority alone cannot establish incremental
predictive value from the LSTM.

## Interpretation

Failure to reject a null hypothesis does not establish
equivalence or absence of an economic effect.

Historical simulation does not establish future profitability.

---

A research project by AlgoTradingResearch.com
