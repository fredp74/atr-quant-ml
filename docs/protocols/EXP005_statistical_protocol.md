# EXP005 - Regime-Conditioned Statistical Research Protocol

**Project:** ATR Quant ML
**Build:** 012
**Module:** J
**Organization:** AlgoTradingResearch

## Research objective

Evaluate whether the historical economic differences between
EXP004 and its eight benchmarks are statistically distinguishable
from zero within predefined market regimes.

The analysis is exploratory and conditional on frozen historical
strategies, realized returns and previously defined regime labels.

## Historical sample

- 6,824 chronological daily observations.
- February 3, 1995 to March 11, 2022.
- Validation folds 2, 3, 4 and 5.
- Nine frozen economic strategies.
- No independent final holdout access.

## Regime eligibility

The historical minimum sample size is 100 observations.

The inference universe contains:

- Three trend regimes.
- Three volatility regimes.
- Three drawdown regimes.
- Thirteen eligible composite regimes.

Eligibility is determined from historical sample size,
not from observed economic performance.

All other regimes remain available for descriptive reporting.

## Bootstrap methodology

Resample the full chronological dataset before conditioning
on market regimes.

Use identical bootstrap indices for all strategies and regime
labels within each replication.

Methods:

- Non-circular moving block bootstrap.
- Circular stationary bootstrap with geometric block lengths.

Block lengths or expected block lengths:

- 21 observations.
- 63 observations.
- 126 observations.

Use 10,000 replications per configuration.

The primary configuration is stationary bootstrap with an
expected block length of 63 observations.

The remaining configurations are sensitivity analyses.

Historical blocks may cross validation fold boundaries.
This preserves the pooled chronological sample but does not
establish stationarity across model estimation periods.

## Economic accounting

Use archived realized net returns and positions.

Do not recalculate trading decisions, transaction costs,
terminal liquidation or market regime labels.

Bootstrap samples are statistical resamples of realized
observations, not newly simulated trading histories.

## Statistical metrics

For EXP004 relative to each benchmark:

1. Annualized arithmetic mean return difference.
2. Conditional Sharpe ratio difference.
3. Mean daily logarithmic return difference.

Use 252 periods per year, zero risk-free rate and population
standard deviation.

Conditional annualization is a scaling convention and does
not represent an independently investable regime portfolio.

## Statistical inference

Null hypothesis: the paired economic difference equals zero.

Alternative hypothesis: the paired economic difference
does not equal zero.

Use marginal 95% percentile bootstrap confidence intervals.

Use approximate two-sided centered bootstrap p-values
with finite-replication correction.

Report valid and invalid replication counts.

Under the strict inference policy, any undefined replication
prevents formal inference for the affected statistic.

Undefined Sharpe ratios must not be replaced with zero.

## Multiple testing

The primary family contains:

22 regimes x 8 benchmarks x 3 metrics = 528 hypotheses.

Apply Holm correction jointly across this primary family.

Retain untestable hypotheses in the planned family using
a conservative adjustment placeholder of one.

Do not report that placeholder as an estimated raw p-value.

Apply separate Holm corrections to each secondary
bootstrap configuration.

Secondary configurations cannot replace the primary
configuration on the basis of favorable results.

Percentile confidence intervals are marginal,
not simultaneous confidence intervals.

## Temporal stability

Perform descriptive leave-one-fold-out analysis.

Report fold-level observation counts, exposure and
logarithmic return contributions.

Pay particular attention to bear|medium|stress.

The focus regime was identified through earlier exploratory
analysis and is not an independently selected hypothesis.

## Scientific limitations

The bootstrap does not reproduce model training,
strategy selection or regime selection uncertainty.

Local dependence is approximated through block resampling.
Structural breaks and nonstationarity remain possible.

The historical sample has already been examined during
earlier research stages.

Statistical significance cannot establish independent
out-of-sample confirmation or future profitability.

Exposure-matched and volatility-matched ex-post benchmarks
remain retrospective research comparators.

No model retraining, strategy optimization, portfolio
optimization or final holdout access is permitted.

Independent confirmation remains reserved for BUILD 014.

---

*A research project by [Algotradingresearch.com](https://algotradingresearch.com)*
