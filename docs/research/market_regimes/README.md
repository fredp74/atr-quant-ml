# EXP005 - Market Regime Analysis

**ATR Quant ML | BUILD 012**

## Executive Summary

EXP005 investigates whether the predictive and economic
performance of the existing LSTM research framework varies
across historical market regimes.

The experiment uses frozen predictions and strategy returns.
No predictive model retraining, strategy recalculation,
portfolio optimization or independent holdout evaluation
was performed.

Historical regime-dependent performance differences are
observed, but no statistically significant outperformance
is established after Holm multiple-testing correction.

![Executive Research Summary](charts/24_executive_research_summary.png)

## Research Design

| Parameter | Value |
|---|---:|
| Validation observations | 6,824 |
| Validation period | 1995-02-03 to 2022-03-11 |
| Validation folds | 2, 3, 4, 5 |
| Observations per fold | 1,706 |
| Economic strategies | 9 |
| Minimum regime observations | 100 |
| Eligible regimes | 22 |
| Independent confirmation | No |
| Final holdout used | No |

Market states are reconstructed from frozen historical
SPY returns using lagged information.

The reconstructed index is not a newly downloaded
historical OHLCV series.

## Market Regime Classification

Three market dimensions are investigated:

- Trend: bull, sideways and bear.
- Volatility: low, medium and high.
- Drawdown: normal, correction and stress.

Trend classification uses a 200-session moving average
with a 2% neutral band.

Volatility classification uses a 21-session rolling
annualized volatility estimate, with thresholds of
15% and 25%.

Drawdown classification uses thresholds of 10% and 20%.

The composite classification defines 27 possible states,
of which 26 are observed and 13 satisfy the minimum
sample requirement.

| Trend regime | Observations |
|---|---:|
| Bull | 4,856 |
| Sideways | 764 |
| Bear | 1,204 |

![Market Regime Timeline](charts/01_market_regime_timeline.png)

![Composite Regime Frequency](charts/06_composite_regime_frequency.png)

## Predictive Performance

| Metric | LSTM |
|---|---:|
| Pooled ROC AUC | 0.535094 |
| Within-fold weighted ROC AUC | 0.525701 |
| Accuracy | 63.98% |
| Balanced accuracy | 50.98% |

The historical predictive advantage remains weak.

The pooled AUC includes comparisons across validation
folds. The within-fold estimate restricts comparisons
to observations belonging to the same fold.

| Trend regime | ROC AUC |
|---|---:|
| Bull | 0.490920 |
| Sideways | 0.570335 |
| Bear | 0.624018 |

These differences are descriptive and do not establish
prospective regime-dependent predictive superiority.

![Predictive Performance](charts/09_predictive_performance_by_regime.png)

## Probability Calibration

| Model | Pooled Brier score |
|---|---:|
| Historical probability | 0.229722 |
| Logistic regression | 0.264705 |
| LSTM | 0.231109 |

The LSTM Brier Skill Score relative to historical
probabilities is approximately -0.60%.

The LSTM therefore does not improve global probabilistic
forecast accuracy relative to that reference.

![Probability Reliability](charts/13_probability_reliability.png)

## Economic Performance

All strategies are compared on the same historical
validation observations.

| Strategy | Annualized arithmetic mean | Volatility | Sharpe |
|---|---:|---:|---:|
| EXP004 | 6.25% | 11.28% | 0.5537 |
| EXP003 baseline | 4.70% | 9.90% | 0.4746 |
| Buy & Hold | 11.68% | 19.12% | 0.6107 |
| Passive 25% | 2.89% | 4.78% | 0.6051 |
| Passive 50% | 5.80% | 9.56% | 0.6070 |
| Passive 75% | 8.73% | 14.34% | 0.6089 |
| Exposure matched | 5.75% | 9.47% | 0.6070 |
| Volatility matched | 6.85% | 11.28% | 0.6077 |
| Walk-forward ex ante | 4.64% | 7.32% | 0.6334 |

Annualized arithmetic means are not CAGR.

EXP004 improves historical Sharpe relative to EXP003,
but all seven passive benchmarks exhibit higher
global Sharpe ratios.

Conditional Sharpe ratios use annualized daily statistics
with a zero risk-free rate and population volatility.

Discontinuous regime observations are not treated as
continuous standalone investment histories.

![Economic Performance](charts/16_economic_performance_by_regime.png)

## Return, Risk and Cost Attribution

EXP004 cumulative turnover is 114 compared with 214
for the EXP003 baseline.

The historical cumulative net log-return improvement
is approximately 0.379638.

Approximately 82% of this difference is associated with
gross log-return improvement and 18% with reduced
log transaction-cost drag.

This accounting decomposition is not a causal estimate
of predictive alpha.

![Return Risk Cost Attribution](charts/19_return_risk_cost_attribution.png)

## Statistical Robustness

The statistical protocol uses paired chronological
block bootstrap resampling of archived returns and
regime labels.

| Parameter | Value |
|---|---:|
| Bootstrap methods | Moving and stationary |
| Block lengths | 21, 63, 126 |
| Configurations | 6 |
| Trajectories per configuration | 50,000 |
| Total trajectories | 300,000 |
| Hypotheses per configuration | 528 |
| Statistical evaluations | 3,168 |
| Confidence level | 95% |
| Primary configuration | Stationary, block 63 |

The replication count was increased through a documented
protocol amendment before formal historical inference,
to provide sufficient Monte Carlo p-value resolution.

The primary hypothesis family combines 22 eligible
regimes, eight benchmarks and three metrics:

- Annualized arithmetic mean-return difference.
- Conditional Sharpe difference.
- Mean daily log-return difference.

Holm adjustment is applied across the complete family
of 528 hypotheses within each configuration.

| Primary inference result | Count |
|---|---:|
| Testable, inconclusive | 415 |
| Not testable | 113 |
| Significant outperformance | 0 |
| Significant underperformance | 0 |

Across all six configurations, 2,461 evaluations are
testable and inconclusive, and 707 are not testable.

No adjusted hypothesis is rejected.

Non-rejection does not establish equivalence.

The configurations are dependent sensitivity analyses,
not independent confirmation experiments.

Confidence intervals are marginal percentile intervals.
Bootstrap p-values use approximate centered distributions
with finite-replication correction.

Under the strict inference policy, invalid statistic
replications prevent formal inference for the affected
hypothesis.

![Bootstrap Confidence Intervals](charts/20_bootstrap_confidence_intervals.png)

## Exploratory Composite Regime

The bear / medium-volatility / stress regime is a
post-hoc research focus.

| Metric | Result |
|---|---:|
| Observations | 224 |
| Invested observations | 31 |
| LSTM ROC AUC | 0.831737 |
| LSTM Brier Skill Score | 16.85% |
| EXP004 conditional Sharpe | 1.018109 |
| Primary inconclusive hypotheses | 16 |
| Primary non-testable hypotheses | 8 |

All invested observations and realized EXP004 net
log-return growth in this regime occur in validation
fold 4.

Removing fold 4 leaves no invested observations and
an undefined conditional Sharpe ratio.

The apparent regime advantage is therefore temporally
concentrated and cannot be considered independently
confirmed.

![Leave One Fold Out](charts/22_leave_one_fold_out_stability.png)

## Temporal Stability

Leave-one-fold-out analysis contains 2,112 evaluations,
of which 2,071 have defined statistics.

These diagnostics are descriptive rather than
independent statistical inference.

![Temporal Performance Stability](charts/23_temporal_performance_stability.png)

## Scientific Conclusion

EXP005 establishes a reproducible framework for
regime-conditioned financial machine learning research.

The results identify historical heterogeneity in
predictive performance, probability quality and
economic outcomes.

However:

- Global predictive discrimination remains weak.
- Global Brier skill is negative.
- Passive alternatives retain higher global Sharpe ratios.
- No statistically significant regime-conditioned
  outperformance survives Holm adjustment.
- Selected composite-regime findings are exploratory
  and temporally concentrated.

No independently validated trading advantage has
been demonstrated.

## Limitations

Inference is conditional on archived strategy returns
and historical regime classifications.

Bootstrap resampling does not repeat predictive model
training, policy selection or transaction execution.

Model selection uncertainty is not fully represented.

Historical label maturity was reviewed at source-code
level but is not independently established by complete
historical timestamp provenance.

The reconstructed market index has limited initial
historical context.

The reserved final holdout remains untouched.

## Research Archive

- [Research charts](charts/)
- [Statistical tables](statistics/)
- [Primary hypothesis tests](statistics/primary_hypothesis_tests.csv)
- [Configuration summary](statistics/configuration_summary.csv)
- [Research metadata](statistics/metadata.json)
- [Research configurations](configuration/)
- [Statistical findings](statistical_findings.md)
- [Archive checksums](SHA256SUMS.txt)

The archive preserves results and configurations.
Reproducing the complete experiment requires the
corresponding frozen upstream artifacts.

## Next Research Stage

BUILD 013 will investigate chronological walk-forward
portfolio allocation.

BUILD 014 remains reserved for independent final
holdout validation.

---

*A research project by [Algotradingresearch.com](https://algotradingresearch.com)*
