# EXP006 - Walk-Forward Portfolio Allocation

**ATR Quant ML | BUILD 013**

## Executive Summary

EXP006 investigates dynamic long-only portfolio allocation
using frozen LSTM probabilities and causal market indicators.

The primary adaptive strategy achieves a net CAGR of 7.42%,
a Sharpe ratio of 0.7020 and a maximum drawdown of -30.78%.

Historical risk-adjusted performance improves relative to
EXP003 and EXP004, but statistically significant Sharpe
improvement has not been established.

## Research Design

| Parameter | Value |
|---|---:|
| Historical observations | 7,332 |
| Validation observations | 6,824 |
| Validation folds | 4 |
| Allocation candidates | 21 |
| Calibration evaluations | 84 |
| Economic portfolios | 26 |
| Calibration return gap | 2 |
| Initial capital | $100,000 |
| Commission | 5 bps |
| Slippage | 2 bps |
| Cash interest | 0% |
| Leverage | No |
| Short selling | No |
| Model retraining | No |
| Final holdout used | No |

Validation period: 1995-02-03 to 2022-03-11.

Portfolio state remains continuous across validation folds.
Final liquidation is included in net performance.

## Allocation Families

| Family | Description |
|---|---|
| A01 | Continuous probability allocation |
| A02 | Discrete probability allocation |
| A03 | Causal volatility targeting |
| A04 | Trend-regime allocation |
| A05 | Probability and volatility allocation |
| A06 | Adaptive walk-forward selection |

Candidate selection uses calibration net Sharpe,
exposure eligibility constraints and deterministic
turnover and candidate identifier tie-breaking rules.

## Walk-Forward Selection

| Fold | Candidate | Calibration observations |
|---|---|---:|
| 2 | A01_s1 | 506 |
| 3 | A04_moderate | 2,212 |
| 4 | A04_balanced | 3,918 |
| 5 | A04_conservative | 5,624 |

Three of four folds select trend-regime allocation.
Only one selected candidate directly uses LSTM probabilities.

No incremental LSTM-specific economic advantage
has been established.

## Historical Economic Performance

| Metric | A06 Adaptive | Buy & Hold |
|---|---:|---:|
| CAGR | 7.42% | 10.34% |
| Annualized volatility | 11.07% | 19.12% |
| Sharpe ratio | 0.7020 | 0.6107 |
| Maximum drawdown | -30.78% | -55.42% |
| Average exposure | 70.96% | 100.00% |
| Final equity | $694,511 | $1,436,667 |

A06 exhibits approximately 42% lower annualized volatility
and 44% lower maximum drawdown depth than Buy & Hold.

Buy & Hold retains a higher historical CAGR.

The fixed A04_balanced and A04_conservative candidates
achieve descriptive Sharpe ratios of 0.7866 and 0.7851.

These candidates must not replace the primary adaptive
strategy through retrospective selection.

## Statistical Robustness

| Parameter | Result |
|---|---:|
| Bootstrap methods | 2 |
| Block lengths | 21 / 63 / 126 |
| Configurations | 6 |
| Replications per configuration | 50,000 |
| Joint bootstrap trajectories | 300,000 |
| Benchmark comparisons | 9 |
| Hypotheses per configuration | 27 |
| Statistical evaluations | 162 |
| Significant evaluations | 12 |
| Inconclusive evaluations | 150 |
| Untestable evaluations | 0 |
| Significant Sharpe improvements | 0 |

The statistical protocol was frozen after observing
historical economic results and before bootstrap inference.

The primary configuration is stationary bootstrap
with a mean block length of 63 sessions.

Inference uses marginal 95% percentile intervals,
approximate centered two-sided bootstrap tests
and Holm adjustment across 27 hypotheses per configuration.

## Primary Significant Findings

Both significant hypotheses compare A06 with Passive 25%.

| Metric | Observed difference | Holm p-value |
|---|---:|---:|
| CAGR | +4.6027 percentage points | 0.031719 |
| Mean daily log return | +1.74 bps | 0.021060 |

The same two return hypotheses are rejected across
all six bootstrap configurations.

These metrics are mathematically related and the
configurations are not independent confirmations.

A06 has substantially higher exposure than Passive 25%.
Return superiority does not establish alpha.

## Temporal Stability

Leave-one-fold-out analysis preserves 95 of 108
observed difference signs, approximately 87.96%.

| Metric | Signs preserved |
|---|---:|
| CAGR | 33/36 |
| Sharpe | 29/36 |
| Mean daily log return | 33/36 |

These results are descriptive rather than formal inference.

## Methodological Limitations

- Historical validation periods informed previous research.
- Archived probabilities were not independently regenerated.
- Market indicators use a reconstructed causal market index.
- Execution uses approximate proportional transaction costs.
- Recorded daily cost fractions exclude terminal liquidation costs.
- Net returns include terminal liquidation costs.
- Bootstrap inference conditions on archived net returns.
- Costs and strategy selections are not recomputed during resampling.
- Terminal liquidation observations may be repeated or omitted.
- Model training and selection uncertainty are not fully captured.
- Confidence intervals are marginal rather than simultaneous.
- Holm control applies separately within each configuration.
- Matched and ex-ante benchmarks were constructed for EXP004.
- These benchmarks are not specifically matched to A06.
- Non-rejection does not establish equivalence.
- Independent confirmation remains pending.

## Scientific Conclusion

EXP006 demonstrates promising historical portfolio
allocation characteristics.

No statistically demonstrated Sharpe superiority, alpha
or incremental LSTM-specific advantage has been established.

A06 remains the primary adaptive strategy.

BUILD 014 will investigate independent final holdout
validation under a separately frozen research protocol.

## Software Validation

- 1,159 automated tests passed.
- Dependency integrity validated.
- Source compilation validated.
- Historical archive integrity validated.
- 12 research charts generated at 300 DPI.
- Dashboard technical integrity validated.

Independent visual review by the assistant was unavailable.

## Disclaimer

Exploratory quantitative research.
Not a validated production trading system.
Historical performance does not guarantee future results.

---

*A research project by [Algotradingresearch.com](https://algotradingresearch.com)*
