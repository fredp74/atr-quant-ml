# ATR Quant ML - Statistical Robustness

Organization: AlgoTradingResearch
Build: 010
Status: Completed research - exploratory
Final holdout: Reserved

## Objective

Quantify statistical uncertainty surrounding the historical
economic performance of EXP001, EXP002 and EXP003.

Evaluate whether observed performance differences against
passive benchmarks are robust to serial dependence,
bootstrap specification and multiple hypothesis testing.

## Research universe

Experiments:

- EXP001: Stanford LSTM
- EXP002: Relative Volume LSTM
- EXP003: Compact LSTM

Benchmarks:

- Buy & Hold
- Exposure Matched
- Volatility Matched

Execution asset: SPY
Evaluation period: 1993-02-01 to 2022-03-11
Observations per return series: 7,332
Reference transaction costs: 7 bps
Annualization factor: 252
Risk-free rate: 0

## Methodology

Paired moving block and stationary bootstrap.

Block sizes:

- 21 trading sessions
- 63 trading sessions
- 126 trading sessions

For stationary bootstrap, block sizes represent
expected block lengths.

Replications per configuration: 10,000
Research configurations: 54
Total comparison replications: 540,000
Confidence level: 95%

Reported confidence intervals are marginal
percentile bootstrap intervals.

Hypothesis tests use approximate centered
bootstrap p-values with two-sided alternatives.

Holm adjustment is applied separately to three
families of 54 hypotheses:

- CAGR difference
- Sharpe ratio difference
- Annualized regression alpha

Beta and annualized mean return differences
are descriptive statistics.

The reference visualization uses stationary
bootstrap with expected block length 63.

## Data integrity

All 12 daily return series passed validation.

Within-experiment asset returns are identical
across the strategy and its benchmarks.

Small cross-experiment asset return differences
were detected and documented separately.

Maximum observed absolute daily return difference:
approximately 2.1072e-6.

The maximum absolute annualized asset CAGR
difference was approximately 0.0002971 bps.

Original experiment-specific returns were retained.
No historical return series was silently overwritten.

The cause of the differences is not conclusively
established by the statistical audit.

See the separate data integrity research archive.

## Computational results

- Completed jobs: 54/54
- Bootstrap comparison replications: 540,000
- Statistical summary rows: 270
- Hypothesis tests: 162
- Invalid statistic replications: 0
- Full execution time: 140.503 seconds
- Throughput: 3,843.34 replications/second

Hardware: NucBox M7
Operating environment: Windows / Python

## Statistical results

No hypothesis was rejected after Holm adjustment.

All 162 adjusted hypothesis conclusions
were inconclusive.

This does not establish strategy equivalence
or prove the absence of an economic edge.

## EXP003 reference results

Stationary bootstrap, expected block length 63.

| Benchmark | CAGR difference | Sharpe difference | Alpha |
|---|---:|---:|---:|
| Buy & Hold | -6.1782 pp | -0.163721 | +1.2602% |
| Exposure Matched | -0.6399 pp | -0.159414 | +1.2816% |
| Volatility Matched | -1.6201 pp | -0.160130 | +1.2780% |

EXP003 alpha against Buy & Hold:

- Observed annualized alpha: +1.2602%
- Marginal 95% CI: [-1.9506%, +4.1691%]
- Positive bootstrap fraction: 77.79%
- Unadjusted p-value: 0.415358
- Holm-adjusted p-value: 1.000000

The positive bootstrap fraction is descriptive
and is not a posterior probability of positive alpha.

## Economic interpretation

EXP003 exhibits the strongest observed
risk-adjusted performance among the three LSTMs.

However, its CAGR and Sharpe ratio remain below
those of its passive comparison benchmarks.

Its estimated market regression alpha is positive
but statistically inconclusive.

Its relatively low market beta does not establish
superior risk-adjusted performance.

Transaction costs and high turnover remain
important economic limitations.

## Limitations

- Historical return resampling is not independent
  out-of-sample validation.
- Bootstrap configurations are dependent.
- Block bootstrap assumes sufficient stability
  of the underlying return-generating process.
- Structural market regime changes may invalidate
  that assumption.
- Benchmark matching is performed ex post.
- Regression alpha is conditional on the comparator
  and is not proof of persistent trading skill.
- Model selection uncertainty is not fully captured.
- Confidence intervals are not simultaneous.
- Holm adjustment controls multiplicity separately
  within each metric family, not across all 162 tests.
- No production trading approval is implied.

## Research decision

Retain EXP003 as an exploratory research candidate.

The next research stage will investigate turnover
reduction, signal hysteresis and persistence.

Future strategy changes must be evaluated using
causal execution, realistic costs and appropriately
matched passive benchmarks.

Parameter selection must not access the reserved
final holdout.

## Reproduction

Run the statistical robustness research engine
using the full profile and the archived configuration.

Generate the statistical research dashboard using:

    python scripts/plot_statistical_robustness.py

The archived CSV files contain the numerical results.
The PNG charts are derived visualizations.

## Final conclusion

No statistically significant trading advantage
has been demonstrated.

BUILD 010 establishes an exploratory statistical
research framework for evaluating future strategy
improvements.

Final holdout remains untouched.
