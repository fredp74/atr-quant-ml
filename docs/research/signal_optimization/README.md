# EXP004 — Walk-Forward Signal Optimization

**ATR Quant ML | BUILD 011**

Quantitative Machine Learning Framework for Financial Markets

## Executive Summary

EXP004 investigates whether signal persistence, hysteresis and minimum holding constraints can improve the economic performance of an existing LSTM-based trading strategy without retraining the predictive model.

The optimized policy improves historical returns and reduces turnover relative to EXP003. However, statistically significant outperformance is not established after multiple-testing correction.

![Research Dashboard](charts/01_research_dashboard.png)

## Research Design

| Parameter | Value |
|---|---|
| Source experiment | EXP003 |
| Research experiment | EXP004 |
| Historical observations | 7,332 |
| Paired validation observations | 6,824 |
| Validation start | 1995-02-03 |
| Validation end | 2022-03-11 |
| Validation folds | 4 |
| Calibration method | Expanding window |
| Candidate policies | 384 |
| Calibration evaluations | 1,536 |
| Initial capital | USD 100,000 |
| Commission | 5 bps |
| Slippage | 2 bps |
| Cash yield | 0% |
| Annualization | 252 trading sessions |
| Model retraining | No |
| Final holdout used | No |

The experiment uses archived execution-aligned probabilities and SPY returns. Portfolio state is carried across validation folds, with liquidation only at the final validation boundary.

A one-return gap separates calibration returns from the subsequent validation period.

## Signal Policy Selection

Candidate 143 was selected in all four expanding calibration windows.

| Parameter | Selected value |
|---|---:|
| Entry threshold | 0.60 |
| Separate exit threshold | None |
| Entry confirmation | 2 sessions |
| Exit confirmation | 2 sessions |
| Minimum holding period | 21 sessions |
| Eligible evaluations | 37 |
| Eligibility rate | 2.41% |
| Fallbacks | 0 |

The calibration objective maximizes Sharpe among eligible candidates subject to turnover, CAGR, drawdown and exposure constraints.

Repeated selection is descriptive evidence of policy stability, not four independent confirmations, because the calibration windows overlap.

![Policy Stability](charts/07_policy_stability.png)

## Historical Economic Performance

| Metric | EXP003 | EXP004 |
|---|---:|---:|
| Final equity (USD) | 312,321.24 | 456,537.00 |
| CAGR | 4.2953% | 5.7678% |
| Annualized volatility | 9.8991% | 11.2785% |
| Maximum drawdown | -24.6165% | -23.9208% |
| Sharpe ratio | 0.4746 | 0.5537 |
| Sortino ratio | 0.6542 | 0.7798 |
| Calmar ratio | 0.1745 | 0.2411 |
| Turnover | 214.00 | 114.00 |
| Market exposure | 43.1712% | 49.5604% |

Final equity improves by 46.18%. Cumulative turnover decreases by 46.73%.

The 50% turnover reduction target was not achieved on the validation sample. Market exposure and annualized volatility both increased.

![Equity Curves](charts/02_equity_curves.png)

![Drawdown Comparison](charts/03_drawdown_comparison.png)

![Turnover and Exposure](charts/06_turnover_exposure.png)

## Passive Benchmark Comparison

| Strategy | CAGR | Sharpe | Volatility | Max DD |
|---|---:|---:|---:|---:|
| Buy & Hold SPY | 10.3416% | 0.6107 | 19.1175% | -55.4229% |
| Passive 75% | 8.0028% | 0.6089 | 14.3380% | -44.4436% |
| Volatility Matched Ex Post | 6.4130% | 0.6077 | 11.2784% | -36.4424% |
| EXP004 Optimized | 5.7678% | 0.5537 | 11.2785% | -23.9208% |
| Passive 50% | 5.4894% | 0.6070 | 9.5585% | -31.5982% |
| Exposure Matched Ex Post | 5.4437% | 0.6070 | 9.4745% | -31.3550% |
| Walk-Forward Exposure Ex Ante | 4.4667% | 0.6334 | 7.3233% | -21.4896% |
| EXP003 Baseline | 4.2953% | 0.4746 | 9.8991% | -24.6165% |
| Passive 25% | 2.8165% | 0.6051 | 4.7792% | -16.7954% |

EXP004 exceeds the exposure-matched benchmark in historical CAGR but remains below the volatility-matched benchmark.

All seven passive benchmarks achieve higher historical Sharpe ratios than EXP004.

Exposure-matched and volatility-matched allocations are ex-post diagnostics. The ex-ante benchmark uses calibration-only exposure estimates, but does not exactly match realized validation exposure.

![Annualized Returns](charts/04_annualized_returns.png)

![Sharpe Comparison](charts/05_sharpe_comparison.png)

![Ex-Ante Allocation](charts/08_ex_ante_allocation.png)

![Risk Return](charts/09_risk_return.png)

## Statistical Robustness

| Parameter | Value |
|---|---:|
| Comparators | 8 |
| Bootstrap methods | 2 |
| Block lengths | 21, 63, 126 |
| Configurations | 48 |
| Replications per configuration | 10,000 |
| Total paired replications | 480,000 |
| Statistical summaries | 240 |
| Hypothesis tests | 144 |
| Invalid statistic replications | 0 |
| Significant adjusted hypotheses | 0 |

Moving-block and stationary bootstrap procedures resample paired daily returns to preserve cross-strategy dependence and approximate temporal dependence.

The reference configuration uses stationary bootstrap with an expected block length of 63 trading sessions.

Confidence intervals are marginal percentile intervals, not simultaneous confidence intervals.

### Reference Statistical Results

| Benchmark | Metric | Observed | 95% CI | Raw p | Holm p |
|---|---|---:|---|---:|---:|
| exp003_baseline | alpha | 0.016558 | [-0.002874, 0.037006] | 0.103790 | 1.000000 |
| exp003_baseline | cagr_difference | 0.014725 | [-0.005850, 0.035830] | 0.160784 | 1.000000 |
| exp003_baseline | sharpe_difference | 0.079156 | [-0.119060, 0.269901] | 0.415558 | 1.000000 |
| buy_and_hold | alpha | 0.021847 | [-0.012636, 0.052455] | 0.184382 | 1.000000 |
| buy_and_hold | cagr_difference | -0.045738 | [-0.104031, 0.014239] | 0.125487 | 1.000000 |
| buy_and_hold | sharpe_difference | -0.057008 | [-0.395183, 0.282503] | 0.736326 | 1.000000 |
| passive_25 | alpha | 0.022221 | [-0.012242, 0.052786] | 0.176682 | 1.000000 |
| passive_25 | cagr_difference | 0.029513 | [-0.001230, 0.060095] | 0.059394 | 1.000000 |
| passive_25 | sharpe_difference | -0.051393 | [-0.389329, 0.287949] | 0.758624 | 1.000000 |
| passive_50 | alpha | 0.022096 | [-0.012352, 0.052681] | 0.178882 | 1.000000 |
| passive_50 | cagr_difference | 0.002784 | [-0.031572, 0.036560] | 0.866213 | 1.000000 |
| passive_50 | sharpe_difference | -0.053264 | [-0.391307, 0.286136] | 0.752225 | 1.000000 |
| passive_75 | alpha | 0.021972 | [-0.012468, 0.052568] | 0.181182 | 1.000000 |
| passive_75 | cagr_difference | -0.022350 | [-0.066026, 0.021747] | 0.319368 | 1.000000 |
| passive_75 | sharpe_difference | -0.055136 | [-0.393246, 0.284321] | 0.744526 | 1.000000 |
| exposure_matched | alpha | 0.022099 | [-0.012350, 0.052682] | 0.178782 | 1.000000 |
| exposure_matched | cagr_difference | 0.003241 | [-0.030989, 0.036884] | 0.845815 | 1.000000 |
| exposure_matched | sharpe_difference | -0.053231 | [-0.391273, 0.286168] | 0.752325 | 1.000000 |
| volatility_matched | alpha | 0.022052 | [-0.012391, 0.052640] | 0.179382 | 1.000000 |
| volatility_matched | cagr_difference | -0.006452 | [-0.043540, 0.030340] | 0.728427 | 1.000000 |
| volatility_matched | sharpe_difference | -0.053937 | [-0.392005, 0.285483] | 0.750325 | 1.000000 |
| walk_forward_ex_ante | alpha | 0.022199 | [-0.010491, 0.052328] | 0.161084 | 1.000000 |
| walk_forward_ex_ante | cagr_difference | 0.013011 | [-0.019754, 0.044704] | 0.424458 | 1.000000 |
| walk_forward_ex_ante | sharpe_difference | -0.079695 | [-0.405981, 0.253001] | 0.628937 | 1.000000 |

CAGR differences and annualized alpha are expressed in decimal units. Sharpe differences are dimensionless.

Alpha is comparator-relative and should not automatically be interpreted as market alpha.

![CAGR Inference](charts/10_cagr_forest_plot.png)

![Sharpe Inference](charts/11_sharpe_forest_plot.png)

![Statistical Robustness](charts/12_statistical_heatmap.png)

## Research Limitations

- EXP003 was selected using previously examined historical results.
- EXP004 is exploratory rather than independent confirmatory out-of-sample evidence.
- Expanding calibration windows are dependent.
- Bootstrap inference is conditional on archived strategy returns and does not repeat model training or policy selection.
- Bootstrap configurations and benchmark comparisons are not independent experiments.
- Ex-post benchmarks use realized validation information.
- Transaction costs are modeled assumptions rather than observed execution costs.
- Cash earns no interest in the simulation.
- The final holdout remains unused.

## Conclusion

EXP004 demonstrates that signal engineering can improve the historical economic behavior of an existing LSTM-based trading strategy.

The improvement does not establish statistically significant outperformance or a deployable predictive advantage.

Independent out-of-sample confirmation remains necessary before any deployment decision.

## Software Validation

- 525 regression tests passed.
- Dependency integrity passed.
- Source compilation passed.
- Research archive integrity verified with SHA256.

## Reproducibility

Research configurations, calibration scores, performance summaries, statistical results and execution metadata accompany this report.

The full simulation requires the original frozen research inputs.

```bash
sha256sum -c SHA256SUMS.txt
```

## License

MIT License.

---

*A research project by [Algotradingresearch.com](https://algotradingresearch.com)*
