# ATR Quant ML - Experiment 002

## Relative Volume Feature Engineering

### Research Hypothesis

Relative logarithmic volume features may reduce
the impact of long-term changes in market volume.

### Methodology

- 69 technical features
- 23 momentum features
- 23 volatility features
- 23 relative volume features
- 400-session rolling volume reference
- 21-session prediction horizon
- 60-session LSTM sequence
- 5 purged walk-forward folds
- 8,530 evaluation predictions
- Independent final holdout reserved

### Classification Results

| Metric | EXP001 | EXP002 |
|---|---:|---:|
| Accuracy | 0.5676 | 0.6090 |
| Balanced Accuracy | 0.4920 | 0.4856 |
| ROC-AUC | 0.5150 | 0.5173 |
| Brier Score | 0.2532 | 0.2364 |
| Log Loss | 0.7010 | 0.6658 |

### Financial Results

| Metric | EXP001 | EXP002 |
|---|---:|---:|
| Final Equity | $264,681 | $319,196 |
| CAGR | 3.40% | 4.07% |
| Maximum Drawdown | -33.20% | -45.14% |
| Sharpe Ratio | 0.3611 | 0.3551 |
| Market Exposure | 43.64% | 60.28% |

### Equity Curves

![Equity Curves](equity_curves.png)

### Portfolio Drawdowns

![Drawdowns](drawdowns.png)

### Research Conclusion

Relative volume features improved probabilistic
forecast scores compared with Experiment 001.

However, the LSTM did not outperform the historical
probability benchmark or the passive investment
benchmark.

Higher returns coincided with higher market exposure,
volatility and maximum drawdown.

Predictive trading alpha has not been established.

### Validation

All five evaluation folds matched Experiment 001
in dates, targets and forward returns within tolerance.

34 automated tests passed.

### Next Steps

- Compact LSTM architecture
- Exposure-matched passive benchmark
- Temporal block bootstrap
- Multi-seed robustness evaluation
- Immutable market data snapshots
- Independent final holdout evaluation

Research simulation only.

Developed by AlgoTradingResearch.
