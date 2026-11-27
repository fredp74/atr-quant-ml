# ATR Quant ML - Experiment 003

## Compact LSTM Architecture

### Research Objective

Investigate whether a smaller recurrent neural network
can improve generalization and risk-adjusted performance.

### Model Configuration

- 69 technical features
- Relative volume feature engineering
- 16 hidden units
- Single LSTM layer
- 30-session input sequence
- 21-session prediction horizon
- Purged walk-forward validation

### Results

| Metric | EXP001 | EXP002 | EXP003 |
|---|---:|---:|---:|
| ROC-AUC | 0.5150 | 0.5173 | 0.5146 |
| Brier Score | 0.2532 | 0.2364 | 0.2340 |
| Log Loss | 0.7010 | 0.6658 | 0.6609 |
| CAGR | 3.40% | 4.07% | 3.91% |
| Maximum Drawdown | -33.20% | -45.14% | -24.62% |
| Sharpe Ratio | 0.3611 | 0.3551 | 0.4458 |
| Market Exposure | 43.64% | 60.28% | 42.23% |

### Equity Curves

![Equity Curves](equity_curves.png)

### Portfolio Drawdowns

![Drawdowns](drawdowns.png)

### Research Conclusion

The compact LSTM achieved the best risk-adjusted
performance among the three tested LSTM configurations.

However, predictive discrimination remained close
to random, and the historical probability benchmark
retained better probabilistic forecast scores.

Trading turnover increased substantially.

Predictive alpha has not been established.

### Next Steps

- Exposure-matched passive benchmarks
- Transaction cost sensitivity
- Multi-seed robustness
- Temporal block bootstrap
- Independent final holdout evaluation

Research simulation only.

Developed by AlgoTradingResearch.
