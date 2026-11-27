# ATR Quant ML - Passive Benchmark Comparison

## AlgoTradingResearch | Research Build 008

### Objective

Evaluate whether LSTM-based market timing provides
incremental value beyond reduced passive market exposure.

### Methodology

- Instrument: SPY
- Initial capital: USD 100,000
- Daily next-open execution
- Open-to-open returns
- Commission: 5 basis points
- Slippage: 2 basis points
- Long-only exposure
- Cash yield: zero
- Daily rebalanced passive benchmarks
- Terminal portfolio liquidation
- Independent final holdout remains reserved

### EXP003 Results

| Strategy | CAGR | Max Drawdown | Sharpe |
|---|---:|---:|---:|
| Buy & Hold | 10.09% | -55.42% | 0.6095 |
| ATR LSTM | 3.91% | -24.62% | 0.4458 |
| Exposure Matched | 4.55% | -27.21% | 0.6052 |
| Volatility Matched | 5.53% | -32.61% | 0.6059 |

### Research Findings

EXP003 achieved the lowest maximum drawdown and
highest Sharpe ratio among the three LSTM experiments.

However, all three LSTM experiments underperformed
their matched passive benchmarks in CAGR and Sharpe.

EXP003 reduced maximum drawdown by approximately
7.99 percentage points relative to its
volatility-matched benchmark.

This improvement came at the expense of lower
annualized returns and higher trading activity.

### Limitations

Exposure and volatility matching are ex-post
diagnostics, not prospective investment strategies.

Cash earns no interest in these simulations.

Transaction costs are modeled approximations.

The reported results do not establish statistically
significant alpha or live trading profitability.

The development experiments must not be interpreted
as an independent final validation.

### EXP003 Equity Curves

![Equity Curves](EXP003/equity_curves.png)

### EXP003 Drawdowns

![Drawdowns](EXP003/drawdowns.png)

### Next Research Phase

Transaction cost sensitivity and statistical robustness.

---

AlgoTradingResearch

https://algotradingresearch.com/
