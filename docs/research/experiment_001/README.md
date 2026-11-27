# ATR Quant ML — Experiment 001

## Financial Backtesting Results

- Instrument: SPY
- Initial capital: USD 100,000
- Trading sessions: 7,332
- Execution: next market open
- Commission: 5 bps
- Slippage: 2 bps
- Strategy: Long/Cash

| Strategy | Final Equity | CAGR | Max Drawdown | Sharpe |
|---|---:|---:|---:|---:|
| Buy & Hold | $1,638,883 | 10.09% | -55.42% | 0.610 |
| Historical | $1,638,883 | 10.09% | -55.42% | 0.610 |
| Logistic | $605,257 | 6.38% | -54.62% | 0.478 |
| ATR LSTM | $264,681 | 3.40% | -33.20% | 0.361 |

## Equity Curves

![Equity Curves](equity_curves.png)

## Portfolio Drawdowns

![Drawdowns](drawdowns.png)

## Research Findings

The LSTM reduced absolute volatility and drawdown,
but underperformed Buy & Hold in absolute and
risk-adjusted returns.

Average LSTM market exposure was 43.64%.

The reduction in risk does not establish predictive
market timing ability.

The independent final holdout remains unevaluated.

## Disclaimer

Research simulation only.
No evidence of future profitability has been established.

Developed by AlgoTradingResearch.
