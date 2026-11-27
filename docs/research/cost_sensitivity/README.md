# ATR Quant ML - BUILD 009

## Transaction Cost Sensitivity Research

Organization: AlgoTradingResearch

## Objective

Evaluate the economic robustness of LSTM trading
strategies under alternative transaction cost assumptions.

## Methodology

- Experiments: EXP001, EXP002, EXP003
- Instrument: SPY
- Observations per strategy: 7332
- Initial capital: USD 100,000
- Reference transaction cost: 7 bps
- Cost scenarios: 0, 1, 2, 5, 7, 10, 20, 50, 100 bps
- Fixed historical trading positions
- Fixed ex-post benchmark allocations
- Total simulations: 108
- Historical reference validations: 12

## Results

| Experiment | CAGR at 0 bps | CAGR at 7 bps |
|---|---:|---:|
| EXP001 | 3.51% | 3.40% |
| EXP002 | 4.25% | 4.07% |
| EXP003 | 4.54% | 3.91% |

All three experiments underperformed the passive
benchmarks in CAGR at every tested transaction cost.

EXP003 displayed the strongest risk-adjusted performance
among the three LSTM experiments at reference costs.

However, its cumulative turnover of 252 makes it
particularly sensitive to execution costs.

Approximately 92.9% of its CAGR shortfall relative to
the exposure-matched benchmark at 7 bps is attributable
to differential modeled transaction costs.

## Research Figures

### CAGR Sensitivity

![CAGR](cagr_sensitivity.png)

### Sharpe Ratio Sensitivity

![Sharpe](sharpe_sensitivity.png)

### Drawdown Sensitivity

![Drawdown](drawdown_sensitivity.png)

### Final Equity Sensitivity

![Equity](equity_sensitivity.png)

## Limitations

- Historical simulation, not live trading.
- Fixed positions across transaction cost scenarios.
- Simplified transaction cost model.
- Benchmark allocations calibrated ex-post.
- No statistical significance established.
- No demonstrated economic alpha.
- No new final holdout evaluation performed.

## Research Conclusion

EXP003 remains a research candidate, not a validated
production trading strategy.

Future research should investigate statistical robustness,
turnover reduction and economically informed signal
generation.

## Next Milestone

BUILD 010 - Statistical Robustness and Block Bootstrap.
