# EXP007 — Reserved Historical Holdout Validation

**ATR Quant ML | BUILD 014**

## 1. Executive summary

EXP007 evaluates a frozen predictive model and a development-selected portfolio allocation on a reserved historical holdout.

A06_frozen achieved a net CAGR of 11.21%, an annualized Sharpe ratio of 0.9726, and a maximum drawdown of -10.48%.

The primary scientific objective was not achieved. Superiority over both Buy & Hold and the development-exposure-matched benchmark was not established.

The LSTM did not demonstrate incremental predictive value on the reserved sample.

## 2. Research design

- Development start: 1980-01-01.
- Reserved holdout boundary: 2022-05-01.
- Evaluation end exclusive: 2026-11-27.
- Prediction instrument: S&P 500 index (^GSPC).
- Execution instrument: SPY.
- Prediction horizon: 21 trading sessions.
- Input features: 69.
- LSTM sequence length: 30 sessions.
- Purged development training and validation.
- Frozen model, scaler and allocation selection.
- No holdout retraining or optimization.

The holdout is retrospectively reserved historical data, not a certified prospective experiment.

## 3. Frozen portfolio allocation

A04_balanced was selected once using the archived development dataset.

| Trend regime | Equity allocation |
|---|---:|
| Bull | 100% |
| Sideways | 50% |
| Bear | 25% |
| Unknown | 0% |

Development-matched exposure: 78.553888%.

A06_frozen is a regime-based allocation strategy that does not depend on LSTM probabilities. It is a single-selection extension of EXP006, not a replication of its adaptive walk-forward process.

## 4. Predictive validation

| Model | Accuracy | Balanced accuracy | ROC AUC | Brier score |
|---|---:|---:|---:|---:|
| lstm | 65.9272% | 49.7323% | 0.460195 | 0.231700 |
| logistic | 65.0399% | 53.3941% | 0.518118 | 0.228678 |
| historical | 66.2822% | 50.0000% | 0.500000 | 0.225238 |
| majority | 66.2822% | 50.0000% | 0.500000 | 0.337178 |

Predictive metrics use only matured labels. Economic evaluation does not require future classification labels to be available.

The observed LSTM AUC is below 0.50. This is descriptive evidence of weak discrimination, not a formal test of below-chance performance.

No probability inversion, threshold adjustment or recalibration was performed.

## 5. Economic validation

Initial capital: USD 100,000. Commission: 5 bps. Slippage: 2 bps. Long-only, no leverage, zero cash remuneration, cold-start execution and terminal liquidation.

| Strategy | CAGR | Volatility | Sharpe | Max drawdown | Exposure | Final equity (USD) |
|---|---:|---:|---:|---:|---:|---:|
| A06_frozen | 11.2112% | 11.6243% | 0.972597 | -10.4784% | 83.6606% | 162,130.77 |
| buy_and_hold | 13.7583% | 16.9770% | 0.844341 | -19.7662% | 100.0000% | 179,717.24 |
| development_exposure_matched | 10.9013% | 13.3360% | 0.842681 | -15.8133% | 78.5539% | 160,086.41 |
| passive_75 | 10.4220% | 12.7327% | 0.842406 | -15.1437% | 75.0000% | 156,963.87 |
| passive_50 | 7.0079% | 8.4885% | 0.840469 | -10.3129% | 50.0000% | 136,072.96 |
| passive_25 | 3.5295% | 4.2442% | 0.838530 | -5.2673% | 25.0000% | 117,086.23 |
| exp004 | 7.2378% | 14.4423% | 0.556241 | -19.7662% | 59.8604% | 137,407.80 |
| exp003_baseline | -0.7727% | 13.1125% | 0.006833 | -25.0697% | 51.3962% | 96,533.85 |

### A06_frozen versus Buy & Hold

- Relative Sharpe improvement: +15.19%.
- Relative volatility reduction: 31.53%.
- Relative drawdown-depth reduction: 46.99%.
- CAGR difference: -2.55 percentage points.

These observed improvements in risk-adjusted performance do not establish statistical superiority.

## 6. Statistical inference

- Primary metric: annualized net Sharpe difference.
- Paired stationary block bootstrap.
- Replications: 50,000.
- Expected block length: 63 sessions.
- Random seed: 42.
- Two-sided centered bootstrap tests.
- Marginal percentile confidence intervals: 95%.
- Holm correction across seven hypotheses.
- Family significance level: 0.05.

| Benchmark | Sharpe delta | CI lower | CI upper | Raw p-value | Holm p-value | Superiority |
|---|---:|---:|---:|---:|---:|---|
| exp003_baseline | +0.965764 | +0.296163 | +1.571012 | 0.003160 | 0.022120 | Established |
| exp004 | +0.416356 | -0.177717 | +0.969458 | 0.155217 | 0.931301 | Not established |
| buy_and_hold | +0.128256 | -0.233767 | +0.431318 | 0.449831 | 1.000000 | Not established |
| passive_25 | +0.134067 | -0.227729 | +0.437177 | 0.430131 | 1.000000 | Not established |
| passive_50 | +0.132128 | -0.229778 | +0.435248 | 0.436311 | 1.000000 | Not established |
| passive_75 | +0.130191 | -0.231722 | +0.433311 | 0.443451 | 1.000000 | Not established |
| development_exposure_matched | +0.129916 | -0.231994 | +0.433027 | 0.444511 | 1.000000 | Not established |

All seven hypotheses were testable. No invalid bootstrap replications were reported.

A06_frozen achieved statistically significant Sharpe superiority over EXP003 under the specified inference procedure.

No statistically significant superiority over the passive benchmarks was established.

**Primary scientific objective: NOT ACHIEVED.**

## 7. Research limitations

- Historical reservation is not prospective validation.
- Original historical data provenance is not certified.
- Market data may contain retrospective vendor revisions.
- Calendar checks do not independently certify vendor completeness.
- The sample covers a limited set of market conditions.
- Overlapping predictive labels are statistically dependent.
- Bootstrap inference is conditional on the frozen strategies.
- Model-selection uncertainty is not fully represented.
- Marginal confidence intervals are not simultaneous intervals.
- Centered bootstrap p-values are approximate.
- Non-rejection does not establish equivalence.
- Rebalancing costs use an approximate proportional-cost convention.
- Terminal liquidation costs are included in net returns.
- Cash earns no interest.
- EXP004 starts from cash without inherited signal state.
- A06 does not establish incremental LSTM value.
- Historical results do not guarantee future profitability.

## 8. Reproducibility and quality assurance

- 1,173 regression tests passed.
- 14 dedicated final-holdout tests passed.
- 74 frozen implementation checksums verified.
- 10 evaluation artifact checksums verified.
- 12 dashboard charts generated at 4800 x 2700 pixels.
- Dashboard resolution: 300 DPI.
- Economic and statistical parity checks passed.
- No holdout recalculation during dashboard generation.
- No bootstrap rerun during dashboard generation.
- Automated image integrity checks passed; manual visual review has not been documented.

## 9. Scientific conclusion

EXP007 provides descriptive evidence that regime-based exposure management can improve observed risk-adjusted performance.

However, the experiment does not establish superiority over the passive benchmarks, persistent alpha, incremental LSTM predictive value, or prospective trading profitability.

The results support further prospective research rather than deployment claims or retrospective optimization of EXP007.

---

*A research project by [Algotradingresearch.com](https://algotradingresearch.com)*
