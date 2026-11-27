# EXP006 - Statistical Robustness Protocol

ATR Quant ML - BUILD 013

## Scope

Exploratory inference on frozen historical net returns.
The economic results were observed before this protocol
was defined. This is not independent confirmation.

## Primary comparison

A06 adaptive allocation versus nine historical benchmarks.

The EXP004 exposure-matched and volatility-matched
references are ex-post references for EXP004, not A06.
The archived walk-forward ex-ante reference was also
constructed for EXP004.

## Statistical design

- Joint chronological block resampling.
- Moving non-circular and stationary circular bootstrap.
- Block sizes 21, 63 and 126.
- 50,000 replications per configuration.
- Primary configuration: stationary, mean block size 63.
- Common resampling indices for all ten portfolios.
- Cross-fold blocks permitted.
- Annualization: 252 observations.
- Population standard deviation.
- Zero risk-free rate.
- CAGR, Sharpe and mean daily log return differences.
- Marginal percentile confidence intervals at 95%.
- Approximate two-sided centered bootstrap p-values.
- Finite simulation correction.
- Holm adjustment across all 27 hypotheses per configuration.
- Untestable hypotheses retained in the Holm family with p=1.
- Any invalid replication makes the corresponding test untestable.

Sensitivity configurations do not provide independent
confirmation or joint error control across configurations.

## Stability

Fold-specific and leave-one-fold-out results are descriptive.
Annualized statistics on retained observations do not
represent continuous calendar-period investment histories.

## Limitations

Inference is conditional on archived realized net returns.
Transaction costs are resampled, not recomputed.
Terminal liquidation observations can be repeated or omitted.
Model and allocation selection uncertainty is not resampled.
CAGR and mean log return are mathematically related.
Non-rejection does not establish equivalence.

No strategy recalculation, model retraining, portfolio
optimization or final holdout access is permitted.

---

*A research project by [Algotradingresearch.com](https://algotradingresearch.com)*
