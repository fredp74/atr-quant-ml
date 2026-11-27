# EXP006 - Walk-Forward Portfolio Allocation

ATR Quant ML - BUILD 013
AlgoTradingResearch.com

## Research objective

Evaluate fractional market/cash allocation using frozen
historical predictions and causal risk estimates.

## Experimental design

- 21 predefined candidate allocation policies.
- Four expanding calibration windows.
- Two-observation calibration return gap.
- Validation folds 2 through 5.
- 6,824 validation observations.
- Selection by net Sharpe, turnover and candidate ID.
- Mean calibration exposure between 10% and 90%.
- Fallback to 50% passive allocation.
- Continuous execution across validation folds.
- No leverage or short selling.
- Zero cash yield.
- Commission: 5 bps.
- Slippage: 2 bps.
- Final liquidation included.

## Candidate families

A01: continuous probability allocation.
A02: threshold-based discrete allocation.
A03: causal volatility targeting.
A04: trend-regime allocation.
A05: probability and volatility hybrid.
A06: adaptive selection among A01-A05 candidates.

A04 uses trend regimes only.
A05 does not explicitly use regime labels.

## Comparisons

Primary strategy: A06 adaptive allocation.

Passive references: 25%, 50%, 75%, and buy-and-hold.

Individual candidate validation results are descriptive.
They must not be used to replace the primary strategy
after observing validation performance.

Statistical inference requires a separate protocol
before formal hypothesis testing.

## Limitations

Historical windows were previously studied.
This experiment is exploratory, not independent
confirmation.

Archived prediction training provenance is not fully
independently verified.

The market index is reconstructed from frozen returns.
It is not a new OHLCV dataset.

No model retraining, new market download, or final
holdout access is permitted.

---

*A research project by [Algotradingresearch.com](https://algotradingresearch.com)*
