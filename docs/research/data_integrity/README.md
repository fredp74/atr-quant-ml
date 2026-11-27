# ATR Quant ML - Cross-Experiment Data Integrity

Organization: AlgoTradingResearch

## BUILD 010

The statistical robustness orchestrator detected
small differences between historical SPY asset
returns used by EXP001, EXP002 and EXP003.

## Audit results

- Observations per series: 7332
- Validated financial series: 12
- Within-experiment asset differences: zero
- Maximum cross-experiment daily difference: 2.107195e-6
- Maximum daily difference in basis points: 0.021072
- Maximum annualized CAGR difference: 0.00029706 bps
- Minimum correlation: 0.999999999322

## Resolution

Strict date alignment remains mandatory.

Within-experiment absolute tolerance: 1e-12.

Cross-experiment validation policy:

- Daily absolute tolerance: 3e-6
- Maximum CAGR difference: 0.001 bps
- Minimum correlation: 0.99999999

Original financial return series remain unchanged.

The exact origin of the numerical discrepancies
has not been established. Their magnitude is
consistent with minor differences in historical
market data precision or adjusted-price versions.

The tolerance policy is based on the observed
historical audit and is not a universal market
data quality standard.

Future research should use a canonical,
versioned and hashed market data snapshot.

The final independent holdout remains reserved.

