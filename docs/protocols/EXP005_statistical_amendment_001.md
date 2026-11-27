# EXP005 - Statistical Protocol Amendment 001

**Project:** ATR Quant ML
**Build:** 012
**Module:** J.4
**Organization:** AlgoTradingResearch

## Reason for amendment

The original protocol specifies 10,000 bootstrap replications
and a Holm correction across 528 planned hypotheses.

With finite-replication p-value correction, the smallest
attainable raw p-value is 1 / 10,001.

The smallest attainable Holm-adjusted p-value is therefore
528 / 10,001 = approximately 0.052795.

This exceeds the planned significance level of 0.05.

Consequently, statistical rejection is mathematically
impossible under the original replication count.

## Amendment

Increase bootstrap replications from 10,000 to 50,000
for each of the six planned configurations.

The minimum attainable Holm-adjusted p-value becomes
528 / 50,001 = approximately 0.010560.

This makes statistical rejection mathematically possible
without guaranteeing any statistically significant result.

## Computational settings

Use eight BLAS threads, selected from the J.2 numerical
performance benchmark.

Process bootstrap configurations sequentially.

These runtime settings do not change the statistical
estimands or resampling methodology.

## Unchanged methodology

- Frozen historical dataset.
- Nine economic strategies.
- Twenty-two eligible regimes.
- Eight benchmarks.
- Three statistical metrics.
- Six bootstrap configurations.
- Stationary bootstrap with mean block length 63 as primary.
- Seed 42.
- Marginal 95% percentile confidence intervals.
- Two-sided centered bootstrap p-values.
- Holm correction across 528 planned hypotheses.
- Strict invalid-replication policy.
- Descriptive leave-one-fold-out analysis.
- No final holdout access.

## Scientific timing and limitations

This amendment follows the J.2 numerical integration preflight
and precedes the full historical statistical inference.

The amendment is motivated by mathematical p-value resolution,
not by the significance of historical bootstrap results.

The original protocol and its SHA256 manifest remain unchanged.

The research remains exploratory and does not constitute
independent out-of-sample confirmation.

Independent confirmation remains reserved for BUILD 014.

---

*A research project by [Algotradingresearch.com](https://algotradingresearch.com)*
