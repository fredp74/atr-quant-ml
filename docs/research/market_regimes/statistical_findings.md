# EXP005 - Statistical Research Findings

ATR Quant ML | BUILD 012
AlgoTradingResearch

## Experimental scope

- Historical observations: 6824
- Strategies: 9
- Eligible regimes: 22
- Primary hypotheses: 528
- Bootstrap configurations: 6
- Replications per configuration: 50000
- Joint bootstrap trajectories: 300000
- Statistical evaluations: 3168
- Leave-one-fold-out evaluations: 2112
- Fold contributions: 792

Primary configuration:
stationary bootstrap, expected block length 63.

The original protocol and Amendment 001 were preserved.

## Statistical results

| Method | Block | Testable | Not testable | Rejected |
|---|---:|---:|---:|---:|
| Moving | 21 | 464 | 64 | 0 |
| Moving | 63 | 400 | 128 | 0 |
| Moving | 126 | 351 | 177 | 0 |
| Stationary | 21 | 464 | 64 | 0 |
| Stationary | 63 | 415 | 113 | 0 |
| Stationary | 126 | 367 | 161 | 0 |
| Total | | 2461 | 707 | 0 |

No hypothesis was rejected after Holm correction
within any of the six configuration-specific families.

The primary configuration contained 415 inconclusive
and 113 non-testable hypotheses.

All testable primary adjusted p-values were 1.0.

Failure to reject does not establish equivalence.

## Inference limitations

All primary non-testable hypotheses occurred in
composite regimes.

The strict invalid-replication policy was preserved.
Undefined statistics were not replaced with zero.

The primary non-testable counts were:

- Annualized mean return delta: 24
- Conditional Sharpe delta: 65
- Mean daily log return delta: 24

Confidence intervals are marginal percentile intervals,
not simultaneous confidence intervals.

The bootstrap is conditional on archived realized
strategy returns and regime labels.

Model selection uncertainty is not incorporated.

## Bear market findings

EXP004 exhibited positive observed conditional Sharpe
differences against all eight benchmarks.

However, all eight primary Sharpe confidence intervals
included zero.

No statistically significant defensive advantage
was established.

## Focus composite regime

Regime: bear|medium|stress

- Observations: 224
- Invested days: 31
- Cash days: 193
- Observed EXP004 Sharpe: approximately 1.018109
- Observed net log return: approximately 0.085993
- Primary inconclusive hypotheses: 16
- Primary non-testable hypotheses: 8

All eight primary Sharpe comparisons contained
1081 invalid bootstrap replications out of 50000.

All EXP004 invested days and net log return
in this regime originated from fold 4.

This concentration limits temporal generalization.

The regime was selected for descriptive investigation
and does not constitute an independently validated
allocation signal.

## Temporal stability

- Evaluations: 2112
- Defined statistics: 2071
- Minimum sample criterion met: 1968
- Preserved signs: 1734

Leave-one-fold-out results are descriptive.
Overlapping retained samples are not independent.

## Computational performance

- BLAS threads: 8
- Total elapsed seconds: 272.956
- Bootstrap trajectories: 300000

## Research conclusion

EXP005 documents regime-dependent predictive and
economic behavior.

It does not establish statistically significant
regime-conditioned outperformance after the
prespecified multiple-testing correction.

No model retraining, strategy recalculation,
portfolio optimization or final holdout access
was performed during the statistical experiment.

The findings remain exploratory.

Independent confirmation is reserved for BUILD 014.

## Implications for BUILD 013

Future walk-forward allocation research should
preserve causal parameter estimation, passive
benchmarks and independent holdout separation.

No regime-specific allocation advantage should
be assumed from EXP005 alone.

---

*A research project by [Algotradingresearch.com](https://algotradingresearch.com)*
