# ATR Quant ML — Experiment 001

## Objective

Evaluate an LSTM directional forecasting model on the
S&P 500 using purged walk-forward validation.

## Configuration

- Market: S&P 500 (^GSPC)
- Data start: 1980-01-01
- Data end (exclusive): 2026-11-27
- Features: 69 Stanford-inspired technical features
- Forecast horizon: 21 trading sessions
- Sequence length: 60 trading sessions
- Hidden size: 32
- LSTM layers: 2
- Dropout: 0.20
- Walk-forward folds: 5
- Random seed: 42
- Device: CPU

## Dataset

- Labeled observations: 11,401
- Development observations: 10,239
- Out-of-sample CV predictions: 8,530
- Final holdout observations: 1,141
- Final holdout start: 2022-04-11

## Results

| Model | Accuracy | ROC-AUC | Brier Score |
|---|---:|---:|---:|
| Historical | 0.6388 | 0.5000 | 0.2317 |
| Logistic | 0.5692 | 0.4751 | 0.3403 |
| LSTM | 0.5676 | 0.5150 | 0.2532 |

## Findings

The LSTM achieved a higher mean ROC-AUC than logistic
regression, but did not outperform the historical
probability benchmark on Brier score or log loss.

Training and validation losses indicate substantial
overfitting.

No statistically robust predictive edge or trading
profitability has been established.

## Limitations

- Overlapping 21-session prediction targets.
- Non-stationary market features.
- Historical data may be revised by the provider.
- No immutable raw-data snapshot was retained.
- No independent final holdout evaluation performed.

## Status

Research baseline completed.
Final holdout remains reserved.

Developed by AlgoTradingResearch.
