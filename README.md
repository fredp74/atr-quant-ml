# ATR Quant ML

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
![Tests](https://img.shields.io/badge/tests-150%20passed-brightgreen)
![Build](https://img.shields.io/badge/build-010-blue)
![Status](https://img.shields.io/badge/status-research-orange)

A quantitative machine learning research framework for algorithmic
trading, combining financial feature engineering, recurrent neural
networks, walk-forward validation, realistic backtesting and
statistical robustness analysis.

Developed as part of the AlgoTradingResearch ecosystem.

## Why ATR Quant ML?

Predictive accuracy alone does not establish a profitable
trading strategy.

Financial machine learning models must be evaluated against
transaction costs, market exposure, passive alternatives,
statistical uncertainty and realistic execution assumptions.

ATR Quant ML provides a reproducible research environment
designed to investigate these challenges.

The objective is not to maximize historical backtest performance,
but to determine whether a predictive model provides a measurable
and statistically defensible economic advantage.

## Features

### Machine Learning

- Financial time-series feature engineering
- Multi-horizon return and volatility features
- Relative volume normalization
- LSTM neural networks implemented in PyTorch
- Compact recurrent neural network architectures
- Configurable research experiments
- Purged walk-forward validation
- Reserved final holdout

### Backtesting

- Long-only and configurable directional strategies
- Probability-based trading signals
- Transaction commissions and slippage
- Position and exposure analytics
- Portfolio equity curves
- Drawdown analysis
- Turnover measurement
- Passive benchmark comparison

### Risk Analytics

- Compound annual growth rate (CAGR)
- Annualized volatility
- Sharpe ratio
- Sortino ratio
- Calmar ratio
- Maximum drawdown
- Profit factor
- Regression alpha and beta

### Statistical Research

- Paired moving block bootstrap
- Stationary bootstrap
- Percentile confidence intervals
- Approximate centered bootstrap hypothesis tests
- Holm multiple-testing adjustment
- Transaction cost sensitivity analysis
- Cross-experiment data integrity validation
- Parallel research execution
- Reproducible research archives

## Installation

Clone the repository:

```bash
git clone https://github.com/fredp74/atr-quant-ml.git
cd atr-quant-ml
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows using Git Bash:

```bash
source .venv/Scripts/activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install the project:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

Check the environment:

```bash
python -m pip check
```

## Quickstart

Run the automated test suite:

```bash
python -m pytest -q
```

Run the transaction cost sensitivity research:

```bash
python scripts/analyze_transaction_costs.py
```

Run the statistical robustness smoke profile:

```bash
python scripts/analyze_statistical_robustness.py --profile smoke
```

Run the complete statistical research profile:

```bash
python scripts/analyze_statistical_robustness.py \
    --profile full \
    --workers 4 \
    --batch-size 128
```

Generate the statistical research dashboard:

```bash
python scripts/plot_statistical_robustness.py
```

Research scripts require the corresponding upstream experiment
and backtesting artifacts to be available locally.

Archived research results are available under `docs/research/`
without rerunning the complete training pipeline.

## Pipeline Overview

```mermaid
flowchart TD
    A[Historical Market Data] --> B[Financial Feature Engineering]
    B --> C[Purged Walk-Forward Validation]
    C --> D[LSTM Training]
    D --> E[Out-of-Sample Probabilities]
    E --> F[Trading Signal Generation]
    F --> G[Execution and Backtesting]
    G --> H[Risk Analytics]
    G --> I[Passive Benchmarks]
    H --> J[Transaction Cost Sensitivity]
    I --> J
    J --> K[Statistical Robustness]
    K --> L[Research Reports]
```

The final holdout remains reserved for independent evaluation
after the research methodology and strategy parameters have
been finalized.

## Market Data

The initial research program investigates the S&P 500
using historical daily financial data.

| Component | Description |
|---|---|
| Prediction universe | S&P 500 index |
| Execution instrument | SPDR S&P 500 ETF (SPY) |
| Frequency | Daily |
| Prediction horizon | 21 trading sessions |
| Initial feature set | 69 financial features |
| Backtest evaluation period | 1993-02-01 to 2022-03-11 |
| Backtest observations | 7,332 |
| Reference transaction costs | 7 basis points |

The initial feature engineering methodology is inspired by
academic research into LSTM-based stock market prediction.

Subsequent experiments investigate stationary volume features
and more compact neural network architectures.

## Research Experiments

| Experiment | Model | Description |
|---|---|---|
| EXP001 | Stanford LSTM | Initial multi-horizon financial features |
| EXP002 | Relative Volume LSTM | Relative volume feature normalization |
| EXP003 | Compact LSTM | Reduced recurrent model complexity |

### Predictive Performance

| Metric | EXP001 | EXP002 | EXP003 |
|---|---:|---:|---:|
| Accuracy | 56.76% | 60.90% | 62.17% |
| Balanced accuracy | 49.20% | 48.56% | 49.77% |
| ROC AUC | 0.5150 | 0.5173 | 0.5146 |
| Brier score | 0.2532 | 0.2364 | 0.2340 |
| Log loss | 0.7010 | 0.6658 | 0.6609 |

The observed predictive performance remains weak.

Classification accuracy should be interpreted alongside
class imbalance, probability calibration and economic results.

## Economic Performance

Historical backtesting results at the reference transaction
cost of 7 basis points:

| Metric | EXP001 | EXP002 | EXP003 |
|---|---:|---:|---:|
| CAGR | 3.40% | 4.07% | 3.91% |
| Annualized volatility | 10.92% | 14.01% | 9.66% |
| Sharpe ratio | 0.3611 | 0.3551 | 0.4458 |
| Sortino ratio | 0.5069 | 0.4889 | 0.6143 |
| Calmar ratio | 0.1025 | 0.0902 | 0.1589 |
| Maximum drawdown | -33.20% | -45.14% | -24.62% |
| Profit factor | 1.105 | 1.095 | 1.135 |
| Average exposure | 43.64% | 60.28% | 42.23% |
| Cumulative turnover | 44 | 72 | 252 |

EXP003 exhibits the strongest observed risk-adjusted performance
among the three LSTM experiments.

However, this does not establish superiority over passive
investment alternatives.

### Passive Benchmarks

EXP003 compared with passive allocation strategies:

| Strategy | CAGR | Sharpe ratio | Max drawdown |
|---|---:|---:|---:|
| EXP003 Compact LSTM | 3.91% | 0.4458 | -24.62% |
| Buy & Hold | 10.09% | 0.6095 | -55.42% |
| Exposure Matched | 4.55% | 0.6052 | -27.21% |
| Volatility Matched | 5.53% | 0.6059 | -32.61% |

Exposure-matched and volatility-matched benchmarks are
constructed ex post for research diagnostics.

They are not independent, prospectively selected investment
strategies.

### Transaction Cost Sensitivity

EXP003 remains sensitive to execution costs because of its
relatively high turnover.

| Total transaction cost | Final capital |
|---|---:|
| 0 bps | $364,231 |
| 7 bps | $305,309 |
| 20 bps | $219,924 |
| 50 bps | $102,990 |
| 100 bps | $28,936 |

Initial capital: $100,000.

Reducing turnover is a priority for subsequent research.

However, transaction cost reduction alone does not establish
a profitable predictive advantage.

See the complete
[Transaction Cost Sensitivity Report](docs/research/cost_sensitivity/).

## Statistical Robustness

BUILD 010 introduces a paired block bootstrap framework
for evaluating uncertainty in historical strategy performance.

| Research parameter | Value |
|---|---:|
| Experiments | 3 |
| Benchmarks per experiment | 3 |
| Validated return series | 12 |
| Bootstrap methods | 2 |
| Block lengths | 21, 63, 126 |
| Research configurations | 54 |
| Replications per configuration | 10,000 |
| Total comparison replications | 540,000 |
| Confidence level | 95% |
| Statistical summary rows | 270 |
| Hypothesis tests | 162 |
| Invalid statistic replications | 0 |
| Significant findings after Holm | 0 |

Holm adjustment is applied separately to three families
of 54 hypotheses:

- CAGR difference
- Sharpe ratio difference
- Annualized regression alpha

The bootstrap configurations are dependent and do not
represent independent validation experiments.

### EXP003 Statistical Dashboard

![EXP003 Statistical Research Dashboard](docs/research/statistical_robustness/charts/07_exp003_statistical_dashboard.png)

EXP003 exhibits an estimated annualized regression alpha
of approximately +1.26% against Buy & Hold.

The corresponding marginal 95% bootstrap confidence
interval is approximately:

**[-1.95%, +4.17%]**

The estimate is statistically inconclusive.

No statistically significant trading advantage has been
demonstrated after the selected multiple-testing adjustment.

### Research Archives

- [Statistical Robustness Report](docs/research/statistical_robustness/)
- [Statistical Summary](docs/research/statistical_robustness/statistical_summary.csv)
- [Hypothesis Tests](docs/research/statistical_robustness/hypothesis_tests.csv)
- [Bootstrap Diagnostics](docs/research/statistical_robustness/bootstrap_diagnostics.csv)
- [Research Metadata](docs/research/statistical_robustness/research_metadata.json)
- [Cross-Experiment Data Integrity](docs/research/data_integrity/)

Archived research files include SHA-256 checksums
for integrity verification.

## Repository Structure

```text
atr-quant-ml/
├── configs/
├── data/
├── docs/
│   └── research/
│       ├── cost_sensitivity/
│       ├── data_integrity/
│       └── statistical_robustness/
├── examples/
├── notebooks/
├── scripts/
├── src/
│   └── atr_quant_ml/
│       ├── backtesting/
│       └── risk/
├── tests/
├── CHANGELOG.md
├── pyproject.toml
└── README.md
```

The source package contains the reusable research engine.

Configuration files define research experiments.

Scripts orchestrate training, backtesting, statistical
analysis and report generation.

Research documentation preserves numerical results,
methodological decisions and reproducible visualizations.

## Research Roadmap

| Build | Research stage | Status |
|---|---|---|
| 001-008 | Core ML, LSTM, backtesting and benchmarks | Completed |
| 009 | Transaction Cost Sensitivity | Completed |
| 010 | Statistical Robustness and Block Bootstrap | Completed |
| 011 | Turnover Reduction and Signal Hysteresis | Planned |
| 012 | Market Regime Analysis | Planned |
| 013 | Walk-Forward Portfolio Allocation | Planned |
| 014 | Independent Final Holdout Validation | Planned |
| 015 | Research API and Integration | Planned |

The next research stage will investigate signal hysteresis,
signal persistence and minimum holding periods.

Parameter selection must remain chronological and must
not access the reserved final holdout.

## Research Reproducibility

The framework emphasizes:

- Explicit experiment configurations
- Deterministic random seeds
- Chronological validation
- Paired statistical comparisons
- Input data integrity checks
- Source code fingerprints
- Archived numerical results
- SHA-256 research manifests
- Automated regression tests

### Current Validation Status

| Quality indicator | Result |
|---|---|
| Automated tests | 150 passed |
| Dependency validation | Passed |
| Statistical research jobs | 54/54 |
| Archived statistical charts | 7 |
| Statistical archive checksums | 13/13 |
| Final holdout | Reserved |

Reference research environment: NucBox M7, Windows,
Python and parallel NumPy-based statistical processing.

## Known Limitations

- Financial markets are non-stationary.
- Historical relationships may not persist.
- Predictive accuracy does not imply trading profitability.
- Transaction costs may materially reduce returns.
- Historical backtests remain sensitive to model selection.
- Passive benchmark matching is performed ex post.
- Bootstrap inference is conditional on historical returns.
- Bootstrap confidence intervals are not simultaneous.
- Multiple-testing control is applied by metric family.
- Model selection uncertainty is not fully captured.
- Independent final holdout validation remains pending.

ATR Quant ML is an exploratory research framework,
not a validated production trading system.

## License

ATR Quant ML is released under the MIT License.

See [LICENSE](LICENSE) for details.

## Disclaimer

This software is provided for quantitative research and
educational purposes.

Nothing in this repository constitutes investment advice,
a recommendation to trade or a guarantee of future performance.

Historical and simulated results do not guarantee future results.

---

*A research project by [Algotradingresearch.com](https://algotradingresearch.com)*
