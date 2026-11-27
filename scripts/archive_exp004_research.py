"""Archive EXP004 research results for publication."""

import hashlib
import shutil
import tempfile
from pathlib import Path

import pandas as pd


OPT = Path("artifacts/signal_optimization/EXP004")
BENCH = Path("artifacts/signal_benchmarks/EXP004")
STAT = Path(
    "artifacts/signal_statistical_robustness/EXP004/full"
)
DASH = Path("artifacts/signal_dashboard/EXP004")

OUTPUT = Path("docs/research/signal_optimization")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):

    entries = {}

    for line in (root / "SHA256SUMS.txt").read_text(
        encoding="utf-8"
    ).splitlines():

        digest, filename = line.split(maxsplit=1)
        filename = filename.strip()

        if sha256(root / filename) != digest:
            raise ValueError(f"Integrity failure: {filename}")

        entries[filename] = digest

    return entries


def main():

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    sources = {
        root: verify(root)
        for root in [OPT, BENCH, STAT, DASH]
    }

    assert sum(map(len, sources.values())) == 40

    performance = pd.read_csv(
        BENCH / "performance_summary.csv"
    )

    selections = pd.read_csv(
        OPT / "selected_policies.csv"
    )

    scores = pd.read_csv(
        OPT / "calibration_scores.csv"
    )

    tests = pd.read_csv(
        STAT / "hypothesis_tests.csv"
    )

    reference = pd.read_csv(
        STAT / "reference_configuration.csv"
    )

    assert len(performance) == 9
    assert len(selections) == 4
    assert len(scores) == 1536
    assert len(tests) == 144
    assert len(reference) == 40
    assert tests["conclusion"].eq("inconclusive").all()

    metrics = performance.set_index("strategy")

    baseline = metrics.loc["EXP003 Baseline"]
    optimized = metrics.loc["EXP004 Optimized"]

    turnover_reduction = (
        1 - optimized["turnover"] / baseline["turnover"]
    )

    equity_improvement = (
        optimized["final_equity"]
        / baseline["final_equity"] - 1
    )

    eligible = int(scores["eligible"].sum())

    assert eligible == 37
    assert selections["selected_candidate_id"].eq(143).all()

    report = [
        "# EXP004 — Walk-Forward Signal Optimization",
        "",
        "**ATR Quant ML | BUILD 011**",
        "",
        "Quantitative Machine Learning Framework "
        "for Financial Markets",
        "",
        "## Executive Summary",
        "",
        "EXP004 investigates whether signal persistence, "
        "hysteresis and minimum holding constraints can "
        "improve the economic performance of an existing "
        "LSTM-based trading strategy without retraining "
        "the predictive model.",
        "",
        "The optimized policy improves historical returns "
        "and reduces turnover relative to EXP003. However, "
        "statistically significant outperformance is not "
        "established after multiple-testing correction.",
        "",
        "![Research Dashboard]"
        "(charts/01_research_dashboard.png)",
        "",
        "## Research Design",
        "",
        "| Parameter | Value |",
        "|---|---|",
        "| Source experiment | EXP003 |",
        "| Research experiment | EXP004 |",
        "| Historical observations | 7,332 |",
        "| Paired validation observations | 6,824 |",
        "| Validation start | 1995-02-03 |",
        "| Validation end | 2022-03-11 |",
        "| Validation folds | 4 |",
        "| Calibration method | Expanding window |",
        "| Candidate policies | 384 |",
        "| Calibration evaluations | 1,536 |",
        "| Initial capital | USD 100,000 |",
        "| Commission | 5 bps |",
        "| Slippage | 2 bps |",
        "| Cash yield | 0% |",
        "| Annualization | 252 trading sessions |",
        "| Model retraining | No |",
        "| Final holdout used | No |",
        "",
        "The experiment uses archived execution-aligned "
        "probabilities and SPY returns. Portfolio state is "
        "carried across validation folds, with liquidation "
        "only at the final validation boundary.",
        "",
        "A one-return gap separates calibration returns "
        "from the subsequent validation period.",
        "",
        "## Signal Policy Selection",
        "",
        "Candidate 143 was selected in all four expanding "
        "calibration windows.",
        "",
        "| Parameter | Selected value |",
        "|---|---:|",
        "| Entry threshold | 0.60 |",
        "| Separate exit threshold | None |",
        "| Entry confirmation | 2 sessions |",
        "| Exit confirmation | 2 sessions |",
        "| Minimum holding period | 21 sessions |",
        f"| Eligible evaluations | {eligible} |",
        f"| Eligibility rate | {eligible / len(scores):.2%} |",
        "| Fallbacks | 0 |",
        "",
        "The calibration objective maximizes Sharpe among "
        "eligible candidates subject to turnover, CAGR, "
        "drawdown and exposure constraints.",
        "",
        "Repeated selection is descriptive evidence of "
        "policy stability, not four independent confirmations, "
        "because the calibration windows overlap.",
        "",
        "![Policy Stability]"
        "(charts/07_policy_stability.png)",
        "",
        "## Historical Economic Performance",
        "",
        "| Metric | EXP003 | EXP004 |",
        "|---|---:|---:|",
    ]

    fields = [
        ("Final equity (USD)", "final_equity", ",.2f"),
        ("CAGR", "cagr", ".4%"),
        ("Annualized volatility", "annual_volatility", ".4%"),
        ("Maximum drawdown", "max_drawdown", ".4%"),
        ("Sharpe ratio", "sharpe", ".4f"),
        ("Sortino ratio", "sortino", ".4f"),
        ("Calmar ratio", "calmar", ".4f"),
        ("Turnover", "turnover", ".2f"),
        ("Market exposure", "market_exposure", ".4%"),
    ]

    for label, key, fmt in fields:

        report.append(
            f"| {label} | "
            f"{format(baseline[key], fmt)} | "
            f"{format(optimized[key], fmt)} |"
        )

    report.extend([
        "",
        f"Final equity improves by {equity_improvement:.2%}. "
        f"Cumulative turnover decreases by "
        f"{turnover_reduction:.2%}.",
        "",
        "The 50% turnover reduction target was not achieved "
        "on the validation sample. Market exposure and "
        "annualized volatility both increased.",
        "",
        "![Equity Curves](charts/02_equity_curves.png)",
        "",
        "![Drawdown Comparison]"
        "(charts/03_drawdown_comparison.png)",
        "",
        "![Turnover and Exposure]"
        "(charts/06_turnover_exposure.png)",
        "",
        "## Passive Benchmark Comparison",
        "",
        "| Strategy | CAGR | Sharpe | Volatility | Max DD |",
        "|---|---:|---:|---:|---:|",
    ])

    for _, row in performance.sort_values(
        "cagr", ascending=False
    ).iterrows():

        report.append(
            f"| {row['strategy']} | "
            f"{row['cagr']:.4%} | "
            f"{row['sharpe']:.4f} | "
            f"{row['annual_volatility']:.4%} | "
            f"{row['max_drawdown']:.4%} |"
        )

    report.extend([
        "",
        "EXP004 exceeds the exposure-matched benchmark "
        "in historical CAGR but remains below the "
        "volatility-matched benchmark.",
        "",
        "All seven passive benchmarks achieve higher "
        "historical Sharpe ratios than EXP004.",
        "",
        "Exposure-matched and volatility-matched allocations "
        "are ex-post diagnostics. The ex-ante benchmark "
        "uses calibration-only exposure estimates, but "
        "does not exactly match realized validation exposure.",
        "",
        "![Annualized Returns]"
        "(charts/04_annualized_returns.png)",
        "",
        "![Sharpe Comparison]"
        "(charts/05_sharpe_comparison.png)",
        "",
        "![Ex-Ante Allocation]"
        "(charts/08_ex_ante_allocation.png)",
        "",
        "![Risk Return](charts/09_risk_return.png)",
        "",
        "## Statistical Robustness",
        "",
        "| Parameter | Value |",
        "|---|---:|",
        "| Comparators | 8 |",
        "| Bootstrap methods | 2 |",
        "| Block lengths | 21, 63, 126 |",
        "| Configurations | 48 |",
        "| Replications per configuration | 10,000 |",
        "| Total paired replications | 480,000 |",
        "| Statistical summaries | 240 |",
        "| Hypothesis tests | 144 |",
        "| Invalid statistic replications | 0 |",
        "| Significant adjusted hypotheses | 0 |",
        "",
        "Moving-block and stationary bootstrap procedures "
        "resample paired daily returns to preserve "
        "cross-strategy dependence and approximate "
        "temporal dependence.",
        "",
        "The reference configuration uses stationary "
        "bootstrap with an expected block length of "
        "63 trading sessions.",
        "",
        "Confidence intervals are marginal percentile "
        "intervals, not simultaneous confidence intervals.",
        "",
        "### Reference Statistical Results",
        "",
        "| Benchmark | Metric | Observed | 95% CI | "
        "Raw p | Holm p |",
        "|---|---|---:|---|---:|---:|",
    ])

    for _, row in reference.loc[
        reference["metric"].isin([
            "cagr_difference",
            "sharpe_difference",
            "alpha",
        ])
    ].iterrows():

        report.append(
            f"| {row['benchmark']} | "
            f"{row['metric']} | "
            f"{row['observed']:.6f} | "
            f"[{row['ci_lower']:.6f}, "
            f"{row['ci_upper']:.6f}] | "
            f"{row['p_value']:.6f} | "
            f"{row['p_value_holm']:.6f} |"
        )

    report.extend([
        "",
        "CAGR differences and annualized alpha are "
        "expressed in decimal units. Sharpe differences "
        "are dimensionless.",
        "",
        "Alpha is comparator-relative and should not "
        "automatically be interpreted as market alpha.",
        "",
        "![CAGR Inference]"
        "(charts/10_cagr_forest_plot.png)",
        "",
        "![Sharpe Inference]"
        "(charts/11_sharpe_forest_plot.png)",
        "",
        "![Statistical Robustness]"
        "(charts/12_statistical_heatmap.png)",
        "",
        "## Research Limitations",
        "",
        "- EXP003 was selected using previously examined "
        "historical results.",
        "- EXP004 is exploratory rather than independent "
        "confirmatory out-of-sample evidence.",
        "- Expanding calibration windows are dependent.",
        "- Bootstrap inference is conditional on archived "
        "strategy returns and does not repeat model training "
        "or policy selection.",
        "- Bootstrap configurations and benchmark comparisons "
        "are not independent experiments.",
        "- Ex-post benchmarks use realized validation information.",
        "- Transaction costs are modeled assumptions rather "
        "than observed execution costs.",
        "- Cash earns no interest in the simulation.",
        "- The final holdout remains unused.",
        "",
        "## Conclusion",
        "",
        "EXP004 demonstrates that signal engineering can "
        "improve the historical economic behavior of an "
        "existing LSTM-based trading strategy.",
        "",
        "The improvement does not establish statistically "
        "significant outperformance or a deployable "
        "predictive advantage.",
        "",
        "Independent out-of-sample confirmation remains "
        "necessary before any deployment decision.",
        "",
        "## Software Validation",
        "",
        "- 525 regression tests passed.",
        "- Dependency integrity passed.",
        "- Source compilation passed.",
        "- Research archive integrity verified with SHA256.",
        "",
        "## Reproducibility",
        "",
        "Research configurations, calibration scores, "
        "performance summaries, statistical results and "
        "execution metadata accompany this report.",
        "",
        "The full simulation requires the original "
        "frozen research inputs.",
        "",
        "```bash",
        "sha256sum -c SHA256SUMS.txt",
        "```",
        "",
        "## License",
        "",
        "MIT License.",
        "",
        "---",
        "",
        "*A research project by "
        "[Algotradingresearch.com]"
        "(https://algotradingresearch.com)*",
        "",
    ])

    mapping = [
        (OPT, "research_config.yaml", "research_config.yaml"),
        (OPT, "research_metadata.json", "optimization_metadata.json"),
        (OPT, "selected_policies.csv", "selected_policies.csv"),
        (OPT, "calibration_scores.csv", "calibration_scores.csv"),
        (BENCH, "performance_summary.csv", "performance_summary.csv"),
        (BENCH, "benchmark_deltas.csv", "benchmark_deltas.csv"),
        (BENCH, "research_metadata.json", "benchmark_metadata.json"),
        (STAT, "research_config.yaml", "statistical_config.yaml"),
        (STAT, "research_metadata.json", "statistical_metadata.json"),
        (STAT, "bootstrap_summary.csv", "bootstrap_summary.csv"),
        (STAT, "hypothesis_tests.csv", "hypothesis_tests.csv"),
        (STAT, "reference_configuration.csv", "reference_configuration.csv"),
        (STAT, "execution_timings.csv", "execution_timings.csv"),
    ]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        dir=OUTPUT.parent
    ) as temporary:

        stage = Path(temporary) / "archive"
        stage.mkdir()

        charts = stage / "charts"
        charts.mkdir()

        for root, filename, destination in mapping:

            assert filename in sources[root]

            shutil.copy2(
                root / filename,
                stage / destination,
            )

            assert sha256(
                stage / destination
            ) == sources[root][filename]

        for filename, digest in sources[DASH].items():

            assert filename.endswith(".png")

            shutil.copy2(
                DASH / filename,
                charts / filename,
            )

            assert sha256(charts / filename) == digest

        (stage / "README.md").write_bytes(
            "\n".join(report).encode("utf-8")
        )

        # Preserve checksummed bytes across platforms.
        (stage / ".gitattributes").write_bytes(
            b"* -text\n"
        )

        files = sorted(
            path for path in stage.rglob("*")
            if path.is_file()
        )

        assert len(files) == 27

        manifest = "\n".join(
            f"{sha256(path)}  "
            f"{path.relative_to(stage).as_posix()}"
            for path in files
        ) + "\n"

        (stage / "SHA256SUMS.txt").write_bytes(
            manifest.encode("utf-8")
        )

        for root, expected in sources.items():
            assert verify(root) == expected

        assert len(verify(stage)) == 27

        stage.rename(OUTPUT)

    print("\n===== RESEARCH ARCHIVE =====")
    print("Source artifacts verified: 40")
    print("Published files verified: 27")
    print("Charts: 12")
    print("Statistical hypotheses: 144")
    print("Significant hypotheses: 0")
    print("Final holdout used: False")
    print("Output:", OUTPUT)

    print(
        "\nSTATUS: EXP004 SCIENTIFIC ARCHIVE CREATED"
    )


if __name__ == "__main__":
    main()
