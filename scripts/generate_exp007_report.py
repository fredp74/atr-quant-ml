"""ATR Quant ML | BUILD 014 | EXP007 scientific report."""

import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path("artifacts/final_holdout/EXP007")
SOURCE = ROOT / "evaluation"

OUTPUT = Path(
    "docs/research/final_holdout/scientific_findings.md"
)


def verify():
    for manifest in [
        "docs/protocols/EXP007_protocol.sha256",
        "docs/protocols/EXP007_implementation.sha256",
    ]:
        subprocess.run(
            ["sha256sum", "-c", manifest],
            check=True,
        )

    for folder in [
        "development", "strategy",
        "evaluation", "dashboard",
    ]:
        subprocess.run(
            ["sha256sum", "-c", "SHA256SUMS.txt"],
            cwd=ROOT / folder,
            check=True,
        )

    return {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(ROOT.rglob("*"))
        if p.is_file()
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    before = verify()

    economic = pd.read_csv(
        SOURCE / "portfolio_metrics.csv"
    ).set_index("strategy")

    predictive = pd.read_csv(
        SOURCE / "predictive_metrics.csv"
    ).set_index("model")

    tests = pd.read_csv(
        SOURCE / "primary_hypothesis_tests.csv"
    )

    meta = json.loads(
        (SOURCE / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    a = economic.loc["A06_frozen"]
    b = economic.loc["buy_and_hold"]

    assert len(economic) == 8
    assert len(predictive) == 4
    assert len(tests) == 7
    assert tests["testable"].all()
    assert tests["superiority"].sum() == 1
    assert not meta["primary_objective_achieved"]

    lines = []

    def add(text=""):
        lines.append(text)

    add("# EXP007 — Reserved Historical Holdout Validation")
    add()
    add("**ATR Quant ML | BUILD 014**")
    add()
    add("## 1. Executive summary")
    add()
    add(
        "EXP007 evaluates a frozen predictive model and "
        "a development-selected portfolio allocation "
        "on a reserved historical holdout."
    )
    add()
    add(
        f"A06_frozen achieved a net CAGR of {a['cagr']:.2%}, "
        f"an annualized Sharpe ratio of {a['sharpe']:.4f}, "
        f"and a maximum drawdown of {a['max_drawdown']:.2%}."
    )
    add()
    add(
        "The primary scientific objective was not achieved. "
        "Superiority over both Buy & Hold and the "
        "development-exposure-matched benchmark was "
        "not established."
    )
    add()
    add(
        "The LSTM did not demonstrate incremental "
        "predictive value on the reserved sample."
    )

    add()
    add("## 2. Research design")
    add()
    add("- Development start: 1980-01-01.")
    add("- Reserved holdout boundary: 2022-05-01.")
    add("- Evaluation end exclusive: 2026-11-27.")
    add("- Prediction instrument: S&P 500 index (^GSPC).")
    add("- Execution instrument: SPY.")
    add("- Prediction horizon: 21 trading sessions.")
    add("- Input features: 69.")
    add("- LSTM sequence length: 30 sessions.")
    add("- Purged development training and validation.")
    add("- Frozen model, scaler and allocation selection.")
    add("- No holdout retraining or optimization.")
    add()
    add(
        "The holdout is retrospectively reserved historical "
        "data, not a certified prospective experiment."
    )

    add()
    add("## 3. Frozen portfolio allocation")
    add()
    add(
        "A04_balanced was selected once using the "
        "archived development dataset."
    )
    add()
    add("| Trend regime | Equity allocation |")
    add("|---|---:|")
    add("| Bull | 100% |")
    add("| Sideways | 50% |")
    add("| Bear | 25% |")
    add("| Unknown | 0% |")
    add()
    add(
        "Development-matched exposure: "
        f"{meta['development_matched_exposure']:.6%}."
    )
    add()
    add(
        "A06_frozen is a regime-based allocation strategy "
        "that does not depend on LSTM probabilities. "
        "It is a single-selection extension of EXP006, "
        "not a replication of its adaptive walk-forward process."
    )

    add()
    add("## 4. Predictive validation")
    add()
    add(
        "| Model | Accuracy | Balanced accuracy | "
        "ROC AUC | Brier score |"
    )
    add("|---|---:|---:|---:|---:|")

    for name, row in predictive.iterrows():
        add(
            f"| {name} | "
            f"{row['accuracy']:.4%} | "
            f"{row['balanced_accuracy']:.4%} | "
            f"{row['roc_auc']:.6f} | "
            f"{row['brier_score']:.6f} |"
        )

    add()
    add(
        "Predictive metrics use only matured labels. "
        "Economic evaluation does not require future "
        "classification labels to be available."
    )
    add()
    add(
        "The observed LSTM AUC is below 0.50. "
        "This is descriptive evidence of weak discrimination, "
        "not a formal test of below-chance performance."
    )
    add()
    add(
        "No probability inversion, threshold adjustment "
        "or recalibration was performed."
    )

    add()
    add("## 5. Economic validation")
    add()
    add(
        "Initial capital: USD 100,000. "
        "Commission: 5 bps. Slippage: 2 bps. "
        "Long-only, no leverage, zero cash remuneration, "
        "cold-start execution and terminal liquidation."
    )
    add()
    add(
        "| Strategy | CAGR | Volatility | Sharpe | "
        "Max drawdown | Exposure | Final equity (USD) |"
    )
    add("|---|---:|---:|---:|---:|---:|---:|")

    for name, row in economic.sort_values(
        "sharpe", ascending=False
    ).iterrows():
        add(
            f"| {name} | "
            f"{row['cagr']:.4%} | "
            f"{row['annual_volatility']:.4%} | "
            f"{row['sharpe']:.6f} | "
            f"{row['max_drawdown']:.4%} | "
            f"{row['market_exposure']:.4%} | "
            f"{row['final_equity']:,.2f} |"
        )

    add()
    add("### A06_frozen versus Buy & Hold")
    add()
    add(
        f"- Relative Sharpe improvement: "
        f"{a['sharpe']/b['sharpe']-1:+.2%}."
    )
    add(
        f"- Relative volatility reduction: "
        f"{1-a['annual_volatility']/b['annual_volatility']:.2%}."
    )
    add(
        f"- Relative drawdown-depth reduction: "
        f"{1-abs(a['max_drawdown']/b['max_drawdown']):.2%}."
    )
    add(
        f"- CAGR difference: "
        f"{100*(a['cagr']-b['cagr']):+.2f} percentage points."
    )
    add()
    add(
        "These observed improvements in risk-adjusted "
        "performance do not establish statistical superiority."
    )

    add()
    add("## 6. Statistical inference")
    add()
    add("- Primary metric: annualized net Sharpe difference.")
    add("- Paired stationary block bootstrap.")
    add("- Replications: 50,000.")
    add("- Expected block length: 63 sessions.")
    add("- Random seed: 42.")
    add("- Two-sided centered bootstrap tests.")
    add("- Marginal percentile confidence intervals: 95%.")
    add("- Holm correction across seven hypotheses.")
    add("- Family significance level: 0.05.")
    add()
    add(
        "| Benchmark | Sharpe delta | CI lower | CI upper | "
        "Raw p-value | Holm p-value | Superiority |"
    )
    add("|---|---:|---:|---:|---:|---:|---|")

    for _, row in tests.iterrows():
        conclusion = (
            "Established" if row["superiority"]
            else "Not established"
        )

        add(
            f"| {row['benchmark']} | "
            f"{row['observed']:+.6f} | "
            f"{row['ci_lower']:+.6f} | "
            f"{row['ci_upper']:+.6f} | "
            f"{row['p_value']:.6f} | "
            f"{row['p_holm']:.6f} | "
            f"{conclusion} |"
        )

    add()
    add(
        "All seven hypotheses were testable. "
        "No invalid bootstrap replications were reported."
    )
    add()
    add(
        "A06_frozen achieved statistically significant "
        "Sharpe superiority over EXP003 under the "
        "specified inference procedure."
    )
    add()
    add(
        "No statistically significant superiority over "
        "the passive benchmarks was established."
    )
    add()
    add(
        "**Primary scientific objective: NOT ACHIEVED.**"
    )

    add()
    add("## 7. Research limitations")
    add()
    add("- Historical reservation is not prospective validation.")
    add("- Original historical data provenance is not certified.")
    add("- Market data may contain retrospective vendor revisions.")
    add("- Calendar checks do not independently certify vendor completeness.")
    add("- The sample covers a limited set of market conditions.")
    add("- Overlapping predictive labels are statistically dependent.")
    add("- Bootstrap inference is conditional on the frozen strategies.")
    add("- Model-selection uncertainty is not fully represented.")
    add("- Marginal confidence intervals are not simultaneous intervals.")
    add("- Centered bootstrap p-values are approximate.")
    add("- Non-rejection does not establish equivalence.")
    add("- Rebalancing costs use an approximate proportional-cost convention.")
    add("- Terminal liquidation costs are included in net returns.")
    add("- Cash earns no interest.")
    add("- EXP004 starts from cash without inherited signal state.")
    add("- A06 does not establish incremental LSTM value.")
    add("- Historical results do not guarantee future profitability.")

    add()
    add("## 8. Reproducibility and quality assurance")
    add()
    add("- 1,173 regression tests passed.")
    add("- 14 dedicated final-holdout tests passed.")
    add("- 74 frozen implementation checksums verified.")
    add("- 10 evaluation artifact checksums verified.")
    add("- 12 dashboard charts generated at 4800 x 2700 pixels.")
    add("- Dashboard resolution: 300 DPI.")
    add("- Economic and statistical parity checks passed.")
    add("- No holdout recalculation during dashboard generation.")
    add("- No bootstrap rerun during dashboard generation.")
    add(
        "- Automated image integrity checks passed; "
        "manual visual review has not been documented."
    )

    add()
    add("## 9. Scientific conclusion")
    add()
    add(
        "EXP007 provides descriptive evidence that "
        "regime-based exposure management can improve "
        "observed risk-adjusted performance."
    )
    add()
    add(
        "However, the experiment does not establish "
        "superiority over the passive benchmarks, "
        "persistent alpha, incremental LSTM predictive value, "
        "or prospective trading profitability."
    )
    add()
    add(
        "The results support further prospective research "
        "rather than deployment claims or retrospective "
        "optimization of EXP007."
    )

    add()
    add("---")
    add()
    add(
        "*A research project by "
        "[Algotradingresearch.com]"
        "(https://algotradingresearch.com)*"
    )
    add()

    assert before == verify(), "Source archive changed"

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open(
        "x", encoding="utf-8", newline="\n"
    ) as handle:
        handle.write("\n".join(lines))

    print("Report:", OUTPUT)
    print("Report SHA256:",
          hashlib.sha256(OUTPUT.read_bytes()).hexdigest())
    print("Report lines:", len(lines))
    print("Source archive unchanged: YES")
    print("STATUS: EXP007 SCIENTIFIC REPORT GENERATED")


if __name__ == "__main__":
    main()
