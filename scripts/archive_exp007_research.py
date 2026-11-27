"""ATR Quant ML | BUILD 014 | EXP007 research archive."""

import hashlib
import shutil
import subprocess
from pathlib import Path
from generate_exp007_report import verify

ROOT = Path("artifacts/final_holdout/EXP007")
OUT = Path("docs/research/final_holdout")
TMP = OUT.with_name("final_holdout.tmp")
BACKUP = OUT.with_name("final_holdout.report_backup")
REPORT = OUT / "scientific_findings.md"

REPORT_SHA = (
    "3c62f10591c3667288fcfc730bf4810"
    "aac256fa1169faac2853646a8a3a07979"
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert REPORT.is_file()
    assert digest(REPORT) == REPORT_SHA
    assert set(OUT.iterdir()) == {REPORT}
    assert not TMP.exists()
    assert not BACKUP.exists()

    before = verify()
    TMP.mkdir()
    copied = []

    def copy(source, destination):
        source = Path(source)
        target = TMP / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        assert not target.exists()
        shutil.copy2(source, target)
        assert digest(source) == digest(target)
        copied.append((source, target))

    def group(source, destination, names):
        for name in names.split():
            copy(source / name, Path(destination) / name)

    try:
        copy(REPORT, "scientific_findings.md")

        group(Path("configs"), "configuration",
              "final_holdout_exp007.yaml "
              "lstm_exp003.yaml backtest_exp003.yaml "
              "signal_optimization_exp004.yaml "
              "portfolio_allocation_exp006.yaml "
              "market_regimes_exp005.yaml")

        group(Path("docs/protocols"), "protocols",
              "EXP007_research_protocol.md "
              "EXP007_protocol.sha256 "
              "EXP007_implementation.sha256")

        group(ROOT / "development", "development",
              "metadata.json training_history.csv "
              "model/config.json")

        copy(ROOT / "development/SHA256SUMS.txt",
             "development/SOURCE_SHA256SUMS.txt")

        group(ROOT / "strategy", "strategy",
              "calibration_scores.csv frozen_strategy.json "
              "SHA256SUMS.txt")

        group(ROOT / "evaluation", "evaluation",
              "portfolio_metrics.csv predictive_metrics.csv "
              "primary_hypothesis_tests.csv "
              "paired_net_returns.csv metadata.json")

        copy(ROOT / "evaluation/SHA256SUMS.txt",
             "evaluation/SOURCE_SHA256SUMS.txt")

        charts = sorted((ROOT / "dashboard").glob("*.png"))
        assert len(charts) == 12

        for path in charts:
            copy(path, Path("charts") / path.name)

        group(ROOT / "dashboard", "charts",
              "metadata.json SHA256SUMS.txt")

        readme = [
            "# EXP007 - Research Archive",
            "",
            "**ATR Quant ML | BUILD 014**",
            "",
            "Reserved historical holdout validation.",
            "",
            "## Scientific status",
            "",
            "- Primary objective: NOT ACHIEVED.",
            "- Significant Sharpe comparisons: 1 of 7.",
            "- Significant superiority over EXP003 only.",
            "- No established passive benchmark superiority.",
            "- No established incremental LSTM value.",
            "- Not prospective validation.",
            "",
            "## Scientific report",
            "",
            "[Scientific findings](scientific_findings.md)",
            "",
            "## Dashboard",
            "",
            "![Summary](charts/EXP007_01_executive_summary.png)",
            "",
            "![Equity](charts/EXP007_02_equity_curves.png)",
            "",
            "![Bootstrap](charts/EXP007_11_bootstrap_intervals.png)",
            "",
            "## Integrity verification",
            "",
            "Run sha256sum -c SHA256SUMS.txt in this directory.",
            "",
            "The root manifest covers all published files",
            "except the manifest itself.",
            "",
            "Original protocol and SOURCE_SHA256SUMS manifests",
            "document the original source artifacts and paths.",
            "They are not standalone publication manifests.",
            "",
            "Raw OHLCV, individual predictions, daily portfolio",
            "records and binary models remain in local artifacts.",
            "",
            "This archive supports partial reproducibility,",
            "not a standalone end-to-end rerun.",
            "",
            "Automated image integrity checks passed.",
            "Manual visual review has not been documented.",
            "",
            "Historical results do not guarantee profitability.",
            "",
            "---",
            "",
            "*A research project by "
            "[Algotradingresearch.com]"
            "(https://algotradingresearch.com)*",
            "",
        ]

        (TMP / "README.md").write_text(
            "\n".join(readme),
            encoding="utf-8", newline="\n"
        )

        (TMP / ".gitattributes").write_text(
            "* -text\n",
            encoding="utf-8", newline="\n"
        )

        for source, target in copied:
            assert digest(source) == digest(target)

        assert before == verify()
        assert digest(REPORT) == REPORT_SHA

        files = sorted(
            p for p in TMP.rglob("*") if p.is_file()
        )

        assert len(files) == 39, len(files)

        with (TMP / "SHA256SUMS.txt").open(
            "x", encoding="utf-8", newline="\n"
        ) as handle:
            for path in files:
                name = path.relative_to(TMP).as_posix()
                handle.write(f"{digest(path)}  {name}\n")

        subprocess.run(
            ["sha256sum", "-c", "SHA256SUMS.txt"],
            cwd=TMP, check=True
        )

        OUT.rename(BACKUP)

        try:
            TMP.rename(OUT)
        except Exception:
            BACKUP.rename(OUT)
            raise

        shutil.rmtree(BACKUP)

    except Exception:
        if TMP.exists():
            shutil.rmtree(TMP)
        raise

    print("===== ARCHIVE SUMMARY =====")
    print("Manifest entries:", len(files))
    print("Total files:", len(files) + 1)
    print("Charts:", len(charts))
    print("Source artifacts unchanged: YES")
    print("Scientific report unchanged: YES")
    print("Holdout recalculated: NO")
    print("STATUS: EXP007 RESEARCH ARCHIVE GENERATED")


if __name__ == "__main__":
    main()
