"""Publish the frozen EXP006 research archive."""

from pathlib import Path
import argparse
import hashlib
import shutil
import tempfile

from run_portfolio_statistics_exp006 import (
    snapshots,
    verify_manifest,
)

ROOT = Path("artifacts/portfolio_allocation/EXP006")
STAT = ROOT / "statistical_robustness"
DASH = ROOT / "dashboard"

OUTPUT = Path("docs/research/portfolio_allocation")

REPORT = Path(
    "docs/research/portfolio_allocation/scientific_findings.md"
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, content):
    path.write_text(
        content,
        encoding="utf-8",
        newline="\n",
    )


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()



    output = args.output
    report = args.report
    assert not output.exists()
    assert report.is_file()

    before = snapshots()

    statistical = verify_manifest(
        STAT / "SHA256SUMS.txt", STAT
    )

    dashboard = verify_manifest(
        DASH / "SHA256SUMS.txt", DASH
    )

    assert len(statistical) == 7
    assert len(dashboard) == 13

    with tempfile.TemporaryDirectory(
        dir=output.parent
    ) as temporary:

        staging = Path(temporary) / "archive"
        staging.mkdir()

        directories = [
            "configuration",
            "protocols",
            "economics",
            "statistics",
            "charts",
        ]

        for directory in directories:
            (staging / directory).mkdir()

        def copy(source, directory, name=None):

            source = Path(source)

            target = (
                staging / directory
                / (name or source.name)
            )

            shutil.copyfile(source, target)

            assert sha256(source) == sha256(target)

        for name in [
            "portfolio_allocation_exp006.yaml",
            "portfolio_statistics_exp006.yaml",
            "portfolio_dashboard_exp006.yaml",
        ]:
            copy(Path("configs") / name, "configuration")

        for name in [
            "EXP006_research_protocol.md",
            "EXP006_protocol.sha256",
            "EXP006_statistical_protocol.md",
            "EXP006_statistical_protocol.sha256",
        ]:
            copy(Path("docs/protocols") / name, "protocols")

        for name in [
            "portfolio_metrics.csv",
            "walk_forward_selections.csv",
            "calibration_scores.csv",
            "metadata.json",
        ]:
            copy(ROOT / name, "economics")

        copy(
            ROOT / "SHA256SUMS.txt",
            "economics",
            "SOURCE_SHA256SUMS.txt",
        )

        for name in [
            "hypothesis_tests.csv",
            "primary_hypothesis_tests.csv",
            "fold_metrics.csv",
            "leave_one_fold_out.csv",
            "runtime_summary.csv",
            "metadata.json",
        ]:
            copy(STAT / name, "statistics")

        copy(
            STAT / "SHA256SUMS.txt",
            "statistics",
            "SOURCE_SHA256SUMS.txt",
        )

        charts = sorted(DASH.glob("*.png"))
        assert len(charts) == 12

        for path in charts:
            copy(path, "charts")

        copy(DASH / "metadata.json", "charts")
        copy(DASH / "SHA256SUMS.txt", "charts")

        copy(report, ".", "scientific_findings.md")

        readme = """# EXP006 - Portfolio Allocation Research

**ATR Quant ML | BUILD 013**

## Executive Dashboard

![EXP006 Dashboard](charts/12_executive_research_summary.png)

## Key Results

| Indicator | Result |
|---|---:|
| Net CAGR | 7.42% |
| Net Sharpe | 0.7020 |
| Maximum drawdown | -30.78% |
| Final equity | $694,511 |
| Bootstrap trajectories | 300,000 |
| Statistical evaluations | 162 |
| Significant Sharpe improvements | 0 |
| Final holdout used | No |

## Research Documentation

- [Scientific Findings](scientific_findings.md)
- [Research Protocols](protocols/)
- [Configurations](configuration/)
- [Economic Results](economics/)
- [Statistical Results](statistics/)
- [Research Charts](charts/)
- [Archive Integrity](SHA256SUMS.txt)

## Reproducibility

Daily portfolio histories, candidate allocations and
paired daily returns remain in local research artifacts.

Complete reproduction requires the frozen upstream inputs.

Source manifests may reference omitted local files.
The root manifest covers all published archive files.

Verify the publication from this directory using
`sha256sum -c SHA256SUMS.txt`.

## Research Status

Exploratory research. Not independently validated.

---

*A research project by [Algotradingresearch.com](https://algotradingresearch.com)*
"""

        write(staging / "README.md", readme)
        write(staging / ".gitattributes", "* -text\n")

        files = sorted(
            p for p in staging.rglob("*")
            if p.is_file()
        )

        assert len(files) == 36, len(files)

        manifest = staging / "SHA256SUMS.txt"

        write(
            manifest,
            "".join(
                f"{sha256(p)}  "
                f"{p.relative_to(staging).as_posix()}\n"
                for p in files
            ),
        )

        assert len(
            verify_manifest(manifest, staging)
        ) == 36

        assert snapshots() == before

        assert verify_manifest(
            STAT / "SHA256SUMS.txt", STAT
        ) == statistical

        assert verify_manifest(
            DASH / "SHA256SUMS.txt", DASH
        ) == dashboard

        staging.rename(output)

    print("Published research files: 36")
    print("Published charts: 12")
    print("Publication archive integrity: PASS")
    print("Frozen historical sources: PASS")
    print("STATUS: EXP006 RESEARCH ARCHIVE READY")


if __name__ == "__main__":
    main()
