"""Immutable registry of approved research resources."""

from dataclasses import dataclass
from pathlib import PurePosixPath
from types import MappingProxyType

from atr_quant_ml.api.schemas import ExperimentSummary


@dataclass(frozen=True, slots=True)
class ExperimentDefinition:
    experiment_id: str
    build: str
    title: str
    archive: str
    inference_scope: str
    description: str
    limitations: tuple[str, ...]
    datasets: tuple[str, ...]
    charts: tuple[str, ...]
    metadata: tuple[str, ...]
    metrics: str | None
    statistics: str
    prospective_validation: bool = False

    def summary(self) -> ExperimentSummary:
        return ExperimentSummary(
            experiment_id=self.experiment_id,
            build=self.build,
            title=self.title,
            archive=self.archive,
            inference_scope=self.inference_scope,
            prospective_validation=self.prospective_validation,
            dataset_count=len(self.datasets),
            chart_count=len(self.charts),
        )

    def dataset_path(self, name: str) -> str:
        return self._lookup(name, self.datasets)

    def chart_path(self, name: str) -> str:
        return self._lookup(name, self.charts)

    @staticmethod
    def _lookup(name: str, resources: tuple[str, ...]) -> str:
        for resource in resources:
            if PurePosixPath(resource).stem == name:
                return resource

        raise KeyError("Unknown research resource")


def chart_paths(*names: str) -> tuple[str, ...]:
    return tuple(f"charts/{name}.png" for name in names)


EXPERIMENTS = (
    ExperimentDefinition(
        experiment_id="EXP003-ROBUSTNESS",
        build="010",
        title="Statistical Robustness",
        archive="statistical_robustness",
        inference_scope="exploratory_conditional",
        description=(
            "Block bootstrap statistical robustness "
            "analysis of EXP003."
        ),
        limitations=(
            "Exploratory conditional inference.",
            "Includes ex-post benchmarks.",
            "No independent final holdout validation.",
        ),
        datasets=(
            "bootstrap_diagnostics.csv",
            "hypothesis_tests.csv",
            "statistical_summary.csv",
        ),
        charts=chart_paths(
            "01_cagr_difference_forest",
            "02_sharpe_difference_forest",
            "03_alpha_forest",
            "04_beta_forest",
            "05_holm_pvalue_heatmap",
            "06_exp003_bootstrap_sensitivity",
            "07_exp003_statistical_dashboard",
        ),
        metadata=("research_metadata.json",),
        metrics=None,
        statistics="hypothesis_tests.csv",
    ),
    ExperimentDefinition(
        experiment_id="EXP004",
        build="011",
        title="Signal Optimization",
        archive="signal_optimization",
        inference_scope="exploratory",
        description=(
            "Walk-forward signal hysteresis and "
            "turnover reduction research."
        ),
        limitations=(
            "Exploratory historical evaluation.",
            "Selection bias is not adjusted.",
            "Final holdout was not used.",
        ),
        datasets=(
            "benchmark_deltas.csv",
            "bootstrap_summary.csv",
            "calibration_scores.csv",
            "execution_timings.csv",
            "hypothesis_tests.csv",
            "performance_summary.csv",
            "reference_configuration.csv",
            "selected_policies.csv",
        ),
        charts=chart_paths(
            "01_research_dashboard",
            "02_equity_curves",
            "03_drawdown_comparison",
            "04_annualized_returns",
            "05_sharpe_comparison",
            "06_turnover_exposure",
            "07_policy_stability",
            "08_ex_ante_allocation",
            "09_risk_return",
            "10_cagr_forest_plot",
            "11_sharpe_forest_plot",
            "12_statistical_heatmap",
        ),
        metadata=(
            "benchmark_metadata.json",
            "optimization_metadata.json",
            "statistical_metadata.json",
        ),
        metrics="performance_summary.csv",
        statistics="hypothesis_tests.csv",
    ),
    ExperimentDefinition(
        experiment_id="EXP005",
        build="012",
        title="Market Regime Analysis",
        archive="market_regimes",
        inference_scope="exploratory",
        description=(
            "Predictive and economic performance "
            "across historical market regimes."
        ),
        limitations=(
            "Historical exploratory regime analysis.",
            "Some hypotheses are not testable.",
            "No statistically established superiority.",
        ),
        datasets=(
            "statistics/bootstrap_inference.csv",
            "statistics/configuration_summary.csv",
            "statistics/fold_contributions.csv",
            "statistics/hypothesis_tests.csv",
            "statistics/hypothesis_universe.csv",
            "statistics/leave_one_fold_out.csv",
            "statistics/primary_hypothesis_tests.csv",
            "statistics/runtime_summary.csv",
        ),
        charts=chart_paths(
            "01_market_regime_timeline",
            "02_trend_regime_classification",
            "03_rolling_volatility_regimes",
            "04_market_drawdown_regimes",
            "05_regime_distribution",
            "06_composite_regime_frequency",
            "07_regime_transition_matrices",
            "08_regime_episode_duration",
            "09_predictive_performance_by_regime",
            "10_classification_performance_by_regime",
            "11_roc_curves_by_market_regime",
            "12_predictive_performance_by_fold",
            "13_probability_reliability",
            "14_regime_calibration",
            "15_probability_distribution",
            "16_economic_performance_by_regime",
            "17_composite_regime_economic_performance",
            "18_benchmark_relative_performance",
            "19_return_risk_cost_attribution",
            "20_bootstrap_confidence_intervals",
            "21_statistical_significance",
            "22_leave_one_fold_out_stability",
            "23_temporal_performance_stability",
            "24_executive_research_summary",
        ),
        metadata=("statistics/metadata.json",),
        metrics=None,
        statistics=(
            "statistics/primary_hypothesis_tests.csv"
        ),
    ),
    ExperimentDefinition(
        experiment_id="EXP006",
        build="013",
        title="Walk-Forward Portfolio Allocation",
        archive="portfolio_allocation",
        inference_scope="exploratory",
        description=(
            "Walk-forward dynamic portfolio "
            "allocation and statistical robustness."
        ),
        limitations=(
            "Historical exploratory evaluation.",
            "Sharpe superiority was not established.",
            "Incremental LSTM value was not established.",
        ),
        datasets=(
            "economics/calibration_scores.csv",
            "economics/portfolio_metrics.csv",
            "economics/walk_forward_selections.csv",
            "statistics/fold_metrics.csv",
            "statistics/hypothesis_tests.csv",
            "statistics/leave_one_fold_out.csv",
            "statistics/primary_hypothesis_tests.csv",
            "statistics/runtime_summary.csv",
        ),
        charts=chart_paths(
            "01_portfolio_equity_curves",
            "02_portfolio_drawdown_analysis",
            "03_dynamic_market_exposure",
            "04_risk_return_comparison",
            "05_allocation_family_performance",
            "06_walk_forward_strategy_selection",
            "07_turnover_transaction_costs",
            "08_fold_performance_stability",
            "09_bootstrap_confidence_intervals",
            "10_statistical_significance_holm",
            "11_leave_one_fold_out_stability",
            "12_executive_research_summary",
        ),
        metadata=(
            "economics/metadata.json",
            "statistics/metadata.json",
            "charts/metadata.json",
        ),
        metrics="economics/portfolio_metrics.csv",
        statistics=(
            "statistics/primary_hypothesis_tests.csv"
        ),
    ),
    ExperimentDefinition(
        experiment_id="EXP007",
        build="014",
        title="Final Holdout Validation",
        archive="final_holdout",
        inference_scope="reserved_historical_holdout",
        description=(
            "Evaluation of a frozen model and allocation "
            "strategy on a reserved historical holdout."
        ),
        limitations=(
            "Not prospective validation.",
            "Original data provenance was not independently verified.",
            "Primary scientific objective was not achieved.",
            "Incremental LSTM value was not established.",
        ),
        datasets=(
            "development/training_history.csv",
            "evaluation/paired_net_returns.csv",
            "evaluation/portfolio_metrics.csv",
            "evaluation/predictive_metrics.csv",
            "evaluation/primary_hypothesis_tests.csv",
            "strategy/calibration_scores.csv",
        ),
        charts=chart_paths(
            "EXP007_01_executive_summary",
            "EXP007_02_equity_curves",
            "EXP007_03_drawdowns",
            "EXP007_04_annualized_return",
            "EXP007_05_sharpe_ratio",
            "EXP007_06_risk_return_map",
            "EXP007_07_exposure_and_regimes",
            "EXP007_08_turnover_and_costs",
            "EXP007_09_predictive_performance",
            "EXP007_10_probability_calibration",
            "EXP007_11_bootstrap_intervals",
            "EXP007_12_primary_hypotheses",
        ),
        metadata=(
            "development/metadata.json",
            "evaluation/metadata.json",
            "strategy/frozen_strategy.json",
            "charts/metadata.json",
        ),
        metrics="evaluation/portfolio_metrics.csv",
        statistics=(
            "evaluation/primary_hypothesis_tests.csv"
        ),
    ),
)


REGISTRY = MappingProxyType({
    experiment.experiment_id: experiment
    for experiment in EXPERIMENTS
})


def list_experiments() -> tuple[ExperimentDefinition, ...]:
    """Return registered experiments in historical order."""
    return EXPERIMENTS


def get_experiment(experiment_id: str) -> ExperimentDefinition:
    """Resolve an exact, case-sensitive experiment ID."""
    try:
        return REGISTRY[experiment_id]
    except KeyError:
        raise KeyError("Unknown experiment") from None
