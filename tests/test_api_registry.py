"""Tests for the immutable research registry."""

from dataclasses import FrozenInstanceError
from pathlib import Path, PurePosixPath

import pytest

from atr_quant_ml.api.registry import (
    REGISTRY,
    get_experiment,
    list_experiments,
)


ROOT = Path(__file__).resolve().parents[1] / "docs/research"

IDS = (
    "EXP003-ROBUSTNESS",
    "EXP004",
    "EXP005",
    "EXP006",
    "EXP007",
)


def test_registry_count():
    assert len(REGISTRY) == 5


def test_registry_order():
    assert tuple(REGISTRY) == IDS


def test_list_experiments():
    assert len(list_experiments()) == 5


def test_dataset_count():
    assert sum(
        len(e.datasets) for e in list_experiments()
    ) == 33


def test_chart_count():
    assert sum(
        len(e.charts) for e in list_experiments()
    ) == 67


def test_registry_immutable():
    with pytest.raises(TypeError):
        REGISTRY["INVALID"] = None


def test_definition_immutable():
    experiment = get_experiment("EXP007")

    with pytest.raises(FrozenInstanceError):
        experiment.build = "999"


@pytest.mark.parametrize("experiment_id", IDS)
def test_experiment_lookup(experiment_id):
    assert get_experiment(
        experiment_id
    ).experiment_id == experiment_id


@pytest.mark.parametrize(
    "experiment_id",
    ["EXP999", "exp007", "../EXP007", "", "EXP003"],
)
def test_unknown_experiment(experiment_id):
    with pytest.raises(KeyError):
        get_experiment(experiment_id)


@pytest.mark.parametrize("experiment_id", IDS)
def test_summary(experiment_id):
    experiment = get_experiment(experiment_id)
    summary = experiment.summary()

    assert summary.experiment_id == experiment_id
    assert summary.dataset_count == len(experiment.datasets)
    assert summary.chart_count == len(experiment.charts)
    assert summary.prospective_validation is False


@pytest.mark.parametrize("experiment_id", IDS)
def test_unique_resource_names(experiment_id):
    experiment = get_experiment(experiment_id)

    for resources in (
        experiment.datasets,
        experiment.charts,
    ):
        names = [
            PurePosixPath(path).stem
            for path in resources
        ]

        assert len(names) == len(set(names))


@pytest.mark.parametrize("experiment_id", IDS)
def test_manifest_resource_coverage(experiment_id):
    experiment = get_experiment(experiment_id)
    archive = ROOT / experiment.archive

    entries = {
        line.split("  ", 1)[1]
        for line in (
            archive / "SHA256SUMS.txt"
        ).read_text(encoding="utf-8").splitlines()
    }

    assert set(experiment.datasets) == {
        name for name in entries
        if name.endswith(".csv")
    }

    assert set(experiment.charts) == {
        name for name in entries
        if name.endswith(".png")
    }

    assert set(experiment.metadata) <= entries

    for name in (
        experiment.datasets
        + experiment.charts
        + experiment.metadata
    ):
        assert (archive / name).is_file()


@pytest.mark.parametrize("experiment_id", IDS)
def test_dataset_resolution(experiment_id):
    experiment = get_experiment(experiment_id)

    for path in experiment.datasets:
        name = PurePosixPath(path).stem
        assert experiment.dataset_path(name) == path


@pytest.mark.parametrize("experiment_id", IDS)
def test_chart_resolution(experiment_id):
    experiment = get_experiment(experiment_id)

    for path in experiment.charts:
        name = PurePosixPath(path).stem
        assert experiment.chart_path(name) == path


@pytest.mark.parametrize(
    "name",
    [
        "../metadata",
        "../../pyproject",
        "C:/Windows/system.ini",
        "/etc/passwd",
        "portfolio_metrics.csv",
        "evaluation/portfolio_metrics",
    ],
)
def test_unapproved_resource_names(name):
    experiment = get_experiment("EXP007")

    with pytest.raises(KeyError):
        experiment.dataset_path(name)

    with pytest.raises(KeyError):
        experiment.chart_path(name)


@pytest.mark.parametrize("experiment_id", IDS)
def test_analytics_sources(experiment_id):
    experiment = get_experiment(experiment_id)

    assert experiment.statistics in experiment.datasets

    if experiment.metrics is not None:
        assert experiment.metrics in experiment.datasets


def test_unavailable_economic_metrics():
    assert get_experiment("EXP005").metrics is None
    assert get_experiment("EXP003-ROBUSTNESS").metrics is None


def test_holdout_limitations():
    experiment = get_experiment("EXP007")

    assert experiment.prospective_validation is False
    assert experiment.inference_scope == (
        "reserved_historical_holdout"
    )

    assert (
        "Primary scientific objective was not achieved."
        in experiment.limitations
    )
