"""Walk-forward chronology and portfolio integrity tests."""

import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.signals import SignalPolicy

from atr_quant_ml.backtesting.walk_forward import (
    run_walk_forward,
)

from atr_quant_ml.backtesting.policy import (
    backtest_positions,
)


@pytest.fixture
def dataset():

    rng = np.random.default_rng(42)

    return pd.DataFrame(
        {
            "fold": np.repeat(
                [1, 2, 3, 4, 5], 100
            ),
            "probability": rng.random(500),
            "asset_return": rng.normal(
                0.0003, 0.01, 500
            ),
        },
        index=pd.date_range(
            "2020-01-01",
            periods=500,
        ),
    )


@pytest.fixture
def candidates():

    return [
        SignalPolicy(),
        SignalPolicy(exit_threshold=0.45),
        SignalPolicy(entry_confirmation=3),
        SignalPolicy(min_holding_period=5),
    ]


def execute(dataset, candidates, **kwargs):

    return run_walk_forward(
        dataset,
        candidates,
        validation_folds=[2, 3, 4, 5],
        **kwargs,
    )


def test_validation_coverage(dataset, candidates):

    result = execute(dataset, candidates)

    assert len(result["optimized_daily"]) == 400
    assert len(result["baseline_daily"]) == 400

    assert result["optimized_daily"].index.equals(
        dataset.index[100:]
    )


def test_four_selections(dataset, candidates):

    result = execute(dataset, candidates)

    assert result["selections"][
        "validation_fold"
    ].tolist() == [2, 3, 4, 5]


def test_calibration_candidate_count(
    dataset, candidates
):

    result = execute(dataset, candidates)

    assert len(result["calibration_scores"]) == 16


def test_expanding_calibration(dataset, candidates):

    result = execute(dataset, candidates)

    assert result["selections"][
        "calibration_observations"
    ].tolist() == [99, 199, 299, 399]


def test_calibration_return_gap(
    dataset, candidates
):

    result = execute(dataset, candidates)

    first = result["selections"].iloc[0]

    assert pd.Timestamp(
        first["calibration_end"]
    ) == dataset.index[98]

    assert pd.Timestamp(
        first["validation_start"]
    ) == dataset.index[100]


def test_future_returns_do_not_change_selection(
    dataset, candidates
):

    original = execute(dataset, candidates)

    modified = dataset.copy()

    modified.loc[
        modified["fold"] >= 2,
        "asset_return",
    ] = 0.05

    result = execute(modified, candidates)

    pd.testing.assert_series_equal(
        original["selections"].iloc[0],
        result["selections"].iloc[0],
    )


def test_excluded_return_does_not_change_selection(
    dataset, candidates
):

    original = execute(dataset, candidates)

    modified = dataset.copy()

    modified.loc[
        modified.index[99],
        "asset_return",
    ] = 0.50

    result = execute(modified, candidates)

    pd.testing.assert_series_equal(
        original["selections"].iloc[0],
        result["selections"].iloc[0],
    )


def test_future_probabilities_do_not_change_past(
    dataset, candidates
):

    original = execute(dataset, candidates)

    modified = dataset.copy()

    modified.loc[
        modified["fold"] >= 3,
        "probability",
    ] = 1.0

    result = execute(modified, candidates)

    pd.testing.assert_series_equal(
        original["selections"].iloc[0],
        result["selections"].iloc[0],
    )

    columns = [
        "position",
        "turnover",
        "net_return",
        "equity",
    ]

    pd.testing.assert_frame_equal(
        original["optimized_daily"].iloc[:100][columns],
        result["optimized_daily"].iloc[:100][columns],
    )


def test_continuous_state(dataset, candidates):

    result = execute(dataset, candidates)

    selections = result["selections"]

    assert selections.iloc[0]["initial_position"] == 0
    assert selections.iloc[0]["initial_holding_age"] == 0

    np.testing.assert_array_equal(
        selections["initial_position"].iloc[1:],
        selections["final_position"].iloc[:-1],
    )

    np.testing.assert_array_equal(
        selections["initial_holding_age"].iloc[1:],
        selections["final_holding_age"].iloc[:-1],
    )


def test_global_backtest_equivalence(
    dataset, candidates
):

    result = execute(dataset, candidates)

    daily = result["optimized_daily"]

    expected, metrics = backtest_positions(
        daily["asset_return"],
        daily["position"],
    )

    pd.testing.assert_frame_equal(
        daily[expected.columns],
        expected,
    )

    assert result["optimized_metrics"] == metrics


def test_baseline_positions(dataset, candidates):

    result = execute(dataset, candidates)

    expected = (
        dataset["probability"].iloc[100:] >= 0.60
    ).astype(float)

    np.testing.assert_array_equal(
        result["baseline_daily"]["position"],
        expected,
    )


def test_baseline_fallback(dataset):

    result = execute(
        dataset,
        [SignalPolicy()],
    )

    assert result["selections"]["fallback"].all()

    pd.testing.assert_frame_equal(
        result["optimized_daily"],
        result["baseline_daily"],
    )


def test_same_validation_returns(dataset, candidates):

    result = execute(dataset, candidates)

    pd.testing.assert_series_equal(
        result["optimized_daily"]["asset_return"],
        result["baseline_daily"]["asset_return"],
    )


def test_deterministic_execution(dataset, candidates):

    first = execute(dataset, candidates)
    second = execute(dataset, candidates)

    for key in [
        "optimized_daily",
        "baseline_daily",
        "selections",
        "calibration_scores",
    ]:

        pd.testing.assert_frame_equal(
            first[key], second[key]
        )


def test_dataset_not_modified(dataset, candidates):

    original = dataset.copy(deep=True)

    execute(dataset, candidates)

    pd.testing.assert_frame_equal(
        dataset, original
    )


@pytest.mark.parametrize(
    "gap",
    [0, -1, True, 1.5],
)
def test_invalid_calibration_gap(
    dataset, candidates, gap
):

    with pytest.raises(ValueError):

        execute(
            dataset,
            candidates,
            calibration_return_gap=gap,
        )


@pytest.mark.parametrize(
    "folds",
    [
        [],
        [1, 2, 3, 4, 5],
        [2, 4, 5],
        [5, 4, 3, 2],
    ],
)
def test_invalid_validation_folds(
    dataset, candidates, folds
):

    with pytest.raises(ValueError):

        run_walk_forward(
            dataset,
            candidates,
            validation_folds=folds,
        )


def test_invalid_chronology(dataset, candidates):

    with pytest.raises(ValueError):

        execute(
            dataset.iloc[::-1],
            candidates,
        )


def test_invalid_returns(dataset, candidates):

    dataset.iloc[0, dataset.columns.get_loc(
        "asset_return"
    )] = np.nan

    with pytest.raises(ValueError):

        execute(dataset, candidates)


def test_invalid_probabilities(dataset, candidates):

    dataset.iloc[0, dataset.columns.get_loc(
        "probability"
    )] = 1.5

    with pytest.raises(ValueError):

        execute(dataset, candidates)


@pytest.mark.parametrize(
    "column,expected_dtype",
    [
        ("selected_candidate_id", "Int64"),
        ("exit_threshold", "Float64"),
        ("fallback", "bool"),
    ],
)
def test_selection_schema(
    dataset, candidates, column, expected_dtype
):

    result = execute(dataset, candidates)

    assert str(
        result["selections"][column].dtype
    ) == expected_dtype


def test_nullable_fallback_schema(dataset):

    result = execute(
        dataset,
        [SignalPolicy()],
    )

    selections = result["selections"]

    assert selections["fallback"].all()

    assert selections[
        "selected_candidate_id"
    ].isna().all()

    assert selections[
        "exit_threshold"
    ].isna().all()

    assert str(
        selections["selected_candidate_id"].dtype
    ) == "Int64"

    assert str(
        selections["exit_threshold"].dtype
    ) == "Float64"
