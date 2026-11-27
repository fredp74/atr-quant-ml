"""Execution calendar regression tests."""

import pandas as pd
import pytest

from atr_quant_ml.backtesting.calendar import (
    validate_execution_calendar,
)


@pytest.fixture
def calendar():

    return pd.date_range(
        "2022-03-07",
        periods=4,
        freq="B",
    )


@pytest.fixture
def dataset(calendar):

    return pd.DataFrame(
        {"source_date": calendar},
        index=pd.date_range(
            "2022-03-08",
            periods=4,
            freq="B",
        ),
    )


def test_valid_terminal_exception(dataset, calendar):

    result = validate_execution_calendar(
        dataset, calendar
    )

    assert result["observations"] == 4
    assert result["covered_executions"] == 3
    assert result["missing_sources"] == 0
    assert result["unexpected_offsets"] == 0
    assert result["terminal_exception"] is True


def test_complete_calendar_coverage(dataset, calendar):

    result = validate_execution_calendar(
        dataset.iloc[:-1],
        calendar,
    )

    assert result["covered_executions"] == 3
    assert result["terminal_exception"] is False


def test_missing_source(dataset, calendar):

    dataset.iloc[0, 0] = pd.Timestamp(
        "2022-03-01"
    )

    with pytest.raises(ValueError):
        validate_execution_calendar(
            dataset, calendar
        )


def test_noncausal_source(dataset, calendar):

    dataset.iloc[0, 0] = dataset.index[0]

    with pytest.raises(ValueError):
        validate_execution_calendar(
            dataset, calendar
        )


def test_unexpected_offset(dataset, calendar):

    dataset.iloc[1, 0] = calendar[0]

    with pytest.raises(ValueError):
        validate_execution_calendar(
            dataset, calendar
        )


def test_invalid_terminal_source(dataset, calendar):

    dataset.iloc[-1, 0] = calendar[-2]

    with pytest.raises(ValueError):
        validate_execution_calendar(
            dataset, calendar
        )


def test_multiple_missing_dates(dataset, calendar):

    dataset.index = pd.DatetimeIndex([
        "2022-03-08",
        "2022-03-09",
        "2022-03-11",
        "2022-03-14",
    ])

    with pytest.raises(ValueError):
        validate_execution_calendar(
            dataset, calendar
        )


def test_missing_internal_date():

    calendar = pd.DatetimeIndex([
        "2022-03-07",
        "2022-03-09",
        "2022-03-10",
    ])

    dataset = pd.DataFrame(
        {"source_date": calendar[:2]},
        index=pd.DatetimeIndex([
            "2022-03-08",
            "2022-03-10",
        ]),
    )

    with pytest.raises(ValueError):
        validate_execution_calendar(
            dataset, calendar
        )


def test_duplicate_prediction_dates(dataset, calendar):

    invalid = calendar.append(calendar[-1:])

    with pytest.raises(ValueError):
        validate_execution_calendar(
            dataset, invalid
        )


def test_unsorted_prediction_dates(dataset, calendar):

    with pytest.raises(ValueError):
        validate_execution_calendar(
            dataset, calendar[::-1]
        )


def test_duplicate_execution_dates(dataset, calendar):

    invalid = pd.concat([
        dataset,
        dataset.iloc[-1:],
    ])

    with pytest.raises(ValueError):
        validate_execution_calendar(
            invalid, calendar
        )


def test_unsorted_execution_dates(dataset, calendar):

    with pytest.raises(ValueError):
        validate_execution_calendar(
            dataset.iloc[::-1], calendar
        )


def test_empty_dataset(dataset, calendar):

    with pytest.raises(ValueError):
        validate_execution_calendar(
            dataset.iloc[:0], calendar
        )


def test_empty_calendar(dataset):

    with pytest.raises(ValueError):
        validate_execution_calendar(
            dataset,
            pd.DatetimeIndex([]),
        )
