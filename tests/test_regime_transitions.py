import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.regimes.transitions import (
    transition_matrices,
    extract_regime_episodes,
    summarize_regime_episodes,
    transition_summary,
)


STATES = ["bull", "sideways", "bear"]


def series(values):
    return pd.Series(
        values,
        index=pd.bdate_range(
            "2020-01-01",
            periods=len(values),
        ),
    )


@pytest.fixture
def regimes():
    return series([
        "bull", "bull", "bear",
        "bear", "sideways", "bull",
    ])


def test_matrix_shape(regimes):
    counts, probabilities = transition_matrices(
        regimes, STATES
    )

    assert counts.shape == (3, 3)
    assert probabilities.shape == (3, 3)


def test_state_order(regimes):
    counts, _ = transition_matrices(
        regimes, STATES
    )

    assert list(counts.index) == STATES
    assert list(counts.columns) == STATES


def test_transition_count(regimes):
    counts, _ = transition_matrices(
        regimes, STATES
    )

    assert counts.to_numpy().sum() == 5


def test_exact_matrix(regimes):
    counts, _ = transition_matrices(
        regimes, STATES
    )

    np.testing.assert_array_equal(
        counts.to_numpy(),
        [
            [1, 0, 1],
            [1, 0, 0],
            [0, 1, 1],
        ],
    )


def test_probability_rows(regimes):
    _, probabilities = transition_matrices(
        regimes, STATES
    )

    np.testing.assert_allclose(
        probabilities.sum(axis=1), 1.0
    )


def test_persistence(regimes):
    _, probabilities = transition_matrices(
        regimes, STATES
    )

    assert probabilities.loc[
        "bull", "bull"
    ] == pytest.approx(0.5)


def test_absent_regime():
    counts, probabilities = transition_matrices(
        series(["bull", "bull"]), STATES
    )

    assert counts.loc["bear"].sum() == 0
    assert probabilities.loc["bear"].isna().all()


def test_single_observation():
    counts, probabilities = transition_matrices(
        series(["bull"]), STATES
    )

    assert counts.to_numpy().sum() == 0
    assert probabilities.isna().all().all()


def test_constant_regime():
    counts, probabilities = transition_matrices(
        series(["bull"] * 10), STATES
    )

    assert counts.loc["bull", "bull"] == 9
    assert probabilities.loc["bull", "bull"] == 1


def test_alternating_regimes():
    counts, _ = transition_matrices(
        series(["bull", "bear"] * 5), STATES
    )

    assert counts.loc["bull", "bear"] == 5
    assert counts.loc["bear", "bull"] == 4


def test_segment_boundary(regimes):
    segments = series([1, 1, 1, 2, 2, 2])

    counts, _ = transition_matrices(
        regimes, STATES, segments
    )

    assert counts.to_numpy().sum() == 4
    assert counts.loc["bear", "bear"] == 0


def test_all_segments_singletons(regimes):
    counts, probabilities = transition_matrices(
        regimes, STATES, series(range(6))
    )

    assert counts.to_numpy().sum() == 0
    assert probabilities.isna().all().all()


def test_episode_count(regimes):
    episodes = extract_regime_episodes(
        regimes, STATES
    )

    assert len(episodes) == 4


def test_episode_durations(regimes):
    episodes = extract_regime_episodes(
        regimes, STATES
    )

    assert episodes["duration"].tolist() == [
        2, 2, 1, 1
    ]


def test_episode_labels(regimes):
    episodes = extract_regime_episodes(
        regimes, STATES
    )

    assert episodes["regime"].tolist() == [
        "bull", "bear", "sideways", "bull"
    ]


def test_episode_dates(regimes):
    episodes = extract_regime_episodes(
        regimes, STATES
    )

    assert episodes.iloc[0]["start_date"] == (
        regimes.index[0]
    )

    assert episodes.iloc[0]["end_date"] == (
        regimes.index[1]
    )


def test_episode_coverage(regimes):
    episodes = extract_regime_episodes(
        regimes, STATES
    )

    assert episodes["duration"].sum() == len(regimes)


def test_left_censoring(regimes):
    episodes = extract_regime_episodes(
        regimes, STATES
    )

    assert episodes["left_censored"].tolist() == [
        True, False, False, False
    ]


def test_right_censoring(regimes):
    episodes = extract_regime_episodes(
        regimes, STATES
    )

    assert episodes["right_censored"].tolist() == [
        False, False, False, True
    ]


def test_complete_episodes(regimes):
    episodes = extract_regime_episodes(
        regimes, STATES
    )

    assert episodes["complete"].tolist() == [
        False, True, True, False
    ]


def test_single_episode_censoring():
    episodes = extract_regime_episodes(
        series(["bull"] * 5), STATES
    )

    assert len(episodes) == 1
    assert episodes.iloc[0]["left_censored"]
    assert episodes.iloc[0]["right_censored"]
    assert not episodes.iloc[0]["complete"]


def test_segment_episode_split(regimes):
    segments = series([1, 1, 1, 2, 2, 2])

    episodes = extract_regime_episodes(
        regimes, STATES, segments
    )

    assert len(episodes) == 5

    assert episodes["duration"].tolist() == [
        2, 1, 1, 1, 1
    ]


def test_segment_censoring(regimes):
    episodes = extract_regime_episodes(
        regimes,
        STATES,
        series([1, 1, 1, 2, 2, 2]),
    )

    assert episodes["left_censored"].sum() == 2
    assert episodes["right_censored"].sum() == 2


def test_summary_observations(regimes):
    episodes = extract_regime_episodes(
        regimes, STATES
    )

    summary = summarize_regime_episodes(
        episodes, STATES
    )

    assert summary["observations"].sum() == 6
    assert summary.loc["bull", "observations"] == 3


def test_summary_duration(regimes):
    episodes = extract_regime_episodes(
        regimes, STATES
    )

    summary = summarize_regime_episodes(
        episodes, STATES
    )

    assert summary.loc[
        "bull", "mean_duration"
    ] == pytest.approx(1.5)

    assert summary.loc[
        "bull", "max_duration"
    ] == 2


def test_summary_complete_duration(regimes):
    episodes = extract_regime_episodes(
        regimes, STATES
    )

    summary = summarize_regime_episodes(
        episodes, STATES
    )

    assert summary.loc[
        "bear", "mean_complete_duration"
    ] == 2

    assert np.isnan(summary.loc[
        "bull", "mean_complete_duration"
    ])


def test_summary_absent_state():
    episodes = extract_regime_episodes(
        series(["bull", "bull"]), STATES
    )

    summary = summarize_regime_episodes(
        episodes, STATES
    )

    assert summary.loc["bear", "episodes"] == 0
    assert np.isnan(
        summary.loc["bear", "mean_duration"]
    )


def test_transition_summary(regimes):
    counts, probabilities = transition_matrices(
        regimes, STATES
    )

    summary = transition_summary(
        counts, probabilities
    )

    assert summary.loc[
        "bull", "exit_transitions"
    ] == 1

    assert summary.loc[
        "bull", "exit_probability"
    ] == pytest.approx(0.5)


def test_transition_episode_consistency(regimes):
    counts, _ = transition_matrices(
        regimes, STATES
    )

    episodes = extract_regime_episodes(
        regimes, STATES
    )

    changes = (
        counts.to_numpy().sum()
        - np.trace(counts.to_numpy())
    )

    assert changes == len(episodes) - 1


@pytest.mark.parametrize(
    "values",
    [
        ["bull", "unknown"],
        ["bull", "invalid"],
        ["bull", None],
        ["bull", np.nan],
    ],
)
def test_invalid_regimes(values):
    with pytest.raises(ValueError):
        transition_matrices(series(values), STATES)


@pytest.mark.parametrize(
    "states",
    [
        [],
        ["bull", "bull"],
        ["bull", "unknown"],
        ["bull", ""],
        ["bull", 1],
    ],
)
def test_invalid_states(regimes, states):
    with pytest.raises(ValueError):
        transition_matrices(regimes, states)


def test_invalid_states_string(regimes):
    with pytest.raises(TypeError):
        transition_matrices(regimes, "bull")


def test_empty_series(regimes):
    with pytest.raises(ValueError):
        transition_matrices(regimes.iloc[:0], STATES)


def test_invalid_input():
    with pytest.raises(TypeError):
        transition_matrices(["bull"], STATES)


def test_invalid_index(regimes):
    with pytest.raises(TypeError):
        transition_matrices(
            regimes.reset_index(drop=True), STATES
        )


def test_duplicate_dates(regimes):
    regimes.index = pd.DatetimeIndex(
        [regimes.index[0]] * len(regimes)
    )

    with pytest.raises(ValueError):
        transition_matrices(regimes, STATES)


def test_unsorted_dates(regimes):
    with pytest.raises(ValueError):
        transition_matrices(regimes.iloc[::-1], STATES)


def test_missing_date(regimes):
    dates = regimes.index.tolist()
    dates[0] = pd.NaT
    regimes.index = pd.DatetimeIndex(dates)

    with pytest.raises(ValueError):
        transition_matrices(regimes, STATES)


def test_segment_index_mismatch(regimes):
    with pytest.raises(ValueError):
        transition_matrices(
            regimes, STATES, series([1, 2])
        )


def test_segment_missing(regimes):
    with pytest.raises(ValueError):
        transition_matrices(
            regimes,
            STATES,
            series([1, 1, None, 2, 2, 2]),
        )


def test_noncontiguous_segments(regimes):
    with pytest.raises(ValueError):
        transition_matrices(
            regimes,
            STATES,
            series([1, 1, 2, 2, 1, 1]),
        )


def test_invalid_segment_type(regimes):
    with pytest.raises(TypeError):
        transition_matrices(
            regimes, STATES, [1] * 6
        )


def test_input_unchanged(regimes):
    original = regimes.copy(deep=True)

    transition_matrices(regimes, STATES)
    extract_regime_episodes(regimes, STATES)

    pd.testing.assert_series_equal(
        original, regimes
    )


@pytest.mark.parametrize(
    "dtype",
    ["string[python]", "string[pyarrow]"],
)
def test_string_backend_episodes(dtype):
    regimes = series([
        "bull", "bull", "bear",
        "bear", "sideways", "bull",
    ]).astype(dtype)

    episodes = extract_regime_episodes(
        regimes, STATES
    )

    assert episodes["episode_id"].tolist() == [
        1, 2, 3, 4
    ]

    assert episodes["duration"].tolist() == [
        2, 2, 1, 1
    ]

    assert episodes["duration"].sum() == 6

    assert episodes["complete"].tolist() == [
        False, True, True, False
    ]


@pytest.mark.parametrize(
    "dtype",
    ["string[python]", "string[pyarrow]"],
)
def test_string_backend_segmented_episodes(dtype):
    regimes = series([
        "bull", "bull", "bear",
        "bear", "sideways", "bull",
    ]).astype(dtype)

    segments = series(
        [1, 1, 1, 2, 2, 2]
    ).astype("int64[pyarrow]")

    episodes = extract_regime_episodes(
        regimes,
        STATES,
        segments,
    )

    assert episodes["duration"].tolist() == [
        2, 1, 1, 1, 1
    ]

    assert episodes["left_censored"].sum() == 2
    assert episodes["right_censored"].sum() == 2

    assert episodes["duration"].sum() == 6


@pytest.mark.parametrize(
    "dtype",
    ["string[python]", "string[pyarrow]"],
)
def test_string_backend_transition_consistency(dtype):
    regimes = series([
        "bull", "bull", "bear",
        "bear", "sideways", "bull",
    ]).astype(dtype)

    counts, probabilities = transition_matrices(
        regimes, STATES
    )

    episodes = extract_regime_episodes(
        regimes, STATES
    )

    summary = summarize_regime_episodes(
        episodes, STATES
    )

    np.testing.assert_array_equal(
        counts.to_numpy(),
        [
            [1, 0, 1],
            [1, 0, 0],
            [0, 1, 1],
        ],
    )

    changes = (
        counts.to_numpy().sum()
        - np.trace(counts.to_numpy())
    )

    assert changes == len(episodes) - 1
    assert summary["observations"].sum() == 6

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
    )


@pytest.mark.parametrize(
    "dtype",
    ["string[python]", "string[pyarrow]"],
)
def test_nullable_segment_boundaries(dtype):
    regimes = series([
        "bull", "bull", "bull",
        "bull", "bull", "bull",
    ]).astype(dtype)

    segments = series(
        [1, 1, 1, 2, 2, 2]
    ).astype("int64[pyarrow]")

    episodes = extract_regime_episodes(
        regimes, STATES, segments
    )

    assert episodes["episode_id"].tolist() == [1, 2]
    assert episodes["duration"].tolist() == [3, 3]

    assert episodes["left_censored"].tolist() == [
        True, True
    ]

    assert episodes["right_censored"].tolist() == [
        True, True
    ]

    assert episodes["complete"].tolist() == [
        False, False
    ]


@pytest.mark.parametrize(
    "dtype",
    ["string[python]", "string[pyarrow]"],
)
def test_nullable_segment_transitions(dtype):
    regimes = series([
        "bull", "bull", "bear",
        "bear", "sideways", "bull",
    ]).astype(dtype)

    segments = series(
        [1, 1, 1, 2, 2, 2]
    ).astype("int64[pyarrow]")

    counts, probabilities = transition_matrices(
        regimes, STATES, segments
    )

    np.testing.assert_array_equal(
        counts.to_numpy(),
        [
            [1, 0, 1],
            [1, 0, 0],
            [0, 1, 0],
        ],
    )

    assert counts.to_numpy().sum() == 4

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
    )
