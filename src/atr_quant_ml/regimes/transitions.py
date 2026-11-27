"""Chronological market regime transition analytics.

ATR Quant ML
BUILD 012 - EXP005
AlgoTradingResearch.com
"""

import numpy as np
import pandas as pd


def _validate_regimes(regimes, states):
    """Validate chronological regime observations."""

    if not isinstance(regimes, pd.Series):
        raise TypeError("regimes must be a Series")

    if regimes.empty:
        raise ValueError("regimes cannot be empty")

    if not isinstance(regimes.index, pd.DatetimeIndex):
        raise TypeError("A DatetimeIndex is required")

    if regimes.index.hasnans:
        raise ValueError("Missing dates are not allowed")

    if not regimes.index.is_unique:
        raise ValueError("Duplicate dates are not allowed")

    if not regimes.index.is_monotonic_increasing:
        raise ValueError("Dates must be sorted")

    if regimes.isna().any():
        raise ValueError("Missing regimes are not allowed")

    if isinstance(states, str):
        raise TypeError("states must be a sequence")

    states = list(states)

    if not states:
        raise ValueError("states cannot be empty")

    if any(
        not isinstance(state, str) or not state
        for state in states
    ):
        raise ValueError("Invalid state labels")

    if len(set(states)) != len(states):
        raise ValueError("Duplicate state labels")

    if "unknown" in states:
        raise ValueError("unknown is reserved")

    if not regimes.isin(states).all():
        raise ValueError("Unexpected regime labels")

    return states


def _validate_segments(regimes, segments):
    """Validate optional contiguous segment identifiers."""

    if segments is None:
        return pd.Series(0, index=regimes.index)

    if not isinstance(segments, pd.Series):
        raise TypeError("segments must be a Series")

    if not segments.index.equals(regimes.index):
        raise ValueError("Segment index mismatch")

    if segments.isna().any():
        raise ValueError("Missing segment identifiers")

    starts = segments.ne(segments.shift()).fillna(True).astype(bool)

    if segments.loc[starts].duplicated().any():
        raise ValueError("Segments must be contiguous")

    return segments


def transition_matrices(
    regimes: pd.Series,
    states,
    segments: pd.Series | None = None,
):
    """Return transition counts and row probabilities.

    Transitions across segment boundaries are excluded.
    Rows without outgoing observations remain undefined.
    """

    states = _validate_regimes(regimes, states)
    segments = _validate_segments(regimes, segments)

    previous = regimes.shift()

    valid = (
        previous.notna()
        & segments.eq(segments.shift()).fillna(False).astype(bool)
    )

    counts = pd.crosstab(
        previous.loc[valid],
        regimes.loc[valid],
    ).reindex(
        index=states,
        columns=states,
        fill_value=0,
    ).astype("int64")

    counts.index.name = "from_regime"
    counts.columns.name = "to_regime"

    totals = counts.sum(axis=1)

    probabilities = counts.div(
        totals.replace(0, np.nan),
        axis=0,
    )

    return counts, probabilities


def extract_regime_episodes(
    regimes: pd.Series,
    states,
    segments: pd.Series | None = None,
) -> pd.DataFrame:
    """Extract chronological regime episodes.

    Episodes touching segment boundaries are flagged
    as potentially censored.
    """

    _validate_regimes(regimes, states)
    segments = _validate_segments(regimes, segments)

    segment_start = segments.ne(segments.shift()).fillna(True).astype(bool)
    segment_end = segments.ne(segments.shift(-1)).fillna(True).astype(bool)

    episode_start = (
        regimes.ne(regimes.shift()).fillna(True).astype(bool)
        | segment_start
    )

    episode_ids = episode_start.astype('int64').cumsum()

    frame = pd.DataFrame({
        "date": regimes.index,
        "regime": regimes.to_numpy(),
        "segment": segments.to_numpy(),
        "left_censored": segment_start.to_numpy(),
        "right_censored": segment_end.to_numpy(),
        "episode_id": episode_ids.to_numpy(),
    })

    episodes = (
        frame.groupby("episode_id", sort=True)
        .agg(
            regime=("regime", "first"),
            segment=("segment", "first"),
            start_date=("date", "first"),
            end_date=("date", "last"),
            duration=("date", "size"),
            left_censored=("left_censored", "first"),
            right_censored=("right_censored", "last"),
        )
        .reset_index()
    )

    episodes["complete"] = ~(
        episodes["left_censored"]
        | episodes["right_censored"]
    )

    return episodes


def summarize_regime_episodes(
    episodes: pd.DataFrame,
    states,
) -> pd.DataFrame:
    """Summarize observed and complete episode durations."""

    rows = []

    for state in states:
        group = episodes.loc[
            episodes["regime"] == state
        ]

        complete = group.loc[group["complete"]]

        durations = group["duration"]
        complete_durations = complete["duration"]

        rows.append({
            "regime": state,
            "observations": int(durations.sum()),
            "episodes": len(group),
            "complete_episodes": len(complete),
            "censored_episodes": (
                len(group) - len(complete)
            ),
            "mean_duration": durations.mean(),
            "median_duration": durations.median(),
            "max_duration": durations.max(),
            "mean_complete_duration": (
                complete_durations.mean()
            ),
            "median_complete_duration": (
                complete_durations.median()
            ),
            "max_complete_duration": (
                complete_durations.max()
            ),
        })

    return pd.DataFrame(rows).set_index("regime")


def transition_summary(
    counts: pd.DataFrame,
    probabilities: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize empirical persistence and exit rates."""

    rows = []

    for state in counts.index:
        outgoing = int(counts.loc[state].sum())
        staying = int(counts.loc[state, state])

        persistence = probabilities.loc[state, state]

        rows.append({
            "regime": state,
            "outgoing_transitions": outgoing,
            "self_transitions": staying,
            "exit_transitions": outgoing - staying,
            "persistence": persistence,
            "exit_probability": 1.0 - persistence,
        })

    return pd.DataFrame(rows).set_index("regime")
