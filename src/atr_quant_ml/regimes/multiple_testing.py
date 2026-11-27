"""Holm correction for planned EXP005 hypothesis families."""

import numpy as np
import pandas as pd

from atr_quant_ml.risk.inference import holm_adjust


HYPOTHESIS_KEYS = [
    "dimension",
    "regime",
    "strategy",
    "benchmark",
    "metric",
]


def adjust_regime_hypotheses(
    frame,
    family_size=528,
    alpha=0.05,
    primary_method="stationary",
    primary_block_size=63,
):

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected DataFrame")

    if frame.empty:
        raise ValueError("Empty hypothesis table")

    if (
        isinstance(family_size, (bool, np.bool_))
        or not isinstance(family_size, (int, np.integer))
        or family_size < 1
    ):
        raise ValueError("Invalid family size")

    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("Invalid significance level")

    required = [
        "method",
        "block_size",
        *HYPOTHESIS_KEYS,
        "observed",
        "p_value",
        "testable",
    ]

    if not frame.columns.is_unique:
        raise ValueError("Duplicate columns")

    missing = set(required) - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    keys = [
        "method",
        "block_size",
        *HYPOTHESIS_KEYS,
    ]

    if frame[keys].isna().any().any():
        raise ValueError("Missing hypothesis key")

    if frame.duplicated(keys).any():
        raise ValueError("Duplicate hypothesis")

    if frame["testable"].isna().any():
        raise ValueError("Missing testability flag")

    if not pd.api.types.is_bool_dtype(
        frame["testable"]
    ):
        raise ValueError("Invalid testability flags")

    result = frame.copy().reset_index(drop=True)

    result["holm_input_p_value"] = np.nan
    result["p_value_holm"] = np.nan

    result["family_size"] = family_size
    result["significance_level"] = alpha

    result["primary_configuration"] = (
        (result["method"] == primary_method)
        & (result["block_size"] == primary_block_size)
    )

    result["reject_null"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="boolean",
    )

    result["conclusion"] = "not_testable"

    reference_keys = None

    for _, group in result.groupby(
        ["method", "block_size"],
        sort=False,
    ):

        if len(group) != family_size:
            raise ValueError("Incomplete Holm family")

        current_keys = set(
            group[HYPOTHESIS_KEYS].itertuples(
                index=False,
                name=None,
            )
        )

        if reference_keys is None:
            reference_keys = current_keys

        elif current_keys != reference_keys:
            raise ValueError(
                "Hypothesis universe mismatch"
            )

        testable = group["testable"].to_numpy(
            dtype=bool
        )

        raw = group["p_value"].to_numpy(
            dtype=float
        )

        observed = group["observed"].to_numpy(
            dtype=float
        )

        if not np.isfinite(raw[testable]).all():
            raise ValueError("Undefined testable p-value")

        if np.any(raw[testable] < 0) or np.any(
            raw[testable] > 1
        ):
            raise ValueError("Invalid p-value")

        if not np.isfinite(observed[testable]).all():
            raise ValueError("Undefined testable statistic")

        if not np.isnan(raw[~testable]).all():
            raise ValueError(
                "Untestable hypothesis has raw p-value"
            )

        adjustment_input = np.where(
            testable,
            raw,
            1.0,
        )

        adjusted = np.asarray(
            holm_adjust(adjustment_input),
            dtype=float,
        )

        if adjusted.shape != adjustment_input.shape:
            raise ValueError("Invalid Holm output shape")

        if not np.isfinite(adjusted).all():
            raise ValueError("Non-finite Holm output")

        if np.any(adjusted < adjustment_input - 1e-12):
            raise ValueError("Invalid Holm adjustment")

        if np.any(adjusted > 1):
            raise ValueError("Adjusted p-value exceeds one")

        result.loc[
            group.index,
            "holm_input_p_value",
        ] = adjustment_input

        result.loc[
            group.index[testable],
            "p_value_holm",
        ] = adjusted[testable]

        rejected = testable & (adjusted <= alpha)

        if np.any(rejected & (observed == 0)):
            raise ValueError(
                "Rejected zero observed difference"
            )

        result.loc[
            group.index[testable],
            "reject_null",
        ] = rejected[testable]

        result.loc[
            group.index[testable],
            "conclusion",
        ] = "inconclusive"

        result.loc[
            group.index[rejected & (observed > 0)],
            "conclusion",
        ] = "outperformance"

        result.loc[
            group.index[rejected & (observed < 0)],
            "conclusion",
        ] = "underperformance"

    return result
