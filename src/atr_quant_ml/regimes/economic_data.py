"""Frozen economic data alignment for regime research."""

from pathlib import Path
import hashlib

import numpy as np
import pandas as pd


STRATEGIES = (
    "exp004",
    "exp003_baseline",
    "buy_and_hold",
    "passive_25",
    "passive_50",
    "passive_75",
    "exposure_matched",
    "volatility_matched",
    "walk_forward_ex_ante",
)

ACTIVE_STRATEGIES = (
    "exp004",
    "exp003_baseline",
)

DAILY_COLUMNS = (
    "position",
    "asset_return",
    "turnover",
    "cost",
    "gross_return",
    "net_return",
    "equity",
    "drawdown",
)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_index(index):

    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("Expected DatetimeIndex")

    if len(index) == 0:
        raise ValueError("Empty execution index")

    if index.hasnans:
        raise ValueError("Missing execution dates")

    if not index.is_unique:
        raise ValueError("Duplicate execution dates")

    if not index.is_monotonic_increasing:
        raise ValueError("Unsorted execution dates")


def _read_daily(path):

    frame = pd.read_csv(path)

    if "Date" not in frame.columns:
        raise ValueError("Missing Date column")

    frame["Date"] = pd.to_datetime(
        frame["Date"],
        errors="raise",
    )

    frame = frame.set_index("Date")

    _validate_index(frame.index)

    return frame


def _check_close(actual, expected, tolerance, message):

    if not np.allclose(
        actual,
        expected,
        rtol=0.0,
        atol=tolerance,
        equal_nan=False,
    ):
        raise ValueError(message)


def normalize_economic_daily(
    frame,
    cost_rate=0.0007,
    initial_capital=100000.0,
    liquidate_final=True,
    tolerance=1e-12,
):
    """Validate archived accounting without changing returns.

    Archived turnover includes terminal liquidation.
    Archived cost excludes terminal liquidation.
    Archived net return already includes all costs.
    """

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected DataFrame")

    _validate_index(frame.index)

    if not frame.columns.is_unique:
        raise ValueError("Duplicate columns")

    if not set(DAILY_COLUMNS).issubset(frame.columns):
        raise ValueError("Missing economic columns")

    if not np.isfinite(cost_rate) or not 0 <= cost_rate < 1:
        raise ValueError("Invalid cost rate")

    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("Invalid initial capital")

    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid tolerance")

    if not isinstance(liquidate_final, bool):
        raise TypeError("Invalid liquidation flag")

    result = frame.copy()

    numeric = result[list(DAILY_COLUMNS)].to_numpy(
        dtype=float
    )

    if not np.isfinite(numeric).all():
        raise ValueError("Non-finite economic values")

    position = result["position"].to_numpy(dtype=float)
    asset = result["asset_return"].to_numpy(dtype=float)
    turnover = result["turnover"].to_numpy(dtype=float)
    cost = result["cost"].to_numpy(dtype=float)
    gross = result["gross_return"].to_numpy(dtype=float)
    net = result["net_return"].to_numpy(dtype=float)

    if ((position < 0) | (position > 1)).any():
        raise ValueError("Position outside [0, 1]")

    if (asset <= -1).any():
        raise ValueError("Invalid asset returns")

    if (gross <= -1).any() or (net <= -1).any():
        raise ValueError("Invalid strategy returns")

    if (turnover < 0).any():
        raise ValueError("Negative turnover")

    if ((cost < 0) | (cost >= 1)).any():
        raise ValueError("Invalid transaction costs")

    _check_close(
        gross,
        position * asset,
        tolerance,
        "Gross return accounting mismatch",
    )

    drifted_weight = (
        position * (1 + asset)
        / (1 + position * asset)
    )

    previous_weight = np.concatenate([
        [0.0],
        drifted_weight[:-1],
    ])

    regular_turnover = np.abs(
        position - previous_weight
    )

    terminal_turnover = np.zeros(len(result))

    if liquidate_final:
        terminal_turnover[-1] = drifted_weight[-1]

    terminal_cost = terminal_turnover * cost_rate

    _check_close(
        turnover,
        regular_turnover + terminal_turnover,
        tolerance,
        "Turnover accounting mismatch",
    )

    _check_close(
        cost,
        regular_turnover * cost_rate,
        tolerance,
        "Transaction cost accounting mismatch",
    )

    reconstructed_net = (
        (1 - cost)
        * (1 + gross)
        * (1 - terminal_cost)
        - 1
    )

    _check_close(
        net,
        reconstructed_net,
        tolerance,
        "Net return accounting mismatch",
    )

    equity = initial_capital * np.cumprod(1 + net)

    if not np.allclose(
        result["equity"],
        equity,
        rtol=1e-10,
        atol=1e-8,
    ):
        raise ValueError("Equity reconstruction mismatch")

    peak = np.maximum.accumulate(
        np.concatenate([[initial_capital], equity])
    )[1:]

    _check_close(
        result["drawdown"],
        equity / peak - 1,
        1e-10,
        "Drawdown reconstruction mismatch",
    )

    derived = {
        "regular_turnover": regular_turnover,
        "terminal_turnover": terminal_turnover,
        "terminal_cost": terminal_cost,
        "total_cost_rate": cost + terminal_cost,
        "effective_cost_rate": (
            1 - (1 - cost) * (1 - terminal_cost)
        ),
        "gross_log_return": np.log1p(gross),
        "net_log_return": np.log1p(net),
        "log_cost_drag": (
            -np.log1p(-cost)
            -np.log1p(-terminal_cost)
        ),
    }

    if set(derived).intersection(result.columns):
        raise ValueError("Derived column collision")

    for name, values in derived.items():
        result[name] = values

    _check_close(
        result["net_log_return"],
        result["gross_log_return"] - result["log_cost_drag"],
        tolerance,
        "Log return accounting mismatch",
    )

    return result


def load_frozen_economic_data(config):
    """Load and validate all nine frozen strategies."""

    directory = Path(config["directory"])

    if tuple(config["strategies"]) != STRATEGIES:
        raise ValueError("Unexpected strategy configuration")

    hashes = config["expected_sha256"]

    required_files = {
        "paired_daily_returns.csv",
        "performance_summary.csv",
        *(f"{name}_daily.csv" for name in STRATEGIES),
    }

    if not required_files.issubset(hashes):
        raise ValueError("Missing source hashes")

    for filename, digest in hashes.items():

        if _sha256(directory / filename) != digest:
            raise ValueError(
                f"Source hash mismatch: {filename}"
            )

    paired = _read_daily(
        directory / "paired_daily_returns.csv"
    )

    if set(paired.columns) != set(STRATEGIES):
        raise ValueError("Unexpected paired return columns")

    if len(paired) != config["expected_observations"]:
        raise ValueError("Unexpected observation count")

    if paired.index[0] != pd.Timestamp(config["expected_start"]):
        raise ValueError("Unexpected execution start")

    if paired.index[-1] != pd.Timestamp(config["expected_end"]):
        raise ValueError("Unexpected execution end")

    cost_rate = (
        config["commission_bps"]
        + config["slippage_bps"]
    ) / 10000

    tolerance = config["numeric_tolerance"]

    strategies = {}

    for name in STRATEGIES:

        frame = _read_daily(
            directory / f"{name}_daily.csv"
        )

        if not frame.index.equals(paired.index):
            raise ValueError(
                f"Execution alignment mismatch: {name}"
            )

        normalized = normalize_economic_daily(
            frame,
            cost_rate=cost_rate,
            initial_capital=config["initial_capital"],
            liquidate_final=config["terminal_liquidation"],
            tolerance=tolerance,
        )

        _check_close(
            normalized["net_return"],
            paired[name],
            tolerance,
            f"Paired return mismatch: {name}",
        )

        if name in ACTIVE_STRATEGIES:

            if not normalized["position"].isin([0, 1]).all():
                raise ValueError("Non-binary active position")

        strategies[name] = normalized

    for filename, digest in hashes.items():

        if _sha256(directory / filename) != digest:
            raise ValueError(
                f"Source modified during loading: {filename}"
            )

    return strategies


def align_economic_data(
    market,
    strategies,
    tolerance=1e-12,
):
    """Align economic observations with causal market labels.

    No additional execution shift is applied.
    """

    if not isinstance(market, pd.DataFrame):
        raise TypeError("Expected market DataFrame")

    _validate_index(market.index)

    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid tolerance")

    if set(strategies) != set(STRATEGIES):
        raise ValueError("Unexpected strategy coverage")

    required = {
        "asset_return",
        "fold",
        "source_date",
        "probability",
    }

    if not required.issubset(market.columns):
        raise ValueError("Missing market alignment columns")

    if market[list(required)].isna().any().any():
        raise ValueError("Missing market alignment values")

    source = pd.DatetimeIndex(
        pd.to_datetime(market["source_date"], errors="raise")
    )

    _validate_index(source)

    if not (source < market.index).all():
        raise ValueError("Non-causal source dates")

    probability = market["probability"].to_numpy(dtype=float)

    if not np.isfinite(probability).all():
        raise ValueError("Invalid market probabilities")

    if ((probability < 0) | (probability > 1)).any():
        raise ValueError("Market probabilities outside [0, 1]")

    aligned = {}

    for name in STRATEGIES:

        frame = strategies[name]

        _validate_index(frame.index)

        if not frame.index.equals(market.index):
            raise ValueError(
                f"Market date mismatch: {name}"
            )

        _check_close(
            frame["asset_return"],
            market["asset_return"],
            tolerance,
            f"Market return mismatch: {name}",
        )

        if name in ACTIVE_STRATEGIES:

            if not {"fold", "probability"}.issubset(frame.columns):
                raise ValueError("Missing active alignment columns")

            if not np.array_equal(
                frame["fold"].to_numpy(),
                market["fold"].to_numpy(),
            ):
                raise ValueError(
                    f"Fold mismatch: {name}"
                )

            _check_close(
                frame["probability"],
                probability,
                tolerance,
                f"Probability mismatch: {name}",
            )

        result = frame.copy()

        for column in market.columns:

            if column not in result.columns:
                result[column] = market[column]

        aligned[name] = result

    return aligned
