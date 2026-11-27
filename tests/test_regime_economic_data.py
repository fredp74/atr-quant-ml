"""Regression tests for frozen economic accounting."""

import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.regimes.economic_data import (
    STRATEGIES,
    normalize_economic_daily,
    align_economic_data,
    load_frozen_economic_data,
)


def make_daily(
    position=(0, 1, 1, 0),
    asset=(0.01, 0.02, -0.01, 0.03),
    cost_rate=0.0007,
    liquidate=True,
):
    position = np.asarray(position, dtype=float)
    asset = np.asarray(asset, dtype=float)

    gross = position * asset

    drifted = (
        position * (1 + asset)
        / (1 + gross)
    )

    previous = np.r_[0.0, drifted[:-1]]

    regular_turnover = np.abs(position - previous)

    cost = regular_turnover * cost_rate

    terminal = np.zeros(len(position))

    if liquidate:
        terminal[-1] = drifted[-1]

    net = (
        (1 - cost)
        * (1 + gross)
        * (1 - terminal * cost_rate)
        - 1
    )

    equity = 100000 * np.cumprod(1 + net)

    peak = np.maximum.accumulate(
        np.r_[100000.0, equity]
    )[1:]

    return pd.DataFrame(
        {
            "position": position,
            "asset_return": asset,
            "turnover": regular_turnover + terminal,
            "cost": cost,
            "gross_return": gross,
            "net_return": net,
            "equity": equity,
            "drawdown": equity / peak - 1,
        },
        index=pd.date_range(
            "2020-01-01",
            periods=len(position),
            freq="B",
            name="Date",
        ),
    )


def test_binary_accounting():

    result = normalize_economic_daily(make_daily())

    np.testing.assert_allclose(
        result["regular_turnover"],
        [0, 1, 0, 1],
    )

    assert result["turnover"].sum() == 2

    assert result["cost"].sum() == pytest.approx(
        0.0014
    )

    assert result["terminal_cost"].sum() == 0


def test_terminal_liquidation():

    frame = make_daily(
        position=(0, 1, 1, 1)
    )

    result = normalize_economic_daily(frame)

    assert result["terminal_turnover"].iloc[-1] == 1

    assert result["terminal_cost"].iloc[-1] == pytest.approx(
        0.0007
    )

    assert result["regular_turnover"].sum() == 1
    assert result["turnover"].sum() == 2

    assert result["total_cost_rate"].sum() == pytest.approx(
        0.0014
    )


def test_fractional_terminal_weight():

    frame = make_daily(
        position=(0.5,),
        asset=(0.10,),
    )

    result = normalize_economic_daily(frame)

    expected = 0.55 / 1.05

    assert result["terminal_turnover"].iloc[0] == pytest.approx(
        expected
    )

    assert result["terminal_cost"].iloc[0] == pytest.approx(
        expected * 0.0007
    )


def test_fractional_rebalancing():

    frame = make_daily(
        position=(0.5, 0.5),
        asset=(0.10, -0.10),
    )

    result = normalize_economic_daily(frame)

    expected = abs(0.5 - 0.55 / 1.05)

    assert result["regular_turnover"].iloc[1] == pytest.approx(
        expected
    )


def test_no_terminal_liquidation():

    frame = make_daily(
        position=(0, 1, 1, 1),
        liquidate=False,
    )

    result = normalize_economic_daily(
        frame,
        liquidate_final=False,
    )

    assert result["terminal_turnover"].sum() == 0
    assert result["terminal_cost"].sum() == 0


def test_zero_transaction_costs():

    frame = make_daily(cost_rate=0)

    result = normalize_economic_daily(
        frame,
        cost_rate=0,
    )

    np.testing.assert_allclose(
        result["net_return"],
        result["gross_return"],
        atol=1e-12,
    )

    assert result["log_cost_drag"].sum() == 0


def test_all_cash():

    result = normalize_economic_daily(
        make_daily(position=(0, 0, 0, 0))
    )

    assert result["turnover"].sum() == 0
    assert result["total_cost_rate"].sum() == 0
    assert result["net_return"].eq(0).all()
    assert result["equity"].eq(100000).all()


def test_log_accounting_identity():

    result = normalize_economic_daily(make_daily())

    np.testing.assert_allclose(
        result["net_log_return"],
        result["gross_log_return"]
        - result["log_cost_drag"],
        atol=1e-12,
        rtol=0,
    )


def test_effective_cost_rate():

    frame = make_daily(
        position=(1,),
        asset=(0.02,),
    )

    result = normalize_economic_daily(frame)

    assert result["effective_cost_rate"].iloc[0] == pytest.approx(
        1 - (1 - 0.0007) ** 2
    )


def test_input_not_modified():

    frame = make_daily()
    original = frame.copy(deep=True)

    normalize_economic_daily(frame)

    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize(
    "column,value",
    [
        ("position", 1.5),
        ("position", -0.1),
        ("asset_return", -1.0),
        ("net_return", -1.0),
        ("turnover", -1.0),
        ("cost", -0.1),
        ("cost", 1.0),
        ("gross_return", np.nan),
        ("net_return", np.inf),
        ("equity", 0.0),
        ("drawdown", -0.99),
        ("turnover", 100.0),
        ("cost", 0.1),
        ("gross_return", 0.5),
        ("net_return", 0.5),
    ],
)
def test_invalid_accounting(column, value):

    frame = make_daily()

    frame.loc[frame.index[0], column] = value

    with pytest.raises(ValueError):
        normalize_economic_daily(frame)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cost_rate": -0.01},
        {"cost_rate": 1.0},
        {"cost_rate": np.nan},
        {"initial_capital": 0},
        {"initial_capital": np.inf},
        {"tolerance": -1},
        {"tolerance": np.nan},
    ],
)
def test_invalid_parameters(kwargs):

    with pytest.raises(ValueError):
        normalize_economic_daily(make_daily(), **kwargs)


def test_missing_column():

    with pytest.raises(ValueError):
        normalize_economic_daily(
            make_daily().drop(columns="cost")
        )


def test_duplicate_dates():

    frame = make_daily()
    frame.index = [frame.index[0]] * len(frame)

    with pytest.raises(ValueError):
        normalize_economic_daily(frame)


def test_unsorted_dates():

    with pytest.raises(ValueError):
        normalize_economic_daily(
            make_daily().iloc[::-1]
        )


def test_empty_daily_archive():

    with pytest.raises(ValueError):
        normalize_economic_daily(
            make_daily().iloc[:0]
        )


def test_derived_column_collision():

    frame = make_daily()
    frame["terminal_cost"] = 0.0

    with pytest.raises(ValueError):
        normalize_economic_daily(frame)


@pytest.fixture
def alignment_fixture():

    daily = normalize_economic_daily(make_daily())

    market = pd.DataFrame(
        {
            "asset_return": daily["asset_return"],
            "fold": 2,
            "source_date": daily.index
            - pd.Timedelta(days=1),
            "probability": 0.6,
            "trend_regime": "bull",
        },
        index=daily.index,
    )

    strategies = {
        name: daily.assign(
            fold=2,
            probability=0.6,
        )
        for name in STRATEGIES
    }

    return market, strategies


def test_alignment_success(alignment_fixture):

    market, strategies = alignment_fixture

    result = align_economic_data(market, strategies)

    assert set(result) == set(STRATEGIES)

    for frame in result.values():

        assert frame.index.equals(market.index)
        assert frame["trend_regime"].eq("bull").all()

        np.testing.assert_allclose(
            frame["net_return"],
            strategies["exp004"]["net_return"],
        )


def test_alignment_no_additional_shift(alignment_fixture):

    market, strategies = alignment_fixture

    result = align_economic_data(market, strategies)

    pd.testing.assert_series_equal(
        result["exp004"]["net_return"],
        strategies["exp004"]["net_return"],
    )


def test_alignment_missing_strategy(alignment_fixture):

    market, strategies = alignment_fixture

    strategies.pop("exp004")

    with pytest.raises(ValueError):
        align_economic_data(market, strategies)


def test_alignment_date_mismatch(alignment_fixture):

    market, strategies = alignment_fixture

    strategies["exp004"] = strategies["exp004"].iloc[1:]

    with pytest.raises(ValueError):
        align_economic_data(market, strategies)


def test_alignment_return_mismatch(alignment_fixture):

    market, strategies = alignment_fixture

    strategies["exp004"]["asset_return"] += 0.01

    with pytest.raises(ValueError):
        align_economic_data(market, strategies)


def test_alignment_fold_mismatch(alignment_fixture):

    market, strategies = alignment_fixture

    strategies["exp004"]["fold"] = 3

    with pytest.raises(ValueError):
        align_economic_data(market, strategies)


def test_alignment_probability_mismatch(alignment_fixture):

    market, strategies = alignment_fixture

    strategies["exp004"]["probability"] = 0.7

    with pytest.raises(ValueError):
        align_economic_data(market, strategies)


def test_alignment_noncausal_source(alignment_fixture):

    market, strategies = alignment_fixture

    market["source_date"] = market.index

    with pytest.raises(ValueError):
        align_economic_data(market, strategies)


def test_alignment_invalid_probability(alignment_fixture):

    market, strategies = alignment_fixture

    market["probability"] = 1.5

    with pytest.raises(ValueError):
        align_economic_data(market, strategies)


def test_loader_missing_hashes(tmp_path):

    config = {
        "directory": str(tmp_path),
        "strategies": list(STRATEGIES),
        "expected_sha256": {},
    }

    with pytest.raises(ValueError, match="Missing source hashes"):
        load_frozen_economic_data(config)


def test_loader_rejects_modified_source(tmp_path):

    filenames = [
        "paired_daily_returns.csv",
        "performance_summary.csv",
        *(f"{name}_daily.csv" for name in STRATEGIES),
    ]

    hashes = {}

    for name in filenames:
        (tmp_path / name).write_text(
            "modified",
            encoding="utf-8",
        )
        hashes[name] = "0" * 64

    config = {
        "directory": str(tmp_path),
        "strategies": list(STRATEGIES),
        "expected_sha256": hashes,
    }

    with pytest.raises(ValueError, match="Source hash mismatch"):
        load_frozen_economic_data(config)
