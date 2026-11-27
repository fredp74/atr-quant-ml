from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from atr_quant_ml.backtesting.portfolio_allocation import (
    build_candidates,
    run_portfolio_walk_forward,
    select_allocation,
)


@pytest.fixture
def config():
    return yaml.safe_load(
        Path(
            "configs/portfolio_allocation_exp006.yaml"
        ).read_text(encoding="utf-8")
    )


@pytest.fixture
def dataset():
    rng = np.random.default_rng(42)
    n = 500

    return pd.DataFrame({
        "probability": rng.uniform(0.3, 0.8, n),
        "asset_return": rng.normal(0.0004, 0.01, n),
        "fold": np.repeat(np.arange(1, 6), 100),
        "trend_regime": np.resize(
            ["bull", "sideways", "bear"], n
        ),
    }, index=pd.bdate_range("2000-01-03", periods=n))


def test_candidate_universe(dataset, config):
    result = build_candidates(dataset, config)

    assert result.shape == (500, 21)
    assert result.index.equals(dataset.index)
    assert np.isfinite(result.to_numpy()).all()
    assert result.ge(0).all().all()
    assert result.le(1).all().all()


def test_candidate_prefix_invariance(dataset, config):
    full = build_candidates(dataset, config)
    prefix = build_candidates(dataset.iloc[:250], config)

    pd.testing.assert_frame_equal(
        full.iloc[:250], prefix
    )


def test_return_causality(dataset, config):
    original = build_candidates(dataset, config)

    modified = dataset.copy()
    modified.iloc[
        250:, modified.columns.get_loc("asset_return")
    ] = 0.10

    changed = build_candidates(modified, config)

    pd.testing.assert_frame_equal(
        original.iloc[:252],
        changed.iloc[:252],
    )


def test_walk_forward_coverage(dataset, config):
    result = run_portfolio_walk_forward(dataset, config)

    assert len(result["daily"]) == 400
    assert len(result["selections"]) == 4
    assert len(result["calibration_scores"]) == 84

    assert result["selections"][
        "calibration_observations"
    ].tolist() == [98, 198, 298, 398]

    assert result["daily"].index.equals(
        dataset.index[100:]
    )

    assert result["metrics"]["final_position"] == 0


def test_selection_no_future_returns(dataset, config):
    original = run_portfolio_walk_forward(dataset, config)

    modified = dataset.copy()
    modified.iloc[
        98:, modified.columns.get_loc("asset_return")
    ] = -0.02

    changed = run_portfolio_walk_forward(modified, config)

    pd.testing.assert_frame_equal(
        original["calibration_scores"].iloc[:21],
        changed["calibration_scores"].iloc[:21],
    )


def test_fallback(dataset, config):
    candidates = pd.DataFrame(
        {"cash": 0.0},
        index=dataset.index,
    )

    selected, scores = select_allocation(
        dataset["asset_return"],
        candidates,
        config,
    )

    assert selected is None
    assert not scores["eligible"].any()


def test_continuous_execution(dataset, config):
    result = run_portfolio_walk_forward(dataset, config)
    daily = result["daily"]

    w = daily["position"]
    r = daily["asset_return"]

    drifted = w * (1 + r) / (1 + w * r)

    expected = (
        w - drifted.shift(1).fillna(0)
    ).abs()

    expected.iloc[-1] += drifted.iloc[-1]

    np.testing.assert_allclose(
        daily["turnover"], expected
    )


def test_invalid_probability(dataset, config):
    dataset.loc[dataset.index[0], "probability"] = 1.5

    with pytest.raises(ValueError):
        build_candidates(dataset, config)


def test_invalid_calibration_gap(dataset, config):
    config["data"]["calibration_return_gap"] = 0

    with pytest.raises(ValueError):
        run_portfolio_walk_forward(dataset, config)
