"""Joint regime-conditioned bootstrap statistics.

ATR Quant ML - BUILD 012 - EXP005.

Bootstrap indices must be generated from the complete
chronological sample before conditioning on regimes.
"""

from dataclasses import dataclass

import numpy as np


BOOTSTRAP_METRICS = (
    "annualized_mean_return_delta",
    "conditional_sharpe_delta",
    "mean_daily_log_return_delta",
)


@dataclass(frozen=True)
class RegimeBootstrapResult:

    observations: np.ndarray
    mean_return: np.ndarray
    volatility: np.ndarray
    sharpe: np.ndarray
    mean_log_return: np.ndarray
    deltas: np.ndarray


def indices_to_counts(indices, n_observations):
    """Convert each bootstrap trajectory into multiplicities."""

    if (
        isinstance(n_observations, (bool, np.bool_))
        or not isinstance(n_observations, (int, np.integer))
        or n_observations < 1
    ):
        raise ValueError("Invalid observation count")

    indices = np.asarray(indices)

    if indices.ndim != 2:
        raise ValueError("Indices must be two-dimensional")

    if indices.shape[0] == 0:
        raise ValueError("Empty bootstrap batch")

    if indices.shape[1] != n_observations:
        raise ValueError("Invalid trajectory length")

    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Indices must be integers")

    if np.any(indices < 0):
        raise ValueError("Negative bootstrap index")

    if np.any(indices >= n_observations):
        raise ValueError("Bootstrap index out of bounds")

    counts = np.empty(
        indices.shape,
        dtype=np.int64,
    )

    for row, sample in enumerate(indices):

        counts[row] = np.bincount(
            sample,
            minlength=n_observations,
        )

    return counts


class RegimeBootstrapEngine:
    """Evaluate frozen paired returns using common indices."""

    def __init__(
        self,
        returns,
        regime_masks,
        active_index=0,
        periods_per_year=252,
    ):

        returns = np.asarray(
            returns,
            dtype=np.float64,
        )

        masks = np.asarray(regime_masks)

        if returns.ndim != 2:
            raise ValueError("Returns must be two-dimensional")

        n_observations, n_strategies = returns.shape

        if n_observations < 1 or n_strategies < 2:
            raise ValueError("Insufficient return data")

        if not np.isfinite(returns).all():
            raise ValueError("Non-finite returns")

        if np.any(returns <= -1):
            raise ValueError("Returns must exceed -1")

        if masks.ndim != 2:
            raise ValueError("Masks must be two-dimensional")

        if masks.dtype != np.dtype(bool):
            raise ValueError("Masks must be boolean")

        if masks.shape[0] != n_observations:
            raise ValueError("Regime calendar mismatch")

        if masks.shape[1] == 0:
            raise ValueError("No regime masks")

        if not masks.any(axis=0).all():
            raise ValueError("Historically absent regime")

        if (
            isinstance(active_index, (bool, np.bool_))
            or not isinstance(active_index, (int, np.integer))
            or not 0 <= active_index < n_strategies
        ):
            raise ValueError("Invalid active strategy index")

        if (
            isinstance(periods_per_year, (bool, np.bool_))
            or not isinstance(periods_per_year, (int, np.integer))
            or periods_per_year < 1
        ):
            raise ValueError("Invalid annualization factor")

        self.n_observations = n_observations
        self.n_strategies = n_strategies
        self.n_regimes = masks.shape[1]

        self.active_index = active_index

        self.benchmark_indices = np.array([
            i for i in range(n_strategies)
            if i != active_index
        ])

        self.periods_per_year = periods_per_year

        self._regimes = []

        for column in range(self.n_regimes):

            selected = np.flatnonzero(
                masks[:, column]
            )

            values = returns[selected].copy()

            # Center moments for numerical stability.
            center = values.mean(axis=0)

            centered = values - center

            features = np.ascontiguousarray(
                np.concatenate(
                    [
                        centered,
                        centered ** 2,
                        np.log1p(values),
                    ],
                    axis=1,
                )
            )

            if not np.isfinite(features).all():
                raise ValueError("Non-finite moment features")

            self._regimes.append(
                (selected, center, features, values)
            )

    def evaluate_counts(self, counts):
        """Evaluate a batch of bootstrap multiplicities."""

        counts = np.asarray(counts)

        if counts.ndim != 2:
            raise ValueError("Counts must be two-dimensional")

        if counts.shape[0] == 0:
            raise ValueError("Empty count batch")

        if counts.shape[1] != self.n_observations:
            raise ValueError("Invalid count width")

        if not np.issubdtype(counts.dtype, np.integer):
            raise ValueError("Counts must be integers")

        if np.any(counts < 0):
            raise ValueError("Negative multiplicities")

        if not np.all(
            counts.sum(axis=1) == self.n_observations
        ):
            raise ValueError("Invalid trajectory size")

        batch = counts.shape[0]

        shape = (
            batch,
            self.n_regimes,
            self.n_strategies,
        )

        observations = np.zeros(
            (batch, self.n_regimes),
            dtype=np.int64,
        )

        mean = np.full(shape, np.nan)
        volatility = np.full(shape, np.nan)
        sharpe = np.full(shape, np.nan)
        log_mean = np.full(shape, np.nan)

        k = self.n_strategies

        for regime, item in enumerate(self._regimes):

            selected, center, features, values = item

            weights = np.ascontiguousarray(
                counts[:, selected],
                dtype=np.float64,
            )

            n = weights.sum(axis=1)

            observations[:, regime] = n.astype(
                np.int64
            )

            denominator = np.where(
                n > 0,
                n,
                np.nan,
            )[:, None]

            moments = (
                weights @ features
            ) / denominator

            centered_mean = moments[:, :k]

            second_moment = moments[:, k:2 * k]

            conditional_mean = (
                centered_mean + center
            )

            variance = (
                second_moment
                - centered_mean ** 2
            )

            # Reject material negative variance.
            tolerance = (
                64
                * np.finfo(np.float64).eps
                * np.maximum(
                    second_moment,
                    centered_mean ** 2,
                )
            )

            if np.any(variance < -tolerance):
                raise ValueError("Negative variance")

            variance = np.maximum(variance, 0.0)

            # Resolve near-degenerate samples directly.
            # Do not impose an arbitrary volatility floor.
            uncertain = (
                (n[:, None] > 0)
                & (variance <= tolerance)
            )

            for row, strategy in np.argwhere(uncertain):

                used = weights[row] > 0

                sample = values[used, strategy]

                if np.all(sample == sample[0]):

                    variance[row, strategy] = 0.0

                    conditional_mean[row, strategy] = (
                        sample[0]
                    )

                else:

                    w = weights[row, used]

                    m = np.average(
                        sample,
                        weights=w,
                    )

                    conditional_mean[row, strategy] = m

                    variance[row, strategy] = np.average(
                        (sample - m) ** 2,
                        weights=w,
                    )

            std = np.sqrt(variance)

            mean[:, regime] = conditional_mean

            volatility[:, regime] = std

            log_mean[:, regime] = moments[:, 2 * k:]

            sharpe[:, regime] = np.divide(
                conditional_mean
                * np.sqrt(self.periods_per_year),
                std,
                out=np.full_like(std, np.nan),
                where=std > 0,
            )

        active = self.active_index
        benchmarks = self.benchmark_indices

        mean_delta = (
            mean[:, :, active, None]
            - mean[:, :, benchmarks]
        ) * self.periods_per_year

        sharpe_delta = (
            sharpe[:, :, active, None]
            - sharpe[:, :, benchmarks]
        )

        log_delta = (
            log_mean[:, :, active, None]
            - log_mean[:, :, benchmarks]
        )

        deltas = np.stack(
            [mean_delta, sharpe_delta, log_delta],
            axis=-1,
        )

        return RegimeBootstrapResult(
            observations=observations,
            mean_return=mean,
            volatility=volatility,
            sharpe=sharpe,
            mean_log_return=log_mean,
            deltas=deltas,
        )

    def evaluate_indices(self, indices):
        """Evaluate complete chronological trajectories."""

        counts = indices_to_counts(
            indices,
            self.n_observations,
        )

        return self.evaluate_counts(counts)

    def observed(self):
        """Evaluate the original historical sample."""

        counts = np.ones(
            (1, self.n_observations),
            dtype=np.int64,
        )

        return self.evaluate_counts(counts)
