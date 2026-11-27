"""Logistic regression benchmark."""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_logistic_model(
    c: float = 1.0,
) -> Pipeline:
    """Create a standardized logistic regression pipeline."""

    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                C=c,
                max_iter=2000,
                random_state=42,
            ),
        ),
    ])
