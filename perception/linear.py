"""Standardised logistic regression stored as plain numbers, so scoring needs only numpy."""

import numpy as np


def fit(x: np.ndarray, y: np.ndarray, alpha: float) -> dict:
    """Class-balanced fit; alpha is the L2 penalty on the standardised features."""
    from sklearn.linear_model import LogisticRegression

    mean, std = x.mean(axis=0), x.std(axis=0).clip(1e-9)
    lr = LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=5000).fit((x - mean) / std, y)
    return {"mean": mean.tolist(), "std": std.tolist(), "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}


def predict(model: dict, x: np.ndarray) -> np.ndarray:
    z = (np.asarray(x) - model["mean"]) / model["std"]
    return 1.0 / (1.0 + np.exp(-(z @ np.asarray(model["coef"]) + model["intercept"])))
