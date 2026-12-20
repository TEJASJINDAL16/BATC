"""Uncertainty utilities for ensemble disagreement and predictive dispersion."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def mean_pairwise_disagreement(probabilities: np.ndarray) -> np.ndarray:
    """Return mean pairwise disagreement across model predictions for each sample.

    The expected input is an array shaped as (n_models, n_samples). Each row gives
    the probability estimates from one model. The output has one value per sample.
    """
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2:
        raise ValueError("probabilities must be a 2D array with shape (n_models, n_samples).")
    if p.shape[0] < 2:
        return np.zeros(p.shape[1], dtype=float)
    if not np.all(np.isfinite(p)):
        raise ValueError("probabilities contain non-finite values.")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("probabilities must lie in the interval [0, 1].")
    pairwise = np.abs(p[:, None, :] - p[None, :, :])
    disagreement = np.mean(pairwise, axis=(0, 1))
    return disagreement


def ensemble_variance(probabilities: np.ndarray) -> np.ndarray:
    """Return the variance of model probabilities for the positive class.

    This statistic measures disagreement between member models and should not be
    interpreted as a full estimate of predictive uncertainty.
    """
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2:
        raise ValueError("probabilities must be a 2D array with shape (n_models, n_samples).")
    if p.shape[0] == 0:
        raise ValueError("probabilities cannot be empty.")
    if not np.all(np.isfinite(p)):
        raise ValueError("probabilities contain non-finite values.")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("probabilities must lie in the interval [0, 1].")
    return np.var(p, axis=0)


def predictive_uncertainty(probabilities: np.ndarray) -> np.ndarray:
    """Return predictive uncertainty defined as 1 - max(p, 1 - p).

    Higher values indicate a less confident prediction, while maximally confident
    predictions sit near 0 and uncertain predictions near 0.5.
    """
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1:
        raise ValueError("probabilities must be a 1D array.")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("probabilities must lie in the interval [0, 1].")
    return 1.0 - np.maximum(p, 1.0 - p)


def combined_error_signal(
    confidence_uncertainty: np.ndarray,
    ensemble_variance_signal: np.ndarray | None = None,
    *,
    variance_weight: float = 0.5,
) -> np.ndarray:
    """Combine confidence-based uncertainty with an ensemble variance signal.

    The ensemble variance component is normalized to its empirical range before
    blending so the final score is comparable across samples.
    """
    baseline = np.asarray(confidence_uncertainty, dtype=float)
    if baseline.ndim != 1:
        raise ValueError("confidence_uncertainty must be a 1D array.")
    if ensemble_variance_signal is None:
        return baseline.copy()

    variance = np.asarray(ensemble_variance_signal, dtype=float)
    if variance.shape != baseline.shape:
        raise ValueError("confidence_uncertainty and ensemble_variance_signal must match in shape.")
    if variance.size == 0:
        return baseline.copy()
    if np.allclose(variance, 0.0):
        return baseline.copy()
    normalized = variance / np.max(variance)
    return (1.0 - variance_weight) * baseline + variance_weight * normalized


def error_detection_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Compute error-detection metrics for thresholded predictions.

    A prediction error is declared when the thresholded model prediction differs
    from the true label. A higher score means a higher estimated likelihood of error.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    if y.shape != s.shape:
        raise ValueError("y_true and scores must have the same shape.")
    if y.size == 0:
        raise ValueError("y_true and scores cannot be empty.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_true must be binary with values in {0, 1}.")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be between 0 and 1.")

    predictions = (s >= threshold).astype(int)
    error_indicator = (predictions != y).astype(int)
    error_prevalence = float(np.mean(error_indicator))
    n_positive = int(np.sum(error_indicator))
    n_negative = int(np.sum(1 - error_indicator))

    if np.unique(error_indicator).size < 2:
        auroc = float("nan")
        auprc = float("nan")
    else:
        auroc = float(roc_auc_score(error_indicator, s))
        auprc = float(average_precision_score(error_indicator, s))

    return {
        "threshold": float(threshold),
        "error_prevalence": error_prevalence,
        "n_positive": n_positive,
        "n_negative": n_negative,
        "auroc": auroc,
        "auprc": auprc,
    }


__all__ = [
    "combined_error_signal",
    "ensemble_variance",
    "error_detection_metrics",
    "mean_pairwise_disagreement",
    "predictive_uncertainty",
]
