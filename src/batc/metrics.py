"""Evaluation utilities for predictive quality and subgroup summaries."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score


def sample_count(y_true: np.ndarray) -> int:
    """Return the number of samples in the labelled partition."""
    y = np.asarray(y_true)
    return int(y.size)


def positive_prevalence(y_true: np.ndarray) -> float:
    """Return the positive-class prevalence for a binary target array."""
    y = np.asarray(y_true)
    if y.size == 0:
        raise ValueError("y_true cannot be empty.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Positive prevalence requires binary labels in {0, 1}.")
    return float(np.mean(y == 1))


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute classification accuracy."""
    y = np.asarray(y_true)
    pred = np.asarray(y_pred)
    if y.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    return float(accuracy_score(y, pred))


def brier_score(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Compute the Brier score for binary target probabilities."""
    y = np.asarray(y_true)
    p = np.asarray(probabilities, dtype=float)
    if y.shape != p.shape:
        raise ValueError("y_true and probabilities must have the same shape.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Brier score requires binary labels in {0, 1}.")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("Probabilities must lie within [0, 1].")
    return float(brier_score_loss(y, p))


def log_loss_score(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Compute the binary log loss for probability predictions."""
    y = np.asarray(y_true)
    p = np.asarray(probabilities, dtype=float)
    if y.shape != p.shape:
        raise ValueError("y_true and probabilities must have the same shape.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Log loss requires binary labels in {0, 1}.")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("Probabilities must lie within [0, 1].")
    return float(log_loss(y, p, labels=[0, 1]))


def auroc(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Compute AUROC and return NaN when the partition contains only one class."""
    y = np.asarray(y_true)
    p = np.asarray(probabilities, dtype=float)
    if y.shape != p.shape:
        raise ValueError("y_true and probabilities must have the same shape.")
    if y.size == 0:
        raise ValueError("y_true cannot be empty.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("AUROC requires binary labels in {0, 1}.")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("Probabilities must lie within [0, 1].")
    unique_labels = np.unique(y)
    if unique_labels.size < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def subgroup_sample_counts(protected: np.ndarray) -> dict[str, int]:
    """Return the number of examples per protected-attribute value."""
    values = np.asarray(protected)
    if values.size == 0:
        raise ValueError("protected cannot be empty.")
    counts = {}
    for value in np.unique(values[~pd_isna(values)]):
        counts[str(value)] = int(np.sum(values == value))
    return counts


def subgroup_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    protected: np.ndarray,
) -> list[dict[str, float | int | str]]:
    """Compute basic predictive metrics per protected-attribute group.

    This is a grouped summary for evaluation, not a fairness guarantee.
    """
    y = np.asarray(y_true)
    p = np.asarray(probabilities, dtype=float)
    groups = np.asarray(protected)
    if y.shape != p.shape or y.shape != groups.shape:
        raise ValueError("y_true, probabilities, and protected must have the same shape.")

    result: list[dict[str, float | int | str]] = []
    for group_value in np.unique(groups[~pd_isna(groups)]):
        mask = groups == group_value
        y_group = y[mask]
        p_group = p[mask]
        y_pred = (p_group >= 0.5).astype(int)
        result.append(
            {
                "group": str(group_value),
                "count": int(mask.sum()),
                "accuracy": accuracy(y_group, y_pred),
                "auroc": auroc(y_group, p_group),
                "brier_score": brier_score(y_group, p_group),
                "prevalence": positive_prevalence(y_group),
            }
        )
    return result


def pd_isna(values: np.ndarray) -> np.ndarray:
    """A simple NaN mask for arrays that may contain object values."""
    return np.array([value != value for value in np.asarray(values, dtype=object)])


__all__ = [
    "accuracy",
    "auroc",
    "brier_score",
    "log_loss_score",
    "positive_prevalence",
    "sample_count",
    "subgroup_metrics",
    "subgroup_sample_counts",
]
