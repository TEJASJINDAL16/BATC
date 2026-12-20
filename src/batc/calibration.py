"""Calibration utilities and calibration-metric helpers.

This module provides the probability-calibration assessment and simple calibration
baselines needed for the Adult benchmark extension. The implementation is CPU-safe,
keeps the validation/test split intact, and avoids using test labels during fitting.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def _validate_probability_vector(probabilities: np.ndarray) -> np.ndarray:
    """Convert a probability vector to a numeric array and validate bounds."""
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 1:
        raise ValueError("probabilities must be a 1D array.")
    if values.size == 0:
        raise ValueError("probabilities cannot be empty.")
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("Probability values must lie within [0, 1].")
    return values


def brier_score(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Compute the Brier score for binary outcomes with probability estimates."""
    y = np.asarray(y_true, dtype=float)
    p = _validate_probability_vector(probabilities)
    if y.shape != p.shape:
        raise ValueError("y_true and probabilities must have identical shapes.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_true must be binary with values in {0, 1}.")
    return float(np.mean((y - p) ** 2))


def expected_calibration_error(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    bins: int = 10,
    min_bin_count: int = 1,
) -> float:
    """Compute expected calibration error with fixed confidence bins."""
    y = np.asarray(y_true, dtype=float)
    p = _validate_probability_vector(probabilities)
    if y.shape != p.shape:
        raise ValueError("y_true and probabilities must have identical shapes.")
    if bins <= 0:
        raise ValueError("bins must be positive.")
    if min_bin_count < 1:
        raise ValueError("min_bin_count must be at least 1.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_true must be binary with values in {0, 1}.")

    bin_edges = np.linspace(0.0, 1.0, bins + 1)
    total_error = 0.0
    total_count = 0

    for index in range(bins):
        lower, upper = bin_edges[index], bin_edges[index + 1]
        if index == bins - 1:
            mask = (p >= lower) & (p <= upper)
        else:
            mask = (p >= lower) & (p < upper)
        count = int(np.sum(mask))
        if count < min_bin_count:
            continue
        avg_conf = float(np.mean(p[mask]))
        avg_acc = float(np.mean(y[mask]))
        total_error += count * abs(avg_acc - avg_conf)
        total_count += count

    if total_count == 0:
        return 0.0
    return float(total_error / total_count)


def reliability_diagram_data(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    bins: int = 10,
) -> dict[str, Any]:
    """Return calibration-bin statistics for reliability-plot generation."""
    y = np.asarray(y_true, dtype=float)
    p = _validate_probability_vector(probabilities)
    if y.shape != p.shape:
        raise ValueError("y_true and probabilities must have identical shapes.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_true must be binary with values in {0, 1}.")

    bin_edges = np.linspace(0.0, 1.0, bins + 1)
    bin_centers: list[float] = []
    avg_confidence: list[float] = []
    avg_accuracy: list[float] = []
    counts: list[int] = []

    for index in range(bins):
        lower, upper = bin_edges[index], bin_edges[index + 1]
        if index == bins - 1:
            mask = (p >= lower) & (p <= upper)
        else:
            mask = (p >= lower) & (p < upper)
        count = int(np.sum(mask))
        bin_centers.append(float((lower + upper) / 2.0))
        if count == 0:
            avg_confidence.append(np.nan)
            avg_accuracy.append(np.nan)
            counts.append(0)
        else:
            avg_confidence.append(float(np.mean(p[mask])))
            avg_accuracy.append(float(np.mean(y[mask])))
            counts.append(count)

    return {
        "bins": bins,
        "bin_edges": bin_edges,
        "bin_centers": bin_centers,
        "avg_confidence": avg_confidence,
        "avg_accuracy": avg_accuracy,
        "counts": counts,
    }


def fit_calibration_model(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    method: str = "platt",
    random_state: int = 7,
) -> Any:
    """Fit a simple calibration transform using validation labels and probabilities."""
    y = np.asarray(y_true, dtype=int)
    p = _validate_probability_vector(probabilities)
    if y.shape != p.shape:
        raise ValueError("y_true and probabilities must have identical shapes.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_true must be binary with values in {0, 1}.")

    if np.unique(y).size < 2 or np.allclose(p, p[0]):
        return {"method": "identity", "model": None}

    method_name = str(method).lower()
    if method_name == "platt":
        clipped = np.clip(p, 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped / (1.0 - clipped))
        model = LogisticRegression(max_iter=2000, random_state=random_state)
        model.fit(logits.reshape(-1, 1), y)
        return {"method": "platt", "model": model}

    if method_name == "isotonic":
        model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        model.fit(p, y)
        return {"method": "isotonic", "model": model}

    raise ValueError(f"Unsupported calibration method: {method!r}. Use 'platt' or 'isotonic'.")


def apply_calibration(
    probabilities: np.ndarray,
    calibrator: Any,
) -> np.ndarray:
    """Apply a fitted calibration model to a probability vector."""
    p = _validate_probability_vector(probabilities)
    if calibrator is None:
        return p.copy()
    if not isinstance(calibrator, dict):
        raise TypeError("calibrator must be a dict returned by fit_calibration_model().")

    method_name = str(calibrator.get("method", "identity")).lower()
    model = calibrator.get("model")
    if model is None or method_name == "identity":
        return p.copy()

    if method_name == "platt":
        clipped = np.clip(p, 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped / (1.0 - clipped))
        calibrated = model.predict_proba(logits.reshape(-1, 1))[:, 1]
        return np.clip(calibrated, 0.0, 1.0)

    if method_name == "isotonic":
        calibrated = model.predict(np.clip(p, 0.0, 1.0))
        return np.clip(calibrated, 0.0, 1.0)

    raise ValueError(f"Unsupported calibration method record: {calibrator!r}")


def calibrate_probabilities(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    new_probabilities: np.ndarray,
    *,
    method: str = "platt",
    random_state: int = 7,
) -> np.ndarray:
    """Fit on the provided labels/probabilities and transform the new probability vector."""
    calibrator = fit_calibration_model(
        y_true,
        probabilities,
        method=method,
        random_state=random_state,
    )
    return apply_calibration(new_probabilities, calibrator)


__all__ = [
    "apply_calibration",
    "brier_score",
    "calibrate_probabilities",
    "expected_calibration_error",
    "fit_calibration_model",
    "reliability_diagram_data",
]
