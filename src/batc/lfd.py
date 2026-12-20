"""Local fairness discrepancy utilities.

The implementation below follows the project's Stage 1 specification for a local,
protected-attribute-aware discrepancy metric. It is intentionally conservative:
for a valid neighborhood, the function compares the positive-prediction rates of the
binary protected groups in the selected nearest-neighbor set and raises an error when
one group is absent or the neighborhood is malformed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def validate_neighborhood_size(k: int, n_samples: int, *, min_support: int = 1) -> int:
    """Validate a neighborhood size and ensure it conforms to the sample count."""
    if not isinstance(k, int):
        raise TypeError("k must be an integer neighborhood size.")
    if k <= 0:
        raise ValueError("k must be positive.")
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if k > n_samples:
        raise ValueError(f"k={k} cannot exceed the number of samples ({n_samples}).")
    if k < min_support:
        raise ValueError(f"k={k} is below the minimum support threshold ({min_support}).")
    return k


def _as_2d_numeric_matrix(values: Any, *, name: str) -> np.ndarray:
    """Convert array-like inputs to a finite 2D numeric matrix."""
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a 1D or 2D numeric array.")
    if matrix.size == 0:
        raise ValueError(f"{name} cannot be empty.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} contains non-finite values.")
    return matrix


def _extract_protected_vector(
    reference_protected: Any,
    *,
    protected_attribute: str | None = None,
) -> np.ndarray:
    """Normalize protected metadata to a 1D vector of group labels."""
    if isinstance(reference_protected, pd.DataFrame):
        if protected_attribute is None:
            if reference_protected.shape[1] != 1:
                raise ValueError(
                    "reference_protected must be a 1D vector or a single-column DataFrame; "
                    "when passing multiple columns, set protected_attribute explicitly."
                )
            protected_output = reference_protected.iloc[:, 0].to_numpy()
        else:
            if protected_attribute not in reference_protected.columns:
                raise ValueError(
                    f"Protected attribute '{protected_attribute}' was not found in the metadata."
                )
            protected_output = reference_protected[protected_attribute].to_numpy()
    elif isinstance(reference_protected, pd.Series):
        protected_output = reference_protected.to_numpy()
    else:
        protected_output = np.asarray(reference_protected)

    protected_vector = np.asarray(protected_output).reshape(-1)
    if protected_vector.size == 0:
        raise ValueError("reference_protected cannot be empty.")
    if np.any(pd.isna(protected_vector)):
        raise ValueError("reference_protected contains missing group labels.")
    return protected_vector


def _binary_group_discrepancy_from_neighbors(
    neighbor_protected: np.ndarray,
    neighbor_predictions: np.ndarray,
) -> float:
    """Return the absolute positive-rate gap for a binary protected attribute."""
    unique_groups = np.unique(neighbor_protected)
    if unique_groups.size != 2:
        raise ValueError(
            "Neighborhood must contain both protected groups for a two-group LFD calculation; "
            f"observed groups={list(unique_groups)}. "
            "For multi-valued metadata like race, pre-code a binary comparison before calling this function."
        )

    group_rates: dict[str, float] = {}
    for group_value in unique_groups:
        mask = neighbor_protected == group_value
        support = int(np.count_nonzero(mask))
        if support == 0:
            raise ValueError(
                f"Protected group '{group_value}' is missing from the selected nearest neighbors."
            )
        group_rates[str(group_value)] = float(np.mean(neighbor_predictions[mask]))

    if len(group_rates) != 2:
        raise ValueError("Local fairness discrepancy requires exactly two protected groups in the neighborhood.")

    first_group, second_group = list(group_rates.keys())
    discrepancy = abs(group_rates[first_group] - group_rates[second_group])
    if not (0.0 <= discrepancy <= 1.0):
        raise ValueError(f"Computed LFD is out of range [0, 1]: {discrepancy}.")
    return float(discrepancy)


def local_fairness_discrepancy(
    query_features: Any,
    reference_features: Any,
    reference_protected: Any,
    reference_predictions: Any,
    *,
    protected_attribute: str | None = None,
    k: int = 50,
    min_support: int = 1,
) -> float:
    """Compute a local fairness discrepancy score for a single query instance.

    The function expects the model-space features used by the trained estimator, with
    protected attributes and target labels excluded from the distance calculation.
    This implementation uses Euclidean distance in the reference feature space and
    evaluates the mean positive-prediction rate within the K nearest neighbors.
    """
    query = _as_2d_numeric_matrix(query_features, name="query_features")
    reference = _as_2d_numeric_matrix(reference_features, name="reference_features")
    if query.shape[1] != reference.shape[1]:
        raise ValueError(
            "query_features and reference_features must be a 1D or 2D numeric array with matching column counts; "
            f"got {query.shape[1]} and {reference.shape[1]}."
        )
    if query.shape[0] != 1:
        raise ValueError("query_features must describe exactly one row.")
    if reference.shape[0] == 0:
        raise ValueError("reference_features cannot be empty.")

    validate_neighborhood_size(int(k), reference.shape[0], min_support=min_support)

    protected_vector = _extract_protected_vector(
        reference_protected,
        protected_attribute=protected_attribute,
    )
    if protected_vector.shape[0] != reference.shape[0]:
        raise ValueError(
            "reference_protected must have the same number of rows as reference_features; "
            f"got {protected_vector.shape[0]} and {reference.shape[0]}."
        )

    predictions = np.asarray(reference_predictions, dtype=float).reshape(-1)
    if predictions.shape[0] != reference.shape[0]:
        raise ValueError(
            "reference_predictions must have the same length as reference_features; "
            f"got {predictions.shape[0]} and {reference.shape[0]}."
        )
    if not np.all(np.isfinite(predictions)):
        raise ValueError("reference_predictions contains non-finite values.")
    if np.any((predictions < 0.0) | (predictions > 1.0)):
        raise ValueError("reference_predictions must be probability values in [0, 1].")

    distances = np.linalg.norm(reference - query[0], axis=1)
    neighbor_indices = np.argsort(distances)[: int(k)]
    neighbor_protected = protected_vector[neighbor_indices]
    neighbor_predictions = (predictions[neighbor_indices] >= 0.5).astype(int)
    return _binary_group_discrepancy_from_neighbors(neighbor_protected, neighbor_predictions)


def multigroup_local_fairness_discrepancy(
    query_features: Any,
    reference_features: Any,
    reference_protected: Any,
    reference_predictions: Any,
    *,
    protected_attribute: str | None = None,
    k: int = 50,
    min_support: int = 1,
) -> float:
    """Compute the spread between the highest and lowest positive-rate group in a neighborhood.

    This helper is intended for multi-valued attributes such as `race`, where the
    binary-group LFD helper is not applicable. The score is the difference between
    the maximum and minimum positive-prediction rates across the represented groups in
    the K-nearest-neighbor set.
    """
    query = _as_2d_numeric_matrix(query_features, name="query_features")
    reference = _as_2d_numeric_matrix(reference_features, name="reference_features")
    if query.shape[1] != reference.shape[1]:
        raise ValueError(
            "query_features and reference_features must be a 1D or 2D numeric array with matching column counts; "
            f"got {query.shape[1]} and {reference.shape[1]}."
        )
    if query.shape[0] != 1:
        raise ValueError("query_features must describe exactly one row.")
    if reference.shape[0] == 0:
        raise ValueError("reference_features cannot be empty.")

    validate_neighborhood_size(int(k), reference.shape[0], min_support=min_support)

    protected_vector = _extract_protected_vector(
        reference_protected,
        protected_attribute=protected_attribute,
    )
    if protected_vector.shape[0] != reference.shape[0]:
        raise ValueError(
            "reference_protected must have the same number of rows as reference_features; "
            f"got {protected_vector.shape[0]} and {reference.shape[0]}."
        )

    predictions = np.asarray(reference_predictions, dtype=float).reshape(-1)
    if predictions.shape[0] != reference.shape[0]:
        raise ValueError(
            "reference_predictions must have the same length as reference_features; "
            f"got {predictions.shape[0]} and {reference.shape[0]}."
        )
    if not np.all(np.isfinite(predictions)):
        raise ValueError("reference_predictions contains non-finite values.")
    if np.any((predictions < 0.0) | (predictions > 1.0)):
        raise ValueError("reference_predictions must be probability values in [0, 1].")

    distances = np.linalg.norm(reference - query[0], axis=1)
    neighbor_indices = np.argsort(distances)[: int(k)]
    neighbor_protected = protected_vector[neighbor_indices]
    neighbor_predictions = (predictions[neighbor_indices] >= 0.5).astype(int)
    unique_groups = np.unique(neighbor_protected)
    if unique_groups.size < 2:
        raise ValueError(
            "Neighborhood must contain at least two represented groups for a multigroup LFD calculation; "
            f"observed groups={list(unique_groups)}."
        )

    group_rates: list[float] = []
    for group_value in unique_groups:
        mask = neighbor_protected == group_value
        support = int(np.count_nonzero(mask))
        if support < min_support:
            raise ValueError(
                f"Protected group '{group_value}' has support {support}, below the minimum threshold {min_support}."
            )
        positive_rate = float(np.mean(neighbor_predictions[mask]))
        group_rates.append(positive_rate)

    discrepancy = float(np.max(group_rates) - np.min(group_rates))
    if not (0.0 <= discrepancy <= 1.0):
        raise ValueError(f"Computed multigroup LFD is out of range [0, 1]: {discrepancy}.")
    return discrepancy


__all__ = [
    "local_fairness_discrepancy",
    "multigroup_local_fairness_discrepancy",
    "validate_neighborhood_size",
]
