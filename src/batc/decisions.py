"""Review allocation, budgeted selection, and CTS-to-action policy logic."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


DEFAULT_CTS_DECISION_CONFIG: dict[str, float] = {
    "reject_threshold": 0.40,
    "accept_threshold": 0.70,
}


def _resolve_cts_thresholds(
    config: Mapping[str, Any] | None = None,
    *,
    reject_threshold: float | None = None,
    accept_threshold: float | None = None,
) -> tuple[float, float]:
    """Resolve the configurable reject/accept thresholds for CTS decisions."""
    if config is not None and not isinstance(config, Mapping):
        raise TypeError("config must be a mapping or None.")

    resolved: dict[str, float] = dict(DEFAULT_CTS_DECISION_CONFIG)
    if config is not None:
        nested = config.get("cts_decision") if isinstance(config.get("cts_decision"), Mapping) else None
        if nested is not None:
            resolved.update({k: float(v) for k, v in nested.items() if k in resolved})
        for key in ("reject_threshold", "accept_threshold"):
            if key in config:
                resolved[key] = float(config[key])

    if reject_threshold is not None:
        resolved["reject_threshold"] = float(reject_threshold)
    if accept_threshold is not None:
        resolved["accept_threshold"] = float(accept_threshold)

    reject = float(resolved["reject_threshold"])
    accept = float(resolved["accept_threshold"])
    if not np.isfinite(reject) or not np.isfinite(accept):
        raise ValueError("Decision thresholds must be finite numbers.")
    if not 0.0 <= reject < accept <= 1.0:
        raise ValueError(
            "Decision thresholds must satisfy 0 <= reject_threshold < accept_threshold <= 1.0."
        )
    return reject, accept


def _validate_cts_scalar(score: float, *, reject_threshold: float, accept_threshold: float) -> float:
    """Validate a single CTS value and return it as a float."""
    if score is None:
        raise ValueError("CTS score cannot be None.")
    numeric = float(score)
    if not np.isfinite(numeric):
        raise ValueError("CTS score must be finite.")
    if not 0.0 <= numeric <= 1.0:
        raise ValueError(f"CTS score must lie within [0, 1] but received {numeric}.")
    if reject_threshold >= accept_threshold:
        raise ValueError("Decision thresholds are invalid.")
    return numeric


def cts_to_action(
    cts: float | np.ndarray | list[float] | tuple[float, ...],
    *,
    config: Mapping[str, Any] | None = None,
    reject_threshold: float | None = None,
    accept_threshold: float | None = None,
) -> str | np.ndarray:
    """Map a CTS (or batch of CTS values) to an action label.

    The action policy is intentionally simple and consistent with the project's stage 3
    decision layer: values below the reject threshold are rejected, in-range values are
    reviewed, and values above the accept threshold are accepted. The interpretation is
    about trust in the prediction, not the predicted class label.
    """
    reject_value, accept_value = _resolve_cts_thresholds(
        config,
        reject_threshold=reject_threshold,
        accept_threshold=accept_threshold,
    )

    if isinstance(cts, (list, tuple, np.ndarray)):
        values = np.asarray(cts, dtype=object)
        if values.size == 0:
            return np.asarray([], dtype=object)
        result = np.empty(values.shape, dtype=object)
        for idx, item in np.ndenumerate(values):
            result[idx] = cts_to_action(
                item,
                config=config,
                reject_threshold=reject_value,
                accept_threshold=accept_value,
            )
        return result

    numeric = _validate_cts_scalar(cts, reject_threshold=reject_value, accept_threshold=accept_value)
    if numeric < reject_value:
        return "REJECT"
    if numeric <= accept_value:
        return "REVIEW"
    return "ACCEPT"


def decision_from_cts(
    cts: float | np.ndarray | list[float] | tuple[float, ...],
    *,
    config: Mapping[str, Any] | None = None,
    reject_threshold: float | None = None,
    accept_threshold: float | None = None,
) -> str | np.ndarray:
    """Backward-compatible alias for the CTS-to-action mapping."""
    return cts_to_action(
        cts,
        config=config,
        reject_threshold=reject_threshold,
        accept_threshold=accept_threshold,
    )


def cts_to_decision(
    cts: float | np.ndarray | list[float] | tuple[float, ...],
    *,
    config: Mapping[str, Any] | None = None,
    reject_threshold: float | None = None,
    accept_threshold: float | None = None,
) -> str | np.ndarray:
    """Alias matching the explicit CTS-to-decision naming used in the stage 3 API."""
    return cts_to_action(
        cts,
        config=config,
        reject_threshold=reject_threshold,
        accept_threshold=accept_threshold,
    )


def review_budget_count(n_samples: int, budget_fraction: float) -> int:
    """Return the integer number of review slots implied by a budget fraction."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if not 0.0 < budget_fraction < 1.0:
        raise ValueError("budget_fraction must lie in the open interval (0, 1).")
    return max(1, int(round(n_samples * budget_fraction)))


def review_selection(scores: np.ndarray, budget_fraction: float) -> np.ndarray:
    """Select the highest-scoring indices under a fixed review budget."""
    score_array = np.asarray(scores, dtype=float)
    if score_array.ndim != 1:
        raise ValueError("scores must be a one-dimensional array.")
    if score_array.size == 0:
        raise ValueError("scores cannot be empty.")
    n_to_review = review_budget_count(score_array.size, budget_fraction)
    order = np.argsort(score_array)[::-1]
    return order[:n_to_review]


__all__ = [
    "DEFAULT_CTS_DECISION_CONFIG",
    "cts_to_action",
    "cts_to_decision",
    "decision_from_cts",
    "review_budget_count",
    "review_selection",
]
