"""Mamdani fuzzy inference utilities for BATC trust scoring.

This module intentionally contains a small, deterministic fuzzy engine for the
Stage 2 trust-score prototype. The membership defaults below are provisional
engineering defaults only; they are not verified against the original paper.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

import numpy as np


DEFAULT_FUZZY_CONFIG: dict[str, Any] = {
    "input_ranges": {
        "confidence": (0.0, 1.0),
        "uncertainty": (0.0, 0.25),
        "bias": (0.0, 1.0),
    },
    "membership_functions": {
        "confidence": {
            "Low": {"type": "trapezoid", "params": [0.0, 0.0, 0.35, 0.60]},
            "Medium": {"type": "triangle", "params": [0.25, 0.50, 0.75]},
            "High": {"type": "trapezoid", "params": [0.40, 0.65, 1.0, 1.0]},
        },
        "uncertainty": {
            "Low": {"type": "trapezoid", "params": [0.0, 0.0, 0.05, 0.12]},
            "Medium": {"type": "triangle", "params": [0.08, 0.15, 0.22]},
            "High": {"type": "trapezoid", "params": [0.16, 0.22, 0.25, 0.25]},
        },
        "bias": {
            "Negligible": {"type": "trapezoid", "params": [0.0, 0.0, 0.08, 0.20]},
            "Low": {"type": "triangle", "params": [0.08, 0.20, 0.35]},
            "Moderate": {"type": "triangle", "params": [0.25, 0.50, 0.75]},
            "High": {"type": "trapezoid", "params": [0.60, 0.80, 1.0, 1.0]},
        },
    },
    "output_memberships": {
        "Very Low": {"type": "trapezoid", "params": [0.0, 0.0, 0.20, 0.35]},
        "Low": {"type": "triangle", "params": [0.15, 0.35, 0.55]},
        "Guarded": {"type": "triangle", "params": [0.35, 0.50, 0.65]},
        "High": {"type": "triangle", "params": [0.55, 0.75, 0.90]},
        "Very High": {"type": "trapezoid", "params": [0.75, 0.90, 1.0, 1.0]},
    },
    "output_grid_size": 2001,
    "fallback_label": "Guarded",
    "fallback_cts": 0.50,
}


def _resolve_config(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return a deep-copied fuzzy configuration with provisional engineering defaults."""
    merged = deepcopy(DEFAULT_FUZZY_CONFIG)
    if config is not None:
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping or None.")
        for key, value in config.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
    return merged


def _validate_numeric_scalar(value: float, *, name: str, lower: float, upper: float) -> float:
    """Validate a bounded scalar and return it as a float."""
    numeric = float(value)
    if not np.isfinite(numeric):
        raise ValueError(f"{name} must be finite.")
    if numeric < lower or numeric > upper:
        raise ValueError(f"{name} must lie within [{lower}, {upper}] but received {numeric}.")
    return numeric


def triangle_membership(value: float, low: float, mid: float, high: float) -> float:
    """Return the triangular membership degree for a scalar input."""
    if low > mid or mid > high:
        raise ValueError("Membership parameters must satisfy low <= mid <= high.")
    if value <= low:
        return 0.0
    if value == mid:
        return 1.0
    if low < value < mid:
        return (value - low) / (mid - low)
    if mid < value < high:
        return (high - value) / (high - mid)
    return 0.0


def trapezoid_membership(value: float, left: float, left_mid: float, right_mid: float, right: float) -> float:
    """Return the trapezoidal membership degree for a scalar input."""
    if left > left_mid or left_mid > right_mid or right_mid > right:
        raise ValueError(
            "Membership parameters must satisfy left <= left_mid <= right_mid <= right."
        )
    if value <= left or value >= right:
        return 0.0
    if left_mid <= value <= right_mid:
        return 1.0
    if left < value < left_mid:
        return (value - left) / (left_mid - left)
    if right_mid < value < right:
        return (right - value) / (right - right_mid)
    return 0.0


def _membership_value(value: float, *, variable: str, label: str, config: Mapping[str, Any]) -> float:
    """Evaluate the membership of a scalar in a configured linguistic set."""
    membership_map = config["membership_functions"][variable]
    if label not in membership_map:
        raise ValueError(f"Unknown membership label '{label}' for variable '{variable}'.")
    spec = membership_map[label]
    function_type = spec.get("type", "triangle")
    params = spec.get("params")
    if params is None or len(params) not in {3, 4}:
        raise ValueError(f"Membership definition for {variable}:{label} is malformed.")
    if function_type == "triangle":
        low, mid, high = params
        return triangle_membership(float(value), float(low), float(mid), float(high))
    if function_type == "trapezoid":
        left, left_mid, right_mid, right = params
        return trapezoid_membership(float(value), float(left), float(left_mid), float(right_mid), float(right))
    raise ValueError(f"Unsupported fuzzy membership type: {function_type!r}.")


def _output_membership(value: float, label: str, config: Mapping[str, Any]) -> float:
    """Evaluate an output membership function for a crisp CTS value."""
    output_map = config["output_memberships"]
    if label not in output_map:
        raise ValueError(f"Unknown output label '{label}'.")
    spec = output_map[label]
    params = spec["params"]
    function_type = spec.get("type", "triangle")
    if function_type == "triangle":
        low, mid, high = params
        return triangle_membership(float(value), float(low), float(mid), float(high))
    if function_type == "trapezoid":
        left, left_mid, right_mid, right = params
        return trapezoid_membership(float(value), float(left), float(left_mid), float(right_mid), float(right))
    raise ValueError(f"Unsupported output membership type: {function_type!r}.")


def mamdani_minimum(rule_strengths: list[float]) -> float:
    """Aggregate rule strengths using the minimum operator."""
    if not rule_strengths:
        raise ValueError("rule_strengths cannot be empty.")
    values = np.asarray(rule_strengths, dtype=float)
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("Rule strengths must be within the interval [0, 1].")
    return float(np.min(values))


def fuzzy_rule_output(rule_strength: float, output_value: float) -> float:
    """Return the clipped contribution of a rule with a singleton consequent."""
    if not 0.0 <= rule_strength <= 1.0:
        raise ValueError("rule_strength must be within [0, 1].")
    return float(min(rule_strength, output_value))


def _fuzzy_rule_base() -> list[dict[str, Any]]:
    """Return the eight exact Stage 2 Mamdani rules requested for the BATC trust system."""
    return [
        {
            "id": "R1",
            "antecedents": [("confidence", "High"), ("uncertainty", "Low"), ("bias", "Negligible")],
            "consequent": "Very High",
        },
        {
            "id": "R2",
            "antecedents": [("confidence", "High"), ("uncertainty", "Low"), ("bias", "Moderate")],
            "consequent": "Guarded",
        },
        {
            "id": "R3",
            "antecedents": [("confidence", "High"), ("uncertainty", "High")],
            "consequent": "Low",
        },
        {
            "id": "R4",
            "antecedents": [("confidence", "High"), ("uncertainty", "Low"), ("bias", "High")],
            "consequent": "Very Low",
        },
        {
            "id": "R5",
            "antecedents": [("confidence", "Medium"), ("uncertainty", "Medium"), ("bias", "Low")],
            "consequent": "Guarded",
        },
        {
            "id": "R6",
            "antecedents": [("confidence", "Low")],
            "consequent": "Very Low",
        },
        {
            "id": "R7",
            "antecedents": [("confidence", "High"), ("uncertainty", "Medium"), ("bias", "Low")],
            "consequent": "High",
        },
        {
            "id": "R8",
            "antecedents": [("confidence", "Medium"), ("uncertainty", "Low"), ("bias", "Moderate")],
            "consequent": "Low",
        },
    ]


def _evaluate_rule_strength(
    confidence: float,
    uncertainty: float,
    bias: float,
    *,
    rule: Mapping[str, Any],
    config: Mapping[str, Any],
) -> float:
    """Return the Mamdani firing strength for one rule, omitting Any-antecedents."""
    strengths: list[float] = []
    for variable, label in rule["antecedents"]:
        if label == "Any":
            continue
        value = {"confidence": confidence, "uncertainty": uncertainty, "bias": bias}[variable]
        strengths.append(_membership_value(value, variable=variable, label=label, config=config))
    if not strengths:
        return 0.0
    return mamdani_minimum(strengths)


def _centroid_defuzzify(aggregated_membership: np.ndarray, grid: np.ndarray) -> float:
    """Compute the centroid of an aggregated output membership curve."""
    if aggregated_membership.size == 0:
        raise ValueError("aggregated_membership cannot be empty.")
    numerator = float(np.sum(grid * aggregated_membership))
    denominator = float(np.sum(aggregated_membership))
    if denominator <= 0.0:
        raise ValueError("Aggregated output membership has zero mass; centroid is undefined.")
    return float(numerator / denominator)


def evaluate_fuzzy_trust(
    confidence: float,
    uncertainty: float,
    lfd: float,
    *,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a CTS from confidence, ensemble variance, and local fairness discrepancy.

    The default configuration is a provisional engineering default that is intentionally
    not claimed to match the original paper. The function returns a deterministic CTS in
    [0, 1] and exposes the firing rules plus whether the conservative fallback was used.
    """
    cfg = _resolve_config(config)
    confidence_value = _validate_numeric_scalar(confidence, name="confidence", lower=0.0, upper=1.0)
    uncertainty_value = _validate_numeric_scalar(uncertainty, name="uncertainty", lower=0.0, upper=1.0)
    lfd_value = _validate_numeric_scalar(lfd, name="lfd", lower=0.0, upper=1.0)

    values = {
        "confidence": confidence_value,
        "uncertainty": uncertainty_value,
        "bias": lfd_value,
    }

    fired_rules: list[dict[str, Any]] = []
    for rule in _fuzzy_rule_base():
        strength = _evaluate_rule_strength(
            confidence_value,
            uncertainty_value,
            lfd_value,
            rule=rule,
            config=cfg,
        )
        if strength > 0.0:
            fired_rules.append(
                {
                    "id": rule["id"],
                    "strength": float(strength),
                    "consequent": rule["consequent"],
                    "antecedents": list(rule["antecedents"]),
                }
            )

    output_grid = np.linspace(0.0, 1.0, int(cfg["output_grid_size"]))
    aggregated = np.zeros_like(output_grid, dtype=float)

    if fired_rules:
        for rule in fired_rules:
            output_label = rule["consequent"]
            clipped_membership = np.minimum(
                float(rule["strength"]),
                np.asarray([_output_membership(value, output_label, cfg) for value in output_grid]),
            )
            aggregated = np.maximum(aggregated, clipped_membership)
        cts = _centroid_defuzzify(aggregated, output_grid)
        fallback_used = False
        output_label = "Guarded"
        if not np.isfinite(cts):
            cts = float(cfg["fallback_cts"])
            fallback_used = True
            output_label = cfg["fallback_label"]
    else:
        cts = float(cfg["fallback_cts"])
        fallback_used = False
        output_label = cfg["fallback_label"]

    if not (0.0 <= cts <= 1.0):
        raise ValueError(f"Computed CTS is out of range [0, 1]: {cts}.")

    return {
        "cts": float(cts),
        "output_label": output_label,
        "fallback_used": bool(fallback_used),
        "fired_rules": fired_rules,
        "input_values": values,
    }


__all__ = [
    "DEFAULT_FUZZY_CONFIG",
    "evaluate_fuzzy_trust",
    "fuzzy_rule_output",
    "mamdani_minimum",
    "triangle_membership",
    "trapezoid_membership",
]
