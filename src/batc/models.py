"""CPU-compatible probabilistic models and a uniform-weight ensemble interface."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from batc.data import build_preprocessor


def validate_ensemble_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize the ensemble configuration dictionary."""
    if not isinstance(config, dict):
        raise TypeError("Ensemble configuration must be a dictionary.")

    model_names = config.get("model_names")
    if model_names is None:
        model_names = [
            "logistic_regression",
            "random_forest",
            "extra_trees",
            "hist_gradient_boosting",
        ]
    if not isinstance(model_names, list) or not model_names:
        raise ValueError("model_names must be a non-empty list of model identifiers.")

    allowed = {
        "logistic_regression",
        "random_forest",
        "extra_trees",
        "hist_gradient_boosting",
    }
    invalid = [name for name in model_names if name not in allowed]
    if invalid:
        raise ValueError(
            f"Unsupported model names: {invalid}. Allowed names are {sorted(allowed)}."
        )

    random_state = int(config.get("random_seed", 7))
    n_estimators = int(config.get("n_estimators", 200))
    if n_estimators <= 0:
        raise ValueError("n_estimators must be a positive integer.")

    return {
        "model_names": [str(name) for name in model_names],
        "random_seed": random_state,
        "n_estimators": n_estimators,
    }


def build_ensemble_config(raw_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Construct a clean ensemble configuration for model training."""
    config = raw_config or {}
    if not isinstance(config, dict):
        raise TypeError("raw_config must be a mapping or None.")
    return validate_ensemble_config(config)


def _make_model(model_name: str, *, random_state: int, n_estimators: int) -> Any:
    """Instantiate a single probabilistic classifier from the configured ensemble."""
    if model_name == "logistic_regression":
        return LogisticRegression(max_iter=2000, random_state=random_state)
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
        )
    if model_name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
        )
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            random_state=random_state,
            max_depth=10,
            learning_rate=0.05,
            max_leaf_nodes=31,
        )
    raise ValueError(f"Unsupported model name: {model_name}")


def fit_ensemble(
    X_train: Any,
    y_train: Any,
    config: dict[str, Any] | None = None,
    *,
    preprocessor: Any | None = None,
    random_state: int | None = None,
) -> dict[str, Pipeline]:
    """Train a uniform-weight ensemble over a small set of probabilistic classifiers."""
    ensemble_config = validate_ensemble_config(config or {})
    seed = int(random_state if random_state is not None else ensemble_config["random_seed"])

    if preprocessor is None and hasattr(X_train, "columns"):
        preprocessor = build_preprocessor(X_train, protected_attributes=[], target_column=None)

    trained: dict[str, Pipeline] = {}
    for model_name in ensemble_config["model_names"]:
        estimator = _make_model(
            model_name, random_state=seed, n_estimators=ensemble_config["n_estimators"]
        )
        steps = []
        if preprocessor is not None:
            steps.append(("preprocess", preprocessor))
        steps.append(("model", estimator))
        pipeline = Pipeline(steps=steps)
        pipeline.fit(X_train, y_train)
        trained[model_name] = pipeline
    return trained


def predict_proba_ensemble(fitted_models: dict[str, Any] | list[Any], X: Any) -> np.ndarray:
    """Return the uniform-weight average positive-class probability across member models."""
    if isinstance(fitted_models, dict):
        member_models = list(fitted_models.values())
    else:
        member_models = list(fitted_models)
    if not member_models:
        raise ValueError("At least one fitted model is required to form an ensemble prediction.")

    probabilities = np.stack([model.predict_proba(X)[:, 1] for model in member_models], axis=0)
    if probabilities.ndim != 2:
        raise ValueError("Probability array must be 2D with shape (n_models, n_samples).")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Ensemble probabilities contain non-finite values.")
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("Ensemble probabilities must lie between 0 and 1.")
    return np.mean(probabilities, axis=0)


__all__ = [
    "build_ensemble_config",
    "fit_ensemble",
    "predict_proba_ensemble",
    "validate_ensemble_config",
]
