"""Leakage-safe, prediction-time error-risk models for BATC-Hybrid.

The hybrid design learns a meta-model that estimates the probability that the
current ensemble prediction will be wrong. It relies only on features available at
prediction time: model probabilities, ensemble confidence, normalized variance,
model disagreement, and the distance from the 0.5 decision threshold. It never
uses ground-truth labels as prediction-time features.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import KFold

from batc.data import build_preprocessor, prepare_feature_matrix
from batc.impact import DEFAULT_BUDGETS, budget_metrics, error_priority_metrics, validate_row_alignment
from batc.models import fit_ensemble, predict_proba_ensemble
from batc.uncertainty import ensemble_variance, mean_pairwise_disagreement

DEFAULT_HYBRID_MODELS: tuple[str, ...] = ("logistic_regression", "random_forest")


def _model_probability_columns(model_names: list[str] | tuple[str, ...]) -> list[str]:
    return [f"{name}_probability" for name in model_names]


def _safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _threshold_distance(probabilities: pd.Series) -> pd.Series:
    return (pd.to_numeric(probabilities, errors="coerce") - 0.5).abs()


def _validate_feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("Feature matrix cannot be empty for hybrid training.")
    bad_columns = [column for column in frame.columns if frame[column].isna().all()]
    if bad_columns:
        raise ValueError(f"Hybrid feature columns are all missing: {sorted(bad_columns)}")
    return frame.copy()


def generate_oof_ensemble_predictions(
    df: pd.DataFrame,
    *,
    target_column: str,
    protected_attributes: list[str] | None = None,
    random_state: int = 7,
    model_names: list[str] | tuple[str, ...] | None = None,
    n_splits: int = 5,
) -> pd.DataFrame:
    """Generate leakage-safe out-of-fold ensemble probabilities and error labels."""
    if df.empty:
        raise ValueError("Training data for OOF ensemble generation cannot be empty.")
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in the training data.")

    X, y, _ = prepare_feature_matrix(
        df,
        target_column=target_column,
        protected_attributes=protected_attributes or [],
        exclude_protected=True,
    )
    if len(y) < 2:
        raise ValueError("At least two rows are required to generate OOF ensemble predictions.")

    model_names = list(model_names or ["logistic_regression", "random_forest", "extra_trees", "hist_gradient_boosting"])
    n_splits = min(int(n_splits), len(y))
    n_splits = max(2, n_splits)
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    oof_probabilities = np.empty(len(y), dtype=float)
    member_probabilities: dict[str, np.ndarray] = {name: np.empty(len(y), dtype=float) for name in model_names}
    feature_rows: list[dict[str, Any]] = []

    for train_idx, valid_idx in kfold.split(X):
        fold_train = X.iloc[train_idx].copy()
        fold_target = y.iloc[train_idx].copy()
        fold_valid = X.iloc[valid_idx].copy()
        preprocessor = build_preprocessor(
            fold_train,
            protected_attributes=protected_attributes or [],
            target_column=target_column,
        )
        fitted = fit_ensemble(
            fold_train,
            fold_target,
            config={"model_names": model_names, "random_seed": random_state, "n_estimators": 200},
            preprocessor=preprocessor,
            random_state=random_state,
        )
        valid_member_probs = np.stack(
            [fitted[name].predict_proba(fold_valid)[:, 1] for name in model_names],
            axis=0,
        )
        ensemble_prob = valid_member_probs.mean(axis=0)
        oof_probabilities[valid_idx] = ensemble_prob
        for model_name, probs in zip(model_names, valid_member_probs):
            member_probabilities[model_name][valid_idx] = probs

    ensemble_prob = pd.Series(oof_probabilities, index=df.index, name="ensemble_probability")
    confidence = np.maximum(ensemble_prob.to_numpy(dtype=float), 1.0 - ensemble_prob.to_numpy(dtype=float))
    variance = ensemble_variance(
        np.stack([member_probabilities[name] for name in model_names], axis=0)
    )
    disagreement = mean_pairwise_disagreement(
        np.stack([member_probabilities[name] for name in model_names], axis=0)
    )

    for position in range(len(df)):
        row = {
            "partition": "train",
            "row_index": int(df.index[position]),
            "target": int(y.iloc[position]),
            "ensemble_probability": float(ensemble_prob.iloc[position]),
            "predicted_class": int(ensemble_prob.iloc[position] >= 0.5),
            "error_indicator": int((ensemble_prob.iloc[position] >= 0.5) != int(y.iloc[position])),
            "confidence": float(confidence[position]),
            "normalized_uncertainty": float(np.clip(variance[position] / 0.25, 0.0, 1.0)),
            "model_disagreement": float(disagreement[position]),
            "distance_from_threshold": float(abs(ensemble_prob.iloc[position] - 0.5)),
        }
        for model_name in model_names:
            row[f"{model_name}_probability"] = float(member_probabilities[model_name][position])
        feature_rows.append(row)

    result = pd.DataFrame.from_records(feature_rows)
    if result.empty:
        raise ValueError("No OOF training rows were generated for the hybrid meta-model.")
    return result


def _hybrid_feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    metadata_columns = {"partition", "row_index", "target", "predicted_class", "error_indicator"}
    feature_columns = [column for column in frame.columns if column not in metadata_columns]
    if not feature_columns:
        raise ValueError("No hybrid feature columns remain after excluding target and metadata columns.")
    X = frame[feature_columns].copy()
    X = X.apply(pd.to_numeric, errors="coerce")
    return _validate_feature_matrix(X)


def train_error_meta_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    model_name: str = "logistic_regression",
    random_state: int = 7,
) -> Any:
    """Train a simple error-risk model using only prediction-time features."""
    X = _hybrid_feature_matrix(X_train)
    y = pd.Series(y_train).astype(int)
    if len(X) != len(y):
        raise ValueError("Feature matrix and target must have the same number of rows.")
    if y.nunique() < 2:
        raise ValueError("The error-risk target must contain both classes for training.")

    if model_name == "logistic_regression":
        model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state)
    elif model_name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced",
        )
    else:
        raise ValueError(f"Unsupported meta-model: {model_name}")

    model.fit(X, y)
    return model


def predict_error_risk(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Return the predicted probability that the ensemble prediction is incorrect."""
    if hasattr(model, "feature_names_in_"):
        expected_columns = list(model.feature_names_in_)
        if isinstance(X, pd.DataFrame):
            aligned = X.copy()
            for column in expected_columns:
                if column not in aligned.columns:
                    aligned[column] = np.nan
            features = aligned[expected_columns].copy()
        else:
            features = pd.DataFrame(np.asarray(X, dtype=float), columns=list(expected_columns))
    else:
        features = _hybrid_feature_matrix(X)
    if not hasattr(model, "predict_proba"):
        raise TypeError("The error-risk model must expose predict_proba().")
    risk = model.predict_proba(features)
    if risk.shape[1] < 2:
        raise ValueError("Binary error-risk models must return two-class probabilities.")
    return np.asarray(risk[:, 1], dtype=float)


def build_error_risk_features(
    predictions: pd.DataFrame,
    trust: pd.DataFrame,
    *,
    include_lfd: bool = False,
    model_names: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Construct prediction-time features for error-risk modeling.

    Protected attributes are intentionally excluded from the feature set. The
    optional LFD feature is treated as an ablation and is not included by default.
    """
    aligned = validate_row_alignment(predictions, trust)
    if "target" not in aligned.columns and "target" in predictions.columns:
        aligned["target"] = predictions["target"].values
    if "predicted_class" not in aligned.columns:
        if "ensemble_probability" in aligned.columns:
            aligned["predicted_class"] = (pd.to_numeric(aligned["ensemble_probability"], errors="coerce") >= 0.5).astype(int)
        elif "ensemble_probability" in predictions.columns:
            aligned["predicted_class"] = (pd.to_numeric(predictions["ensemble_probability"], errors="coerce") >= 0.5).astype(int)
        else:
            raise ValueError("A predicted_class or ensemble_probability column is required to build the hybrid feature matrix.")

    if "confidence" not in aligned.columns and "ensemble_probability" in aligned.columns:
        aligned["confidence"] = np.maximum(
            pd.to_numeric(aligned["ensemble_probability"], errors="coerce"),
            1.0 - pd.to_numeric(aligned["ensemble_probability"], errors="coerce"),
        )
    if "normalized_uncertainty" not in aligned.columns and "raw_uncertainty" in aligned.columns:
        aligned["normalized_uncertainty"] = np.clip(
            pd.to_numeric(aligned["raw_uncertainty"], errors="coerce") / 0.25,
            0.0,
            1.0,
        )

    model_names = list(model_names or ["logistic_regression", "random_forest", "extra_trees", "hist_gradient_boosting"])
    member_columns = []
    for name in model_names:
        column_name = f"{name}_probability"
        if column_name in aligned.columns:
            member_columns.append(column_name)
    if not member_columns:
        for column_name in aligned.columns:
            if column_name.endswith("_probability") and not column_name.startswith("ensemble"):
                member_columns.append(column_name)

    ensemble_probability = pd.to_numeric(aligned.get("ensemble_probability", aligned.get("confidence", 0.5)), errors="coerce")
    if "ensemble_probability" not in aligned.columns and "confidence" in aligned.columns:
        aligned["ensemble_probability"] = np.clip(ensemble_probability, 0.0, 1.0)

    ensemble_probs = pd.to_numeric(aligned.get("ensemble_probability", 0.5), errors="coerce")
    confidence = np.maximum(ensemble_probs.to_numpy(dtype=float), 1.0 - ensemble_probs.to_numpy(dtype=float))

    if member_columns:
        probabilities = pd.DataFrame({column: pd.to_numeric(aligned[column], errors="coerce") for column in member_columns})
        if "raw_uncertainty" in aligned.columns:
            variance = pd.to_numeric(aligned["raw_uncertainty"], errors="coerce")
        else:
            variance = pd.to_numeric(probabilities.var(axis=1, ddof=0), errors="coerce")
        disagreement = mean_pairwise_disagreement(
            np.stack([
                pd.to_numeric(probabilities[col], errors="coerce").to_numpy(dtype=float)
                for col in probabilities.columns
            ], axis=0)
        )
    else:
        probability_values = ensemble_probs.to_numpy(dtype=float)
        variance = np.minimum(probability_values * (1.0 - probability_values), 0.25)
        disagreement = np.minimum(2.0 * probability_values * (1.0 - probability_values), 1.0)

    normalized_variance = np.clip((variance.to_numpy(dtype=float) / 0.25), 0.0, 1.0) if hasattr(variance, "to_numpy") else np.clip((np.asarray(variance, dtype=float) / 0.25), 0.0, 1.0)
    threshold_distance = np.abs(ensemble_probs.to_numpy(dtype=float) - 0.5)

    feature_frame = pd.DataFrame(
        {
            "error_indicator": (
                pd.to_numeric(aligned["predicted_class"], errors="coerce")
                != pd.to_numeric(aligned["target"], errors="coerce")
            ).astype(int),
            "confidence": confidence,
            "normalized_uncertainty": normalized_variance,
            "model_disagreement": disagreement,
            "distance_from_threshold": threshold_distance,
        }
    )
    if member_columns:
        probabilities = pd.DataFrame({column: pd.to_numeric(aligned[column], errors="coerce") for column in member_columns})
        for column in probabilities.columns:
            feature_frame[column] = probabilities[column].to_numpy(dtype=float)
    if include_lfd and "lfd_aggregated" in aligned.columns:
        feature_frame["lfd_aggregated"] = pd.to_numeric(aligned["lfd_aggregated"], errors="coerce")
    return feature_frame


def select_hybrid_model(
    train_features: pd.DataFrame,
    train_target: pd.Series,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
    *,
    candidate_models: tuple[str, ...] = DEFAULT_HYBRID_MODELS,
    random_state: int = 7,
) -> tuple[str, dict[str, float], Any]:
    """Select the best simple error-risk model on validation data only."""
    selected_name: str | None = None
    selected_metrics: dict[str, float] | None = None
    selected_model: Any | None = None

    for model_name in candidate_models:
        model = train_error_meta_model(
            train_features,
            train_target,
            model_name=model_name,
            random_state=random_state,
        )
        risk = predict_error_risk(model, validation_features)
        auroc = float(roc_auc_score(validation_target.to_numpy(dtype=int), risk))
        ap = float(average_precision_score(validation_target.to_numpy(dtype=int), risk))
        metrics = {"auroc": auroc, "average_precision": ap}
        if selected_metrics is None or metrics["auroc"] > selected_metrics["auroc"] or (
            np.isclose(metrics["auroc"], selected_metrics["auroc"]) and metrics["average_precision"] > selected_metrics["average_precision"]
        ):
            selected_name = model_name
            selected_metrics = metrics
            selected_model = model

    if selected_name is None or selected_model is None or selected_metrics is None:
        raise ValueError("No valid hybrid meta-model was selected for the validation set.")
    return selected_name, selected_metrics, selected_model


def _method_score_from_frame(
    frame: pd.DataFrame,
    *,
    method: str,
    selected_model: Any | None = None,
    include_lfd: bool = False,
) -> np.ndarray:
    if method == "confidence_only":
        return 1.0 - pd.to_numeric(frame["confidence"], errors="coerce").to_numpy(dtype=float)
    if method == "uncertainty_only":
        return pd.to_numeric(frame["normalized_uncertainty"], errors="coerce").to_numpy(dtype=float)
    if method == "fuzzy_cts":
        return 1.0 - pd.to_numeric(frame["cts"], errors="coerce").to_numpy(dtype=float)
    if method == "hybrid":
        if selected_model is None:
            raise ValueError("A selected hybrid model is required for predicted error-risk scoring.")
        features = frame.drop(columns=["target", "error_indicator", "predicted_class"], errors="ignore")
        return predict_error_risk(selected_model, features)
    if method == "hybrid_lfd":
        if selected_model is None:
            raise ValueError("A selected hybrid model is required for predicted error-risk scoring.")
        features = frame.drop(columns=["target", "error_indicator", "predicted_class"], errors="ignore")
        if "lfd_aggregated" not in features.columns:
            features["lfd_aggregated"] = pd.to_numeric(frame.get("lfd_aggregated", np.nan), errors="coerce")
        return predict_error_risk(selected_model, features)
    raise ValueError(f"Unsupported hybrid method: {method}")


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, *, n_bins: int = 10) -> float:
    """Compute the expected calibration error (ECE) for a binary probability vector."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if y.shape != p.shape:
        raise ValueError("y_true and probabilities must have the same shape.")
    if y.size == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for index in range(n_bins):
        lower, upper = edges[index], edges[index + 1]
        if index == n_bins - 1:
            mask = (p >= lower) & (p <= upper)
        else:
            mask = (p >= lower) & (p < upper)
        if not np.any(mask):
            continue
        avg_conf = float(p[mask].mean())
        avg_acc = float(y[mask].mean())
        ece += float(mask.mean()) * abs(avg_acc - avg_conf)
    return float(ece)


def build_hybrid_case_table(
    train_df: pd.DataFrame,
    validation_predictions: pd.DataFrame,
    validation_trust: pd.DataFrame,
    test_predictions: pd.DataFrame,
    test_trust: pd.DataFrame,
    *,
    target_column: str = "target",
    protected_attributes: list[str] | None = None,
    random_state: int = 7,
    include_lfd: bool = False,
) -> pd.DataFrame:
    """Return row-aligned case rows with the selected hybrid error risk and display fields."""
    train_oof = generate_oof_ensemble_predictions(
        train_df,
        target_column=target_column,
        protected_attributes=protected_attributes,
        random_state=random_state,
        n_splits=5,
    )
    candidate_features = build_error_risk_features(
        train_oof,
        train_oof,
        include_lfd=include_lfd,
        model_names=[column.replace("_probability", "") for column in train_oof.columns if column.endswith("_probability") and not column.startswith("ensemble")],
    )
    candidate_target = pd.Series(candidate_features["error_indicator"].astype(int), name="error_indicator")
    candidate_train = candidate_features.drop(columns=["target", "error_indicator", "predicted_class"], errors="ignore")

    validation_features = build_error_risk_features(
        validation_predictions,
        validation_trust,
        include_lfd=include_lfd,
        model_names=[column.replace("_probability", "") for column in candidate_train.columns if column.endswith("_probability") and not column.startswith("ensemble")],
    )
    validation_errors = validation_features["error_indicator"].to_numpy(dtype=int)
    validation_features = validation_features.drop(columns=["target", "error_indicator", "predicted_class"], errors="ignore")
    _, _, selected_model = select_hybrid_model(
        candidate_train,
        candidate_target,
        validation_features,
        pd.Series(validation_errors, name="error_indicator"),
        random_state=random_state,
    )
    model_names = [
        column.removesuffix("_probability")
        for column in candidate_train.columns
        if column.endswith("_probability") and not column.startswith("ensemble")
    ]

    rows: list[pd.DataFrame] = []
    for partition_name, predictions, trust in (
        ("validation", validation_predictions, validation_trust),
        ("test", test_predictions, test_trust),
    ):
        aligned = validate_row_alignment(predictions, trust)
        if "target" not in aligned.columns and "target" in predictions.columns:
            aligned["target"] = predictions["target"].values
        if "predicted_class" not in aligned.columns and "ensemble_probability" in aligned.columns:
            aligned["predicted_class"] = (
                pd.to_numeric(aligned["ensemble_probability"], errors="coerce") >= 0.5
            ).astype(int)
        if "confidence" not in aligned.columns and "ensemble_probability" in aligned.columns:
            aligned["confidence"] = np.maximum(
                pd.to_numeric(aligned["ensemble_probability"], errors="coerce"),
                1.0 - pd.to_numeric(aligned["ensemble_probability"], errors="coerce"),
            )
        if "normalized_uncertainty" not in aligned.columns and "raw_uncertainty" in aligned.columns:
            aligned["normalized_uncertainty"] = np.clip(
                pd.to_numeric(aligned["raw_uncertainty"], errors="coerce") / 0.25,
                0.0,
                1.0,
            )
        if "cts" not in aligned.columns and "cts" in trust.columns:
            aligned["cts"] = trust["cts"].values
        if "lfd_aggregated" in trust.columns and "lfd_aggregated" not in aligned.columns:
            aligned["lfd_aggregated"] = trust["lfd_aggregated"].values

        available = aligned.copy()
        available["partition"] = partition_name
        available["error_indicator"] = (pd.to_numeric(available["predicted_class"], errors="coerce") != pd.to_numeric(available["target"], errors="coerce")).astype(int)
        available["confidence_only_risk"] = 1.0 - pd.to_numeric(available["confidence"], errors="coerce")
        available["lfd_error_risk"] = pd.to_numeric(available.get("lfd_aggregated", np.nan), errors="coerce")

        feature_frame = build_error_risk_features(
            predictions,
            trust,
            include_lfd=include_lfd,
            model_names=model_names,
        )
        hybrid_features = feature_frame.drop(columns=["error_indicator"], errors="ignore")
        available["hybrid_error_risk"] = predict_error_risk(selected_model, hybrid_features)
        display_columns = [
            "partition",
            "row_index",
            "target",
            "predicted_class",
            "ensemble_probability",
            "confidence",
            "normalized_uncertainty",
            "cts",
            "lfd_aggregated",
            "hybrid_error_risk",
        ]
        rows.append(available[display_columns].copy())

    return pd.concat(rows, ignore_index=True)


def evaluate_hybrid_results(
    train_df: pd.DataFrame,
    validation_predictions: pd.DataFrame,
    validation_trust: pd.DataFrame,
    test_predictions: pd.DataFrame,
    test_trust: pd.DataFrame,
    *,
    target_column: str = "target",
    protected_attributes: list[str] | None = None,
    budgets: tuple[float, ...] = DEFAULT_BUDGETS,
    random_state: int = 7,
    include_lfd: bool = False,
) -> dict[str, Any]:
    """Evaluate the selected hybrid meta-model against the simple baselines."""
    train_oof = generate_oof_ensemble_predictions(
        train_df,
        target_column=target_column,
        protected_attributes=protected_attributes,
        random_state=random_state,
        n_splits=5,
    )

    candidate_features = build_error_risk_features(
        train_oof,
        train_oof,
        include_lfd=include_lfd,
        model_names=[column.replace("_probability", "") for column in train_oof.columns if column.endswith("_probability") and not column.startswith("ensemble")],
    )
    candidate_target = pd.Series(candidate_features["error_indicator"].astype(int), name="error_indicator")
    candidate_train = candidate_features.drop(columns=["target", "error_indicator", "predicted_class"], errors="ignore")

    validation_features = build_error_risk_features(
        validation_predictions,
        validation_trust,
        include_lfd=include_lfd,
        model_names=[column.replace("_probability", "") for column in candidate_train.columns if column.endswith("_probability") and not column.startswith("ensemble")],
    )
    validation_errors = validation_features["error_indicator"].to_numpy(dtype=int)
    validation_features = validation_features.drop(columns=["target", "error_indicator", "predicted_class"], errors="ignore")

    model_name, model_selection_metrics, selected_model = select_hybrid_model(
        candidate_train,
        candidate_target,
        validation_features,
        pd.Series(validation_errors, name="error_indicator"),
        random_state=random_state,
    )

    def _evaluate_partition(predictions: pd.DataFrame, trust: pd.DataFrame, *, partition_name: str) -> pd.DataFrame:
        aligned = validate_row_alignment(predictions, trust)
        if "target" not in aligned.columns and "target" in predictions.columns:
            aligned["target"] = predictions["target"].values
        if "predicted_class" not in aligned.columns and "ensemble_probability" in aligned.columns:
            aligned["predicted_class"] = (pd.to_numeric(aligned["ensemble_probability"], errors="coerce") >= 0.5).astype(int)
        if "confidence" not in aligned.columns and "ensemble_probability" in aligned.columns:
            aligned["confidence"] = np.maximum(
                pd.to_numeric(aligned["ensemble_probability"], errors="coerce"),
                1.0 - pd.to_numeric(aligned["ensemble_probability"], errors="coerce"),
            )
        if "normalized_uncertainty" not in aligned.columns and "raw_uncertainty" in aligned.columns:
            aligned["normalized_uncertainty"] = np.clip(
                pd.to_numeric(aligned["raw_uncertainty"], errors="coerce") / 0.25,
                0.0,
                1.0,
            )
        if "cts" not in aligned.columns and "cts" in trust.columns:
            aligned["cts"] = trust["cts"].values
        if "lfd_aggregated" in trust.columns and "lfd_aggregated" not in aligned.columns:
            aligned["lfd_aggregated"] = trust["lfd_aggregated"].values

        candidate = build_error_risk_features(
            aligned,
            aligned,
            include_lfd=include_lfd,
            model_names=[col.replace("_probability", "") for col in aligned.columns if col.endswith("_probability") and not col.startswith("ensemble")],
        )
        candidate["partition"] = partition_name
        candidate["row_index"] = aligned["row_index"].to_numpy()
        candidate["target"] = aligned["target"].to_numpy()
        candidate["predicted_class"] = aligned["predicted_class"].to_numpy()
        candidate["error_indicator"] = (candidate["predicted_class"].to_numpy(dtype=int) != candidate["target"].to_numpy(dtype=int)).astype(int)
        candidate["confidence"] = pd.to_numeric(aligned["confidence"], errors="coerce")
        candidate["normalized_uncertainty"] = pd.to_numeric(aligned["normalized_uncertainty"], errors="coerce")
        candidate["cts"] = pd.to_numeric(aligned.get("cts", np.nan), errors="coerce")
        candidate["lfd_aggregated"] = pd.to_numeric(aligned.get("lfd_aggregated", np.nan), errors="coerce")

        hybrid_features = candidate.drop(
            columns=["target", "error_indicator", "predicted_class", "partition", "row_index", "cts", "lfd_aggregated"],
            errors="ignore",
        )
        complete_mask = (
            candidate["confidence"].notna()
            & candidate["normalized_uncertainty"].notna()
            & candidate["cts"].notna()
        )
        if include_lfd:
            complete_mask = complete_mask & candidate.get("lfd_aggregated", pd.Series(np.ones(len(candidate)), index=candidate.index)).notna()

        eligible = candidate.loc[complete_mask].copy().reset_index(drop=True)
        if len(eligible) == 0:
            return pd.DataFrame(columns=[
                "partition",
                "method",
                "budget_fraction",
                "n_total_rows",
                "n_selected",
                "selected_fraction",
                "error_capture_rate",
                "review_precision",
                "lift_over_random",
                "auroc",
                "average_precision",
                "brier_score",
                "ece",
            ])

        hybrid_features_eligible = hybrid_features.loc[complete_mask].copy().reset_index(drop=True)
        risk_scores = {
            "confidence_only": _method_score_from_frame(eligible, method="confidence_only"),
            "uncertainty_only": _method_score_from_frame(eligible, method="uncertainty_only"),
            "fuzzy_cts": _method_score_from_frame(eligible, method="fuzzy_cts"),
            "hybrid": predict_error_risk(selected_model, hybrid_features_eligible),
        }
        if include_lfd:
            hybrid_lfd_features = hybrid_features_eligible.copy()
            if "lfd_aggregated" in eligible.columns:
                hybrid_lfd_features["lfd_aggregated"] = pd.to_numeric(eligible["lfd_aggregated"], errors="coerce")
            risk_scores["hybrid_lfd"] = predict_error_risk(selected_model, hybrid_lfd_features)

        records: list[dict[str, Any]] = []
        for method_name, scores in risk_scores.items():
            error_indicator = eligible["error_indicator"].to_numpy(dtype=int)
            metrics = error_priority_metrics(error_indicator, scores)
            for budget in budgets:
                budget_metrics_out = budget_metrics(error_indicator, scores, budget_fraction=budget)
                records.append(
                    {
                        "partition": partition_name,
                        "method": method_name,
                        "budget_fraction": float(budget),
                        "n_total_rows": int(len(eligible)),
                        "n_selected": int(budget_metrics_out["n_selected"]),
                        "selected_fraction": float(budget_metrics_out["selected_fraction"]),
                        "error_capture_rate": float(budget_metrics_out["error_capture_rate"]),
                        "review_precision": float(budget_metrics_out["review_precision"]),
                        "lift_over_random": float(budget_metrics_out["lift_over_random"]),
                        "auroc": metrics["auroc"],
                        "average_precision": metrics["average_precision"],
                        "brier_score": float(brier_score_loss(error_indicator, np.clip(scores, 0.0, 1.0))),
                        "ece": float(expected_calibration_error(error_indicator, np.clip(scores, 0.0, 1.0))),
                    }
                )
        return pd.DataFrame.from_records(records)

    validation_table = _evaluate_partition(validation_predictions, validation_trust, partition_name="validation")
    test_table = _evaluate_partition(test_predictions, test_trust, partition_name="test")

    summary = {
        "selected_model": model_name,
        "model_selection_metrics": model_selection_metrics,
        "validation": validation_table.to_dict(orient="records"),
        "test": test_table.to_dict(orient="records"),
        "notes": [
            "The hybrid meta-model uses only prediction-time features: member-model probabilities, ensemble confidence, normalized variance, disagreement, and threshold distance.",
            "Ground-truth labels are not used as input features to the error-risk meta-model.",
            "Validation data was used to select the meta-model. The held-out test result is exploratory and should be treated as such unless confirmed on a fresh holdout or cross-validation.",
        ],
    }
    return summary


__all__ = [
    "DEFAULT_HYBRID_MODELS",
    "build_error_risk_features",
    "expected_calibration_error",
    "evaluate_hybrid_results",
    "generate_oof_ensemble_predictions",
    "predict_error_risk",
    "select_hybrid_model",
    "train_error_meta_model",
]
