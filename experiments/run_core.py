"""Run the initial predictive baseline pipeline for BATC Lab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from batc.data import (
    build_preprocessor,
    create_partition_indices,
    load_dataset,
    load_yaml_config,
    prepare_feature_matrix,
)
from batc.decisions import cts_to_action
from batc.fuzzy import evaluate_fuzzy_trust
from batc.lfd import local_fairness_discrepancy, multigroup_local_fairness_discrepancy
from batc.metrics import (
    accuracy,
    auroc,
    brier_score,
    log_loss_score,
    positive_prevalence,
    sample_count,
    subgroup_metrics,
    subgroup_sample_counts,
)
from batc.models import fit_ensemble, predict_proba_ensemble
from batc.uncertainty import ensemble_variance


DEFAULT_TRUST_CONFIG: dict[str, object] = {
    "k": 50,
    "oof_folds": 5,
    "uncertainty_max": 0.25,
    "bias_aggregation": "max",
}


def _compute_confidence(probabilities: np.ndarray | float) -> np.ndarray | float:
    """Return the confidence corresponding to the farther of p and 1 - p."""
    values = np.asarray(probabilities, dtype=float)
    if values.ndim == 0:
        value = float(values)
        return max(value, 1.0 - value)
    return np.maximum(values, 1.0 - values)


def _compute_normalized_uncertainty(
    variance: np.ndarray | float,
    *,
    maximum: float = 0.25,
) -> np.ndarray | float:
    """Normalize ensemble variance to [0, 1] using the variance maximum of 0.25."""
    values = np.asarray(variance, dtype=float)
    if maximum <= 0.0:
        raise ValueError("maximum must be positive for uncertainty normalization.")
    normalized = values / float(maximum)
    return np.clip(normalized, 0.0, 1.0)


def _compute_oof_training_reference_predictions(
    train_features: pd.DataFrame,
    train_labels: pd.Series,
    *,
    protected_attributes: list[str],
    target_column: str,
    random_state: int,
    config: dict[str, object] | None = None,
) -> np.ndarray:
    """Compute E2E out-of-fold positive-class probabilities using training-only folds."""
    if train_features.shape[0] < 2:
        raise ValueError("Training references require at least two rows for out-of-fold estimation.")

    trust_cfg = dict(DEFAULT_TRUST_CONFIG)
    if config is not None:
        trust_cfg.update(config.get("trust", {}))

    n_oof_folds = int(trust_cfg.get("oof_folds", 5))
    n_splits = min(max(2, n_oof_folds), len(train_labels))
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    reference_predictions = np.empty(len(train_labels), dtype=float)
    for train_idx, validation_idx in kfold.split(train_features):
        fold_train = train_features.iloc[train_idx].copy()
        fold_target = train_labels.iloc[train_idx].copy()
        preprocessor = build_preprocessor(
            fold_train,
            protected_attributes=protected_attributes,
            target_column=target_column,
        )
        preprocessor.fit(fold_train)
        fitted = fit_ensemble(
            fold_train,
            fold_target,
            config={
                "model_names": [
                    "logistic_regression",
                    "random_forest",
                    "extra_trees",
                    "hist_gradient_boosting",
                ],
                "random_seed": random_state,
                "n_estimators": 200,
            },
            preprocessor=preprocessor,
            random_state=random_state,
        )
        fold_probabilities = predict_proba_ensemble(fitted, train_features.iloc[validation_idx])
        reference_predictions[validation_idx] = fold_probabilities

    if np.any(~np.isfinite(reference_predictions)):
        raise ValueError("Out-of-fold training reference predictions contain non-finite values.")
    return np.clip(reference_predictions, 0.0, 1.0)


def _save_predictions(
    path: Path,
    partition_name: str,
    data: pd.DataFrame,
    target: pd.Series,
    protected: pd.DataFrame,
    model_predictions: dict[str, np.ndarray],
) -> None:
    """Save prediction artifacts to a CSV file with row-level traceability."""
    records: list[dict[str, object]] = []
    for position, row_index in enumerate(data.index):
        record = {
            "partition": partition_name,
            "row_index": int(row_index),
            "target": int(target.iloc[position]),
        }
        for column in protected.columns:
            record[f"protected_{column}"] = protected.iloc[position][column]
        for model_name, probs in model_predictions.items():
            record[f"{model_name}_probability"] = float(probs[position])
        records.append(record)

    frame = pd.DataFrame.from_records(records)
    frame.to_csv(path, index=False)


def _compute_partition_lfd_batch(
    query_features: np.ndarray,
    reference_features: np.ndarray,
    reference_protected: np.ndarray,
    reference_predictions: np.ndarray,
    *,
    protected_attribute: str,
    k: int,
) -> np.ndarray:
    """Compute LFD for a batch of query rows against a training reference set."""
    if query_features.shape[0] == 0:
        return np.empty(0, dtype=float)

    neighbor_count = min(int(k), reference_features.shape[0])
    if neighbor_count <= 0:
        raise ValueError("k must be positive and there must be training references for trust scoring.")

    distances = np.linalg.norm(reference_features[None, :, :] - query_features[:, None, :], axis=2)
    neighbor_positions = np.argpartition(distances, kth=neighbor_count - 1, axis=1)[:, :neighbor_count]
    sorted_distances = np.take_along_axis(distances, neighbor_positions, axis=1)
    per_row_order = np.argsort(sorted_distances, axis=1)
    neighbor_positions = np.take_along_axis(neighbor_positions, per_row_order, axis=1)
    neighbor_protected = reference_protected[neighbor_positions]
    neighbor_predictions = reference_predictions[neighbor_positions]

    scores = np.empty(query_features.shape[0], dtype=float)
    for position in range(query_features.shape[0]):
        protected_values = neighbor_protected[position]
        unique_groups = np.unique(protected_values)
        if protected_attribute == "race":
            if unique_groups.size < 2:
                raise ValueError(f"Neighborhood for '{protected_attribute}' does not contain multiple groups.")
            group_rates = []
            for group_value in unique_groups:
                mask = protected_values == group_value
                group_rates.append(float(np.mean(neighbor_predictions[position][mask])))
            scores[position] = float(np.max(group_rates) - np.min(group_rates))
            continue

        if unique_groups.size != 2:
            raise ValueError(
                f"Neighborhood for '{protected_attribute}' must contain exactly two groups; "
                f"observed groups={list(unique_groups)}."
            )
        group_rates = []
        for group_value in unique_groups:
            mask = protected_values == group_value
            group_rates.append(float(np.mean(neighbor_predictions[position][mask])))
        scores[position] = abs(group_rates[0] - group_rates[1])
    return scores


def _evaluate_predictions(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    model_name: str,
    split_name: str,
    protected: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Return a compact metric summary for one model and one partition."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    metrics: dict[str, object] = {
        "model": model_name,
        "split": split_name,
        "n_samples": int(sample_count(y)),
        "accuracy": float(accuracy(y, (p >= 0.5).astype(int))),
        "auroc": float(auroc(y, p)) if not np.isnan(auroc(y, p)) else None,
        "brier_score": float(brier_score(y, p)),
        "log_loss": float(log_loss_score(y, p)),
        "positive_prevalence": float(positive_prevalence(y)),
    }

    if protected is not None and not protected.empty:
        metrics["subgroup_sample_counts"] = {
            field: subgroup_sample_counts(protected[field].to_numpy())
            for field in protected.columns
        }
        metrics["subgroup_metrics"] = {
            field: subgroup_metrics(y, p, protected[field].to_numpy())
            for field in protected.columns
        }
    return metrics


def evaluate_trust_for_partition(
    train_df: pd.DataFrame,
    partition_df: pd.DataFrame,
    *,
    protected_attributes: list[str],
    target_column: str,
    train_reference_predictions: np.ndarray,
    ensemble_probabilities: np.ndarray,
    ensemble_variance: np.ndarray,
    model_names: list[str] | None = None,
    partition_name: str = "validation",
) -> pd.DataFrame:
    """Return a row-aligned trust score table for one partition.

    This helper intentionally keeps the trust pipeline separate from the baseline metric code
    and uses the training split as the sole KNN reference set. Any missing LFD values are
    recorded explicitly and never silently replaced with zero.
    """
    if train_df.empty or partition_df.empty:
        raise ValueError("Both train_df and partition_df must be non-empty for trust evaluation.")

    train_features, train_target, train_protected = prepare_feature_matrix(
        train_df,
        target_column=target_column,
        protected_attributes=protected_attributes,
        exclude_protected=True,
    )
    partition_features, partition_target, partition_protected = prepare_feature_matrix(
        partition_df,
        target_column=target_column,
        protected_attributes=protected_attributes,
        exclude_protected=True,
    )

    preprocessor = build_preprocessor(
        train_features,
        protected_attributes=protected_attributes,
        target_column=target_column,
    )
    preprocessor.fit(train_features)
    train_transformed = preprocessor.transform(train_features)
    partition_transformed = preprocessor.transform(partition_features)

    reference_predictions = np.asarray(train_reference_predictions, dtype=float).reshape(-1)
    if reference_predictions.shape[0] != train_transformed.shape[0]:
        raise ValueError(
            "train_reference_predictions must match the number of rows in the training split. "
            f"got {reference_predictions.shape[0]} and {train_transformed.shape[0]}."
        )

    ensemble_probs = np.asarray(ensemble_probabilities, dtype=float).reshape(-1)
    ensemble_var = np.asarray(ensemble_variance, dtype=float).reshape(-1)
    if ensemble_probs.shape[0] != partition_transformed.shape[0]:
        raise ValueError(
            "ensemble_probabilities must match the number of rows in the partition. "
            f"got {ensemble_probs.shape[0]} and {partition_transformed.shape[0]}."
        )
    if ensemble_var.shape[0] != partition_transformed.shape[0]:
        raise ValueError(
            "ensemble_variance must match the number of rows in the partition. "
            f"got {ensemble_var.shape[0]} and {partition_transformed.shape[0]}."
        )

    effective_k = min(int(DEFAULT_TRUST_CONFIG["k"]), train_transformed.shape[0])
    if effective_k <= 0:
        raise ValueError("Training reference set must contain at least one valid neighbor for trust scoring.")

    rows: list[dict[str, object]] = []
    all_lfd_values: list[float] = []
    lfd_by_attribute_all: dict[str, np.ndarray] = {}
    for protected_attribute in protected_attributes:
        if protected_attribute not in train_protected.columns:
            continue
        values = np.asarray(train_protected[protected_attribute].to_numpy(), dtype=object)
        scores = np.full(partition_transformed.shape[0], np.nan, dtype=float)
        missing_reasons: dict[int, str] = {}
        for start in range(0, partition_transformed.shape[0], 128):
            stop = min(start + 128, partition_transformed.shape[0])
            query_block = partition_transformed[start:stop]
            try:
                scores[start:stop] = _compute_partition_lfd_batch(
                    query_block,
                    train_transformed,
                    values,
                    reference_predictions,
                    protected_attribute=protected_attribute,
                    k=effective_k,
                )
            except ValueError as exc:
                for offset in range(start, stop):
                    try:
                        single_query = partition_transformed[offset : offset + 1]
                        if protected_attribute == "race":
                            score = multigroup_local_fairness_discrepancy(
                                single_query,
                                train_transformed,
                                train_protected[[protected_attribute]],
                                reference_predictions,
                                protected_attribute=protected_attribute,
                                k=effective_k,
                            )
                        else:
                            score = local_fairness_discrepancy(
                                single_query,
                                train_transformed,
                                train_protected[[protected_attribute]],
                                reference_predictions,
                                protected_attribute=protected_attribute,
                                k=effective_k,
                            )
                        scores[offset] = float(score)
                    except ValueError as row_exc:
                        missing_reasons[offset] = str(row_exc)
        lfd_by_attribute_all[protected_attribute] = scores
        for offset, reason in missing_reasons.items():
            scores[offset] = np.nan

    for position, row_index in enumerate(partition_df.index):
        lfd_by_attribute: dict[str, float | None] = {}
        missing_reasons: dict[str, str] = {}
        for protected_attribute in protected_attributes:
            if protected_attribute not in lfd_by_attribute_all:
                continue
            score = lfd_by_attribute_all[protected_attribute][position]
            if np.isnan(score):
                lfd_by_attribute[protected_attribute] = None
                missing_reasons[protected_attribute] = (
                    f"Missing valid LFD for '{protected_attribute}'."
                )
            else:
                lfd_by_attribute[protected_attribute] = float(score)
                all_lfd_values.append(float(score))

        valid_lfds = [score for score in lfd_by_attribute.values() if score is not None]
        aggregated_lfd = max(valid_lfds) if valid_lfds else None
        confidence = float(_compute_confidence(ensemble_probs[position]))
        normalized_variance = float(_compute_normalized_uncertainty(ensemble_var[position]))

        cts_value = np.nan
        action_value = None
        inference_diagnostics: dict[str, object] = {
            "fuzzy_fallback": False,
            "fired_rules": [],
            "output_label": None,
            "missing_lfd_reason": None,
        }

        if aggregated_lfd is None:
            missing_reason = "; ".join(missing_reasons.values()) if missing_reasons else "No valid LFD available."
            inference_diagnostics["missing_lfd_reason"] = missing_reason
        else:
            try:
                fuzzy_result = evaluate_fuzzy_trust(
                    confidence,
                    normalized_variance,
                    aggregated_lfd,
                )
                cts_value = float(fuzzy_result["cts"])
                action_value = cts_to_action(cts_value)
                inference_diagnostics["fuzzy_fallback"] = bool(fuzzy_result.get("fallback_used", False))
                inference_diagnostics["fired_rules"] = fuzzy_result.get("fired_rules", [])
                inference_diagnostics["output_label"] = fuzzy_result.get("output_label")
            except ValueError as exc:
                inference_diagnostics["missing_lfd_reason"] = str(exc)
                cts_value = np.nan
                action_value = None

        predicted_class = int(ensemble_probs[position] >= 0.5)
        rows.append(
            {
                "partition": partition_name,
                "row_index": int(row_index),
                "target": int(partition_target.iloc[position]),
                "predicted_class": predicted_class,
                "ensemble_probability": float(ensemble_probs[position]),
                "confidence": confidence,
                "raw_uncertainty": float(ensemble_var[position]),
                "normalized_uncertainty": normalized_variance,
                "lfd_sex": lfd_by_attribute.get("sex"),
                "lfd_race": lfd_by_attribute.get("race"),
                "lfd_aggregated": aggregated_lfd,
                "cts": cts_value,
                "action": action_value,
                "fuzzy_fallback": inference_diagnostics["fuzzy_fallback"],
                "fuzzy_output_label": inference_diagnostics["output_label"],
                "fuzzy_fired_rules": inference_diagnostics["fired_rules"],
                "missing_lfd_reason": inference_diagnostics["missing_lfd_reason"],
            }
        )

    trust_frame = pd.DataFrame.from_records(rows)
    if trust_frame.empty:
        return trust_frame

    return trust_frame


def _save_trust_summary(
    trust_dir: Path,
    partition_name: str,
    trust_frame: pd.DataFrame,
) -> dict[str, object]:
    """Persist a row-aligned action summary and compute summary metrics."""
    actions = trust_frame["action"].dropna()
    action_counts = actions.value_counts().to_dict() if not actions.empty else {}
    total_valid_actions = int(actions.size)
    action_percentages = {
        label: round((count / total_valid_actions) * 100.0, 2) if total_valid_actions else 0.0
        for label, count in action_counts.items()
    }

    missing_lfd_count = int(trust_frame["missing_lfd_reason"].notna().sum())
    fuzzy_fallback_count = int(trust_frame["fuzzy_fallback"].sum())
    summary = {
        "partition": partition_name,
        "n_rows": int(len(trust_frame)),
        "n_valid_actions": total_valid_actions,
        "action_counts": {label: int(count) for label, count in action_counts.items()},
        "action_percentages": action_percentages,
        "missing_lfd_cases": missing_lfd_count,
        "fuzzy_fallback_frequency": int(fuzzy_fallback_count),
    }
    summary_path = trust_dir / f"{partition_name}_trust_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=True)
    return summary


def main() -> None:
    """Load the configured Adult benchmark, fit a baseline ensemble, and save predictions."""
    parser = argparse.ArgumentParser(description="Run the BATC predictive baseline pipeline.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    if not isinstance(config, dict):
        raise TypeError("Configuration must be a dictionary.")

    seed = int(config.get("random_seed", 7))
    split_cfg = config.get("data", {}).get("split", {})
    train_split = float(split_cfg.get("train", 0.60))
    validation_split = float(split_cfg.get("validation", 0.20))
    test_split = float(split_cfg.get("test", 0.20))

    data_df, dataset_metadata = load_dataset(config)
    target_column = config.get("data", {}).get("target_column", "income")
    protected_attributes = list(config.get("data", {}).get("protected_attributes", ["sex", "race"]))
    exclude_protected = bool(config.get("data", {}).get("exclude_protected", True))

    train_idx, validation_idx, test_idx = create_partition_indices(
        data_df[target_column],
        train_fraction=train_split,
        validation_fraction=validation_split,
        test_fraction=test_split,
        random_state=seed,
    )

    partitions = {
        "train": data_df.iloc[train_idx],
        "validation": data_df.iloc[validation_idx],
        "test": data_df.iloc[test_idx],
    }

    output_dir = Path(config.get("outputs", {}).get("metrics_dir", "outputs/metrics"))
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir = output_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    trust_dir = output_dir / "trust"
    trust_dir.mkdir(parents=True, exist_ok=True)

    run_metadata = {
        "random_seed": seed,
        "dataset": dataset_metadata,
        "split_proportions": {
            "train": train_split,
            "validation": validation_split,
            "test": test_split,
        },
        "protected_attributes": protected_attributes,
        "exclude_protected": exclude_protected,
        "run_type": "predictive_baseline",
        "model_config": {
            "model_names": [
                "logistic_regression",
                "random_forest",
                "extra_trees",
                "hist_gradient_boosting",
            ],
            "n_estimators": int(
                config.get("models", {}).get("ensemble", {}).get("n_estimators", 200)
            ),
        },
        "trust_pipeline": {
            "k": int(DEFAULT_TRUST_CONFIG["k"]),
            "oof_folds": int(DEFAULT_TRUST_CONFIG["oof_folds"]),
            "uncertainty_max": float(DEFAULT_TRUST_CONFIG["uncertainty_max"]),
            "bias_aggregation": str(DEFAULT_TRUST_CONFIG["bias_aggregation"]),
            "notes": [
                "The bias input to the fuzzy engine is the maximum valid LFD across protected attributes.",
                "This aggregation is a provisional engineering choice and not a verified paper detail.",
            ],
        },
    }

    all_metrics: list[dict[str, object]] = []
    all_predictions: dict[str, dict[str, np.ndarray]] = {}
    fitted_ensembles: dict[str, dict[str, object]] = {}

    for partition_name, partition_df in partitions.items():
        X_partition, y_partition, protected_partition = prepare_feature_matrix(
            partition_df,
            target_column=target_column,
            protected_attributes=protected_attributes,
            exclude_protected=exclude_protected,
        )

        if partition_name == "train":
            train_features = X_partition
            train_labels = y_partition
            train_protected = protected_partition
            train_preprocessor = build_preprocessor(
                train_features,
                protected_attributes=protected_attributes,
                target_column=target_column,
            )
            train_preprocessor.fit(train_features)
            fitted_models = fit_ensemble(
                X_partition,
                y_partition,
                config={
                    "model_names": [
                        "logistic_regression",
                        "random_forest",
                        "extra_trees",
                        "hist_gradient_boosting",
                    ],
                    "random_seed": seed,
                    "n_estimators": int(
                        config.get("models", {}).get("ensemble", {}).get("n_estimators", 200)
                    ),
                },
                preprocessor=train_preprocessor,
                random_state=seed,
            )
            fitted_ensembles[partition_name] = fitted_models
            train_probabilities = {
                name: pipeline.predict_proba(X_partition)[:, 1]
                for name, pipeline in fitted_models.items()
            }
            all_predictions[partition_name] = train_probabilities
            ensemble_probability = predict_proba_ensemble(fitted_models, X_partition)
            train_probabilities["ensemble"] = ensemble_probability
            _save_predictions(
                prediction_dir / f"{partition_name}_predictions.csv",
                partition_name,
                X_partition,
                y_partition,
                train_protected,
                train_probabilities,
            )
            continue

        preprocessor = build_preprocessor(
            train_features,
            protected_attributes=protected_attributes,
            target_column=target_column,
        )
        preprocessor.fit(train_features)
        fitted_models = fit_ensemble(
            train_features,
            train_labels,
            config={
                "model_names": [
                    "logistic_regression",
                    "random_forest",
                    "extra_trees",
                    "hist_gradient_boosting",
                ],
                "random_seed": seed,
                "n_estimators": int(
                    config.get("models", {}).get("ensemble", {}).get("n_estimators", 200)
                ),
            },
            preprocessor=preprocessor,
            random_state=seed,
        )
        fitted_ensembles[partition_name] = fitted_models

        partition_probabilities = {
            model_name: pipeline.predict_proba(X_partition)[:, 1]
            for model_name, pipeline in fitted_models.items()
        }
        partition_probabilities["ensemble"] = predict_proba_ensemble(fitted_models, X_partition)
        all_predictions[partition_name] = partition_probabilities

        _save_predictions(
            prediction_dir / f"{partition_name}_predictions.csv",
            partition_name,
            X_partition,
            y_partition,
            protected_partition,
            partition_probabilities,
        )

        for model_name, probabilities in partition_probabilities.items():
            all_metrics.append(
                _evaluate_predictions(
                    y_partition.to_numpy(),
                    probabilities,
                    model_name=model_name,
                    split_name=partition_name,
                    protected=protected_partition,
                )
            )

        disagreement = ensemble_variance(
            np.stack(
                [model.predict_proba(X_partition)[:, 1] for model in fitted_models.values()], axis=0
            )
        )
        disagreement_frame = pd.DataFrame(
            {
                "partition": partition_name,
                "row_index": X_partition.index,
                "ensemble_variance": disagreement,
            }
        )
        disagreement_frame.to_csv(
            prediction_dir / f"{partition_name}_ensemble_variance.csv", index=False
        )

    reference_predictions = _compute_oof_training_reference_predictions(
        train_features,
        train_labels,
        protected_attributes=protected_attributes,
        target_column=target_column,
        random_state=seed,
        config=config,
    )

    trust_summary: dict[str, dict[str, object]] = {}
    for partition_name in ["validation", "test"]:
        partition_df = partitions[partition_name]
        X_partition, y_partition, protected_partition = prepare_feature_matrix(
            partition_df,
            target_column=target_column,
            protected_attributes=protected_attributes,
            exclude_protected=exclude_protected,
        )
        fit_matrix = fit_ensemble(
            train_features,
            train_labels,
            config={
                "model_names": [
                    "logistic_regression",
                    "random_forest",
                    "extra_trees",
                    "hist_gradient_boosting",
                ],
                "random_seed": seed,
                "n_estimators": int(
                    config.get("models", {}).get("ensemble", {}).get("n_estimators", 200)
                ),
            },
            preprocessor=build_preprocessor(
                train_features,
                protected_attributes=protected_attributes,
                target_column=target_column,
            ),
            random_state=seed,
        )
        ensemble_probability = predict_proba_ensemble(fit_matrix, X_partition)
        member_probs = np.stack(
            [model.predict_proba(X_partition)[:, 1] for model in fit_matrix.values()], axis=0
        )
        variance = ensemble_variance(member_probs)
        trust_frame = evaluate_trust_for_partition(
            train_df=partitions["train"],
            partition_df=partition_df,
            protected_attributes=protected_attributes,
            target_column=target_column,
            train_reference_predictions=reference_predictions,
            ensemble_probabilities=ensemble_probability,
            ensemble_variance=variance,
            model_names=list(fit_matrix.keys()),
            partition_name=partition_name,
        )
        trust_path = trust_dir / f"{partition_name}_trust_predictions.csv"
        trust_frame.to_csv(trust_path, index=False)
        trust_summary[partition_name] = _save_trust_summary(trust_dir, partition_name, trust_frame)

    with (output_dir / "run_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {"metadata": run_metadata, "metrics": all_metrics, "trust_summary": trust_summary},
            handle,
            indent=2,
            allow_nan=True,
        )

    print(
        "BATC predictive baseline completed. "
        "Loaded dataset "
        f"{dataset_metadata['dataset_name']} (version {dataset_metadata['dataset_version']}). "
        f"Saved results and predictions under {output_dir}."
    )


if __name__ == "__main__":
    main()
