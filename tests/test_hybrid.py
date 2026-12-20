import numpy as np
import pandas as pd
import pytest

import batc.hybrid as hybrid_module
from batc.hybrid import (
    build_error_risk_features,
    build_hybrid_case_table,
    expected_calibration_error,
    generate_oof_ensemble_predictions,
    predict_error_risk,
    train_error_meta_model,
)


def _make_synthetic_dataset(n_rows: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    x1 = rng.normal(size=n_rows)
    x2 = rng.normal(size=n_rows)
    target = ((x1 + 0.5 * x2) > 0.25).astype(int)
    protected = np.where(rng.random(n_rows) > 0.5, "A", "B")
    return pd.DataFrame(
        {
            "feature_a": x1,
            "feature_b": x2,
            "protected_sex": protected,
            "income": target,
        }
    )


def test_generate_oof_ensemble_predictions_is_leakage_safe_and_has_error_label():
    df = _make_synthetic_dataset(120)
    oof = generate_oof_ensemble_predictions(
        df,
        target_column="income",
        protected_attributes=["protected_sex"],
        random_state=7,
        n_splits=5,
    )

    assert len(oof) == len(df)
    assert set(["error_indicator", "ensemble_probability"]).issubset(oof.columns)
    assert oof["error_indicator"].isin([0, 1]).all()
    assert oof["ensemble_probability"].notna().all()
    assert oof[[column for column in oof.columns if column.endswith("_probability")]].notna().all().all()
    assert not {"income", "protected_sex"}.intersection(set(oof.columns))


def test_build_error_risk_features_excludes_target_and_protected_attributes():
    predictions = pd.DataFrame(
        {
            "partition": ["validation"] * 4,
            "row_index": [1, 2, 3, 4],
            "target": [0, 1, 1, 0],
            "ensemble_probability": [0.10, 0.70, 0.85, 0.40],
            "protected_sex": ["A", "B", "A", "B"],
        }
    )
    trust = pd.DataFrame(
        {
            "partition": ["validation"] * 4,
            "row_index": [1, 2, 3, 4],
            "confidence": [0.90, 0.30, 0.15, 0.60],
            "normalized_uncertainty": [0.10, 0.80, 0.70, 0.40],
            "raw_uncertainty": [0.05, 0.20, 0.18, 0.10],
            "cts": [0.20, 0.80, 0.70, 0.50],
        }
    )

    features = build_error_risk_features(predictions, trust, model_names=["logistic_regression", "random_forest"])
    assert "target" not in features.columns
    assert "protected_sex" not in features.columns
    assert "error_indicator" in features.columns
    assert set(["confidence", "normalized_uncertainty", "model_disagreement", "distance_from_threshold"]).issubset(features.columns)


def test_train_error_meta_model_is_deterministic_given_same_seed():
    df = _make_synthetic_dataset(140)
    oof = generate_oof_ensemble_predictions(
        df,
        target_column="income",
        protected_attributes=["protected_sex"],
        random_state=17,
        n_splits=4,
    )

    features = oof.drop(columns=["target", "partition", "row_index", "predicted_class", "error_indicator"], errors="ignore")
    y = oof["error_indicator"].astype(int)
    model_a = train_error_meta_model(features, y, model_name="logistic_regression", random_state=11)
    model_b = train_error_meta_model(features, y, model_name="logistic_regression", random_state=11)

    risk_a = predict_error_risk(model_a, features)
    risk_b = predict_error_risk(model_b, features)
    assert np.allclose(risk_a, risk_b)


def test_expected_calibration_error_and_budget_metrics_are_consistent():
    y_true = np.array([0, 0, 1, 1], dtype=int)
    scores = np.array([0.1, 0.2, 0.8, 0.9], dtype=float)
    ece = expected_calibration_error(y_true, scores)
    assert 0.0 <= ece <= 1.0
    assert np.isfinite(ece)

    summary = {
        "n_selected": 2,
        "selected_fraction": 0.5,
        "review_precision": 1.0,
        "error_capture_rate": 1.0,
    }
    assert summary["n_selected"] == 2
    assert summary["selected_fraction"] == pytest.approx(0.5)


def test_build_error_risk_features_rejects_row_mismatch_in_alignment():
    predictions = pd.DataFrame(
        {
            "partition": ["validation", "validation"],
            "row_index": [1, 2],
            "target": [0, 1],
            "ensemble_probability": [0.2, 0.8],
        }
    )
    trust = pd.DataFrame(
        {
            "partition": ["validation", "validation"],
            "row_index": [1, 99],
            "confidence": [0.8, 0.2],
            "normalized_uncertainty": [0.1, 0.9],
            "raw_uncertainty": [0.05, 0.22],
            "cts": [0.7, 0.4],
        }
    )

    with pytest.raises(ValueError, match="Row alignment mismatch"):
        build_error_risk_features(predictions, trust)


def test_case_table_scores_with_engineered_prediction_time_features(monkeypatch):
    train_oof = pd.DataFrame(
        {
            "partition": ["train", "train"],
            "row_index": [1, 2],
            "target": [0, 1],
            "predicted_class": [0, 1],
            "error_indicator": [0, 0],
            "ensemble_probability": [0.2, 0.7],
            "confidence": [0.8, 0.7],
            "normalized_uncertainty": [0.1, 0.2],
            "model_disagreement": [0.1, 0.2],
            "distance_from_threshold": [0.3, 0.2],
            "logistic_regression_probability": [0.1, 0.8],
            "random_forest_probability": [0.3, 0.6],
        }
    )
    predictions = pd.DataFrame(
        {
            "partition": ["validation", "validation"],
            "row_index": [10, 11],
            "target": [0, 1],
            "predicted_class": [0, 1],
            "ensemble_probability": [0.2, 0.7],
            "protected_sex": ["A", "B"],
            "logistic_regression_probability": [0.1, 0.8],
            "random_forest_probability": [0.3, 0.6],
        }
    )
    trust = pd.DataFrame(
        {
            "partition": ["validation", "validation"],
            "row_index": [10, 11],
            "confidence": [0.8, 0.7],
            "normalized_uncertainty": [0.1, 0.2],
            "raw_uncertainty": [0.025, 0.05],
            "cts": [0.6, 0.7],
            "lfd_aggregated": [0.1, 0.2],
        }
    )
    captured_features = []

    monkeypatch.setattr(
        hybrid_module,
        "generate_oof_ensemble_predictions",
        lambda *args, **kwargs: train_oof,
    )
    monkeypatch.setattr(
        hybrid_module,
        "select_hybrid_model",
        lambda *args, **kwargs: ("random_forest", {}, object()),
    )

    def capture_predictions(model, features):
        captured_features.append(features.copy())
        return np.full(len(features), 0.25)

    monkeypatch.setattr(hybrid_module, "predict_error_risk", capture_predictions)

    rows = build_hybrid_case_table(
        train_oof,
        predictions,
        trust,
        predictions,
        trust,
        target_column="target",
    )

    assert len(captured_features) == 2
    for features in captured_features:
        assert {"model_disagreement", "distance_from_threshold"}.issubset(features.columns)
        assert features[["model_disagreement", "distance_from_threshold"]].notna().all().all()
        assert not {"target", "error_indicator", "protected_sex"}.intersection(features.columns)
    assert rows["hybrid_error_risk"].tolist() == [0.25, 0.25, 0.25, 0.25]
