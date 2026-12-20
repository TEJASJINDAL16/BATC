import numpy as np
import pandas as pd
import pytest

from batc.decisions import (
    cts_to_action,
    review_budget_count,
    review_selection,
)
from batc.lfd import multigroup_local_fairness_discrepancy
from batc.models import fit_ensemble, predict_proba_ensemble
from batc.uncertainty import ensemble_variance
from experiments.run_core import (
    _compute_confidence,
    _compute_normalized_uncertainty,
    evaluate_trust_for_partition,
)


def test_review_budget_count_rounds_to_nearest_integer():
    assert review_budget_count(100, 0.10) == 10
    assert review_budget_count(11, 0.20) == 2


def test_review_selection_returns_top_budgeted_indices():
    scores = np.array([0.1, 0.9, 0.7, 0.2, 0.8])
    selected = review_selection(scores, 0.4)
    assert selected.tolist() == [1, 4]


def test_cts_to_action_thresholds_and_edges():
    assert cts_to_action(0.0) == "REJECT"
    assert cts_to_action(0.39) == "REJECT"
    assert cts_to_action(0.40) == "REVIEW"
    assert cts_to_action(0.70) == "REVIEW"
    assert cts_to_action(0.71) == "ACCEPT"
    assert cts_to_action(1.0) == "ACCEPT"


def test_cts_to_action_rejects_invalid_numeric_values():
    for value in (-0.1, 1.1, np.nan, np.inf, None):
        with pytest.raises(ValueError):
            cts_to_action(value)


def test_cts_to_action_handles_batches_consistently():
    batch = np.array([0.0, 0.40, 0.70, 0.71, 1.0])
    result = cts_to_action(batch)
    assert result.tolist() == ["REJECT", "REVIEW", "REVIEW", "ACCEPT", "ACCEPT"]

    with pytest.raises(ValueError):
        cts_to_action(np.array([0.1, np.nan, 0.8]))


def test_review_budget_utilities_are_regression_safe():
    assert review_budget_count(100, 0.10) == 10
    assert review_budget_count(11, 0.20) == 2
    scores = np.array([0.1, 0.9, 0.7, 0.2, 0.8])
    selected = review_selection(scores, 0.4)
    assert selected.tolist() == [1, 4]


def test_confidence_and_uncertainty_normalization_for_trust_pipeline():
    probabilities = np.array([0.2, 0.8, 0.5])
    assert np.allclose(_compute_confidence(probabilities), np.array([0.8, 0.8, 0.5]))
    assert np.allclose(_compute_normalized_uncertainty(np.array([0.0, 0.0625, 0.25])), np.array([0.0, 0.25, 1.0]))


def test_multigroup_local_fairness_discrepancy_uses_max_minus_min_positive_rates():
    query = np.array([[0.0, 0.0]])
    reference_features = np.array([
        [0.00, 0.00],
        [0.10, 0.00],
        [0.20, 0.00],
        [2.00, 0.00],
        [2.10, 0.00],
        [2.20, 0.00],
    ])
    protected = pd.DataFrame({"race": ["A", "A", "A", "B", "B", "B"]})
    predictions = np.array([0.9, 0.8, 0.2, 0.1, 0.4, 0.8])

    score = multigroup_local_fairness_discrepancy(
        query,
        reference_features,
        protected,
        predictions,
        protected_attribute="race",
        k=6,
    )
    assert score == pytest.approx(1.0 / 3.0)


def test_evaluate_trust_for_partition_keeps_row_alignment_and_uses_training_reference():
    train_df = pd.DataFrame(
        {
            "feature_1": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "sex": ["F", "M", "F", "M", "F", "M"],
            "race": ["A", "B", "A", "B", "A", "B"],
            "income": [0, 1, 0, 1, 0, 1],
        },
        index=[10, 11, 12, 13, 14, 15],
    )
    validation_df = pd.DataFrame(
        {
            "feature_1": [0.15, 0.35],
            "sex": ["F", "M"],
            "race": ["A", "B"],
            "income": [0, 1],
        },
        index=[20, 21],
    )

    trust_frame = evaluate_trust_for_partition(
        train_df,
        validation_df,
        protected_attributes=["sex", "race"],
        target_column="income",
        train_reference_predictions=np.array([0.2, 0.8, 0.3, 0.7, 0.4, 0.9]),
        ensemble_probabilities=np.array([0.1, 0.9]),
        ensemble_variance=np.array([0.01, 0.20]),
        model_names=["baseline"],
        partition_name="validation",
    )

    assert trust_frame["row_index"].tolist() == [20, 21]
    assert trust_frame.columns.tolist()[:4] == ["partition", "row_index", "target", "predicted_class"]
    assert trust_frame["action"].isin(["REJECT", "REVIEW", "ACCEPT"]).all()


def test_uniform_ensemble_average_matches_expected_probability_average():
    member_predictions = {
        "a": np.array([[0.2, 0.4], [0.8, 0.6]]),
        "b": np.array([[0.4, 0.8], [0.2, 0.4]]),
    }
    model_a = type("ModelA", (), {"predict_proba": lambda self, X: member_predictions["a"]})()
    model_b = type("ModelB", (), {"predict_proba": lambda self, X: member_predictions["b"]})()

    ensemble = {"a": model_a, "b": model_b}
    output = predict_proba_ensemble(ensemble, np.array([[1.0, 0.0], [0.0, 1.0]]))
    expected = np.array([0.6, 0.5])
    assert np.allclose(output, expected)


def test_ensemble_variance_on_hand_checkable_example():
    probabilities = np.array(
        [
            [0.1, 0.8, 0.7],
            [0.9, 0.2, 0.3],
            [0.5, 0.5, 0.5],
        ]
    )
    variances = ensemble_variance(probabilities)
    assert variances.shape == (3,)
    assert np.all(variances >= 0.0)


def test_synthetic_integration_for_pipeline_interfaces():
    df = pd.DataFrame(
        {
            "feature_1": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "feature_2": ["a", "b", "a", "b", "a", "b"],
            "sex": ["F", "M", "F", "M", "F", "M"],
            "income": [0, 1, 0, 1, 0, 1],
        }
    )
    X_train = df[["feature_1", "feature_2"]].copy()
    y_train = df["income"].copy()
    ensemble = fit_ensemble(
        X_train,
        y_train,
        config={
            "model_names": ["logistic_regression", "random_forest"],
            "random_seed": 7,
            "n_estimators": 10,
        },
    )
    preds = predict_proba_ensemble(ensemble, X_train)
    assert preds.shape == (len(df),)
    assert np.all((preds >= 0.0) & (preds <= 1.0))
    assert np.all(np.isfinite(preds))
