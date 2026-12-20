import numpy as np
import pytest

from experiments.analyze_results import join_prediction_scores
from batc.calibration import apply_calibration, expected_calibration_error, fit_calibration_model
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
from batc.uncertainty import error_detection_metrics, predictive_uncertainty


def test_metric_helpers_on_known_arrays():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])
    probabilities = np.array([0.1, 0.8, 0.3, 0.6])

    assert sample_count(y_true) == 4
    assert accuracy(y_true, y_pred) == pytest.approx(0.75)
    assert positive_prevalence(y_true) == pytest.approx(0.5)
    assert brier_score(y_true, probabilities) >= 0.0
    assert np.isfinite(log_loss_score(y_true, probabilities))
    assert np.isfinite(auroc(y_true, probabilities))


def test_single_class_auroc_returns_nan():
    y_true = np.array([1, 1, 1])
    probabilities = np.array([0.3, 0.5, 0.9])
    assert np.isnan(auroc(y_true, probabilities))


def test_subgroup_sample_counts_and_metrics():
    y_true = np.array([0, 1, 1, 0])
    probabilities = np.array([0.2, 0.8, 0.9, 0.4])
    protected = np.array(["F", "F", "M", "M"])

    counts = subgroup_sample_counts(protected)
    assert counts["F"] == 2
    assert counts["M"] == 2

    metrics = subgroup_metrics(y_true, probabilities, protected)
    assert len(metrics) == 2
    assert metrics[0]["count"] == 2
    assert metrics[0]["accuracy"] >= 0.0


def test_expected_calibration_error_known_example():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])

    ece = expected_calibration_error(y_true, probabilities, bins=2)

    assert ece == pytest.approx(0.15, abs=1e-8)


def test_fit_calibration_model_transforms_probabilities_without_leakage():
    y_train = np.array([0, 1, 0, 1, 0, 1])
    p_train = np.array([0.1, 0.9, 0.2, 0.8, 0.4, 0.7])
    y_test = np.array([0, 1, 0, 1])
    p_test = np.array([0.2, 0.8, 0.3, 0.6])

    calibrator = fit_calibration_model(y_train, p_train, method="platt")
    calibrated = apply_calibration(p_test, calibrator)

    assert calibrated.shape == p_test.shape
    assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))


def test_predictive_uncertainty_and_error_detection_are_oriented_upward():
    probabilities = np.array([0.9, 0.5, 0.1])
    uncertainty = predictive_uncertainty(probabilities)
    assert uncertainty[0] == pytest.approx(0.1)
    assert uncertainty[1] == pytest.approx(0.5)
    assert uncertainty[2] == pytest.approx(0.1)

    y_true = np.array([0, 0, 1])
    scores = np.array([0.20, 0.90, 0.80])
    metrics = error_detection_metrics(y_true, scores, threshold=0.5)

    assert metrics["error_prevalence"] == pytest.approx(0.3333333333)
    assert metrics["auroc"] > 0.5
    assert metrics["auprc"] > 0.5


def test_error_detection_metrics_handle_imbalanced_and_degenerate_labels():
    y_true = np.array([0, 0, 0, 0, 0])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.9])
    metrics = error_detection_metrics(y_true, scores, threshold=0.5)

    assert metrics["n_positive"] == 1
    assert metrics["n_negative"] == 4
    assert metrics["error_prevalence"] == pytest.approx(0.2)

    degenerate = error_detection_metrics(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]), threshold=0.5)
    assert np.isnan(degenerate["auroc"])
    assert np.isnan(degenerate["auprc"])


def test_join_prediction_scores_preserves_original_row_alignment():
    predictions = np.array(
        [
            {"partition": "validation", "row_index": 10, "target": 0},
            {"partition": "validation", "row_index": 42, "target": 1},
        ],
        dtype=object,
    )
    scores = np.array(
        [
            {"partition": "validation", "row_index": 42, "uncertainty": 0.8},
            {"partition": "validation", "row_index": 10, "uncertainty": 0.2},
        ],
        dtype=object,
    )

    predictions_frame = __import__("pandas").DataFrame(predictions.tolist())
    scores_frame = __import__("pandas").DataFrame(scores.tolist())
    merged = join_prediction_scores(predictions_frame, scores_frame)

    assert merged["row_index"].tolist() == [10, 42]
    assert merged["uncertainty"].tolist() == [0.2, 0.8]
