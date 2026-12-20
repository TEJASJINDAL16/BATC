import numpy as np
import pandas as pd
import pytest

from batc.data import _canonicalize_income_labels, create_partition_indices, validate_split_proportions
from batc.lfd import local_fairness_discrepancy, validate_neighborhood_size
from experiments.run_core import _save_predictions


def test_validate_split_proportions_rejects_bad_values():
    with pytest.raises(ValueError):
        validate_split_proportions(0.6, 0.2, 0.1)
    with pytest.raises(ValueError):
        validate_split_proportions(0.6, 0.6, 0.1)


def test_create_partition_indices_are_reproducible_and_disjoint():
    target = pd.Series([0, 1] * 50)
    train_idx, val_idx, test_idx = create_partition_indices(
        target,
        train_fraction=0.6,
        validation_fraction=0.2,
        test_fraction=0.2,
        random_state=7,
    )

    assert len(set(train_idx).intersection(val_idx)) == 0
    assert len(set(train_idx).intersection(test_idx)) == 0
    assert len(set(val_idx).intersection(test_idx)) == 0
    assert len(train_idx) == 60
    assert len(val_idx) == 20
    assert len(test_idx) == 20

    second_train, second_val, second_test = create_partition_indices(
        target,
        train_fraction=0.6,
        validation_fraction=0.2,
        test_fraction=0.2,
        random_state=7,
    )
    assert np.array_equal(train_idx, second_train)
    assert np.array_equal(val_idx, second_val)
    assert np.array_equal(test_idx, second_test)


def test_canonicalize_income_labels_supports_adult_representations():
    values = pd.Series([
        "<=50K",
        ">50K",
        " <=50K. ",
        " >50K. ",
        "  <=50K  ",
        "  >50K  ",
    ])

    normalized = _canonicalize_income_labels(values)

    assert normalized.tolist() == [0, 1, 0, 1, 0, 1]


def test_canonicalize_income_labels_accepts_mixed_supported_representations():
    values = pd.Series([" <=50K ", ">50K.", "<=50K.", " >50K "])
    normalized = _canonicalize_income_labels(values)
    assert normalized.tolist() == [0, 1, 0, 1]


def test_canonicalize_income_labels_rejects_unexpected_values():
    values = pd.Series(["<=50K", "unexpected", ">50K"])

    with pytest.raises(ValueError, match="unexpected|Observed unique values"):
        _canonicalize_income_labels(values)


def test_canonicalize_income_labels_rejects_missing_values():
    values = pd.Series(["<=50K", np.nan, ">50K"])

    with pytest.raises(ValueError, match="missing|NaN|unexpected"):
        _canonicalize_income_labels(values)


def test_save_predictions_preserves_original_row_alignment(tmp_path):
    data = pd.DataFrame(
        {
            "feature_1": [0.1, 0.2, 0.3],
            "feature_2": ["a", "b", "a"],
        },
        index=[10, 42, 500],
    )
    target = pd.Series([0, 1, 0], index=[10, 42, 500])
    protected = pd.DataFrame({"sex": ["F", "M", "F"]}, index=[10, 42, 500])
    model_predictions = {
        "model_a": np.array([0.2, 0.8, 0.3]),
        "model_b": np.array([0.4, 0.6, 0.7]),
    }

    output_path = tmp_path / "predictions.csv"
    _save_predictions(
        output_path,
        "validation",
        data,
        target,
        protected,
        model_predictions,
    )

    frame = pd.read_csv(output_path)
    assert frame["row_index"].tolist() == [10, 42, 500]
    assert frame["model_a_probability"].tolist() == [0.2, 0.8, 0.3]
    assert frame["model_b_probability"].tolist() == [0.4, 0.6, 0.7]


def test_local_fairness_discrepancy_hand_calculated_neighborhood():
    query = np.array([0.0, 0.0])
    reference_features = np.array(
        [
            [0.00, 0.00],
            [0.05, 0.00],
            [0.00, 0.10],
            [2.00, 0.00],
            [2.10, 0.00],
            [2.20, 0.00],
        ]
    )
    protected = np.array([0, 0, 0, 1, 1, 1])
    predictions = np.array([0.90, 0.70, 0.20, 0.10, 0.40, 0.80])

    score = local_fairness_discrepancy(
        query,
        reference_features,
        protected,
        predictions,
        k=6,
    )

    assert score == pytest.approx(1.0 / 3.0)


def test_local_fairness_discrepancy_zero_when_rates_match():
    query = np.array([0.0, 0.0])
    reference_features = np.array(
        [
            [0.00, 0.00],
            [0.05, 0.00],
            [0.00, 0.10],
            [2.00, 0.00],
            [2.10, 0.00],
            [2.20, 0.00],
        ]
    )
    protected = np.array([0, 0, 0, 1, 1, 1])
    predictions = np.array([0.90, 0.70, 0.20, 0.90, 0.70, 0.20])

    score = local_fairness_discrepancy(
        query,
        reference_features,
        protected,
        predictions,
        k=6,
    )

    assert score == pytest.approx(0.0)


def test_local_fairness_discrepancy_rejects_missing_group_in_neighborhood():
    query = np.array([0.0, 0.0])
    reference_features = np.array(
        [
            [0.00, 0.00],
            [0.05, 0.00],
            [0.10, 0.00],
            [0.20, 0.00],
            [0.30, 0.00],
            [0.40, 0.00],
        ]
    )
    protected = np.array([0, 0, 0, 0, 0, 0])
    predictions = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])

    with pytest.raises(ValueError, match="both protected groups|missing"):
        local_fairness_discrepancy(query, reference_features, protected, predictions, k=6)


def test_local_fairness_discrepancy_validates_k_and_reference_size():
    query = np.array([0.0, 0.0])
    reference_features = np.array([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0]])
    protected = np.array([0, 1, 0])
    predictions = np.array([0.9, 0.2, 0.6])

    with pytest.raises(ValueError):
        local_fairness_discrepancy(query, reference_features, protected, predictions, k=0)

    with pytest.raises(ValueError):
        local_fairness_discrepancy(query, reference_features, protected, predictions, k=4)

    with pytest.raises(ValueError):
        validate_neighborhood_size(5, 3)


def test_local_fairness_discrepancy_validates_alignment_and_inputs():
    query = np.array([0.0, 0.0])
    reference_features = np.array([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0]])
    protected = np.array([0, 1])
    predictions = np.array([0.9, 0.2, 0.6])

    with pytest.raises(ValueError, match="same number of rows|same length"):
        local_fairness_discrepancy(query, reference_features, protected, predictions, k=3)

    with pytest.raises(ValueError, match="matching column counts|must be a 1D or 2D numeric array"):
        local_fairness_discrepancy(np.array([1, 2, 3]), reference_features, protected, predictions, k=3)


def test_local_fairness_discrepancy_is_deterministic():
    query = np.array([0.0, 0.0])
    reference_features = np.array(
        [
            [0.00, 0.00],
            [0.05, 0.00],
            [0.00, 0.10],
            [2.00, 0.00],
            [2.10, 0.00],
            [2.20, 0.00],
        ]
    )
    protected = np.array([0, 0, 0, 1, 1, 1])
    predictions = np.array([0.90, 0.70, 0.20, 0.10, 0.40, 0.80])

    first = local_fairness_discrepancy(query, reference_features, protected, predictions, k=6)
    second = local_fairness_discrepancy(query, reference_features, protected, predictions, k=6)

    assert first == pytest.approx(second)
    assert first == pytest.approx(1.0 / 3.0)
