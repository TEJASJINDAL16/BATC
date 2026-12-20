import numpy as np
import pandas as pd
import pytest

from batc.data import build_preprocessor, prepare_feature_matrix
from batc.fuzzy import (
    DEFAULT_FUZZY_CONFIG,
    evaluate_fuzzy_trust,
    fuzzy_rule_output,
    mamdani_minimum,
    trapezoid_membership,
    triangle_membership,
)


def test_prepare_feature_matrix_excludes_protected_attributes_by_default():
    df = pd.DataFrame(
        {
            "age": [30, 40, 50],
            "sex": ["F", "M", "F"],
            "race": ["White", "Black", "White"],
            "income": [0, 1, 0],
        }
    )

    X, y, protected = prepare_feature_matrix(
        df,
        target_column="income",
        protected_attributes=["sex", "race"],
        exclude_protected=True,
    )

    assert list(X.columns) == ["age"]
    assert y.tolist() == [0, 1, 0]
    assert list(protected.columns) == ["sex", "race"]


def test_build_preprocessor_handles_unknown_categorical_values():
    df = pd.DataFrame(
        {
            "age": [25, 35, 45, 55],
            "sex": ["F", "M", "F", "X"],
            "income": [0, 1, 0, 1],
        }
    )

    preprocessor = build_preprocessor(
        df[["age", "sex"]],
        protected_attributes=[],
        target_column="income",
    )
    transformed = preprocessor.fit_transform(df[["age", "sex"]])

    assert transformed.shape[0] == df.shape[0]
    assert transformed.shape[1] > 0
    assert transformed.dtype.kind in {"f", "i"}


def test_membership_functions_have_expected_boundaries_and_overlap():
    assert triangle_membership(0.2, 0.0, 0.5, 1.0) == pytest.approx(0.4)
    assert triangle_membership(0.5, 0.0, 0.5, 1.0) == pytest.approx(1.0)
    assert triangle_membership(0.8, 0.0, 0.5, 1.0) == pytest.approx(0.4)
    assert trapezoid_membership(0.5, 0.0, 0.2, 0.8, 1.0) == pytest.approx(1.0)
    assert trapezoid_membership(0.1, 0.0, 0.2, 0.8, 1.0) == pytest.approx(0.5)
    assert trapezoid_membership(0.9, 0.0, 0.2, 0.8, 1.0) == pytest.approx(0.5)


def test_fuzzy_rule_helpers_respect_minimum_and_implication():
    assert mamdani_minimum([0.7, 0.9, 0.2]) == pytest.approx(0.2)
    assert fuzzy_rule_output(0.4, 0.9) == pytest.approx(0.4)


def test_evaluate_fuzzy_trust_implements_rule_r1_high_confidence_low_uncertainty_negligible_bias():
    result = evaluate_fuzzy_trust(0.9, 0.02, 0.02)
    assert result["cts"] > 0.8
    assert result["fallback_used"] is False
    assert any(rule["id"] == "R1" for rule in result["fired_rules"])


def test_evaluate_fuzzy_trust_implements_rule_r6_low_confidence_any_bias():
    result = evaluate_fuzzy_trust(0.1, 0.10, 0.60)
    assert result["cts"] < 0.3
    assert any(rule["id"] == "R6" for rule in result["fired_rules"])


def test_evaluate_fuzzy_trust_implements_rule_r3_high_confidence_high_uncertainty_any_bias():
    result = evaluate_fuzzy_trust(0.9, 0.23, 0.70)
    assert result["cts"] < 0.5
    assert any(rule["id"] == "R3" for rule in result["fired_rules"])


def test_evaluate_fuzzy_trust_implements_rule_r8_medium_confidence_low_uncertainty_moderate_bias():
    result = evaluate_fuzzy_trust(0.55, 0.05, 0.55)
    assert result["cts"] < 0.6
    assert any(rule["id"] == "R8" for rule in result["fired_rules"])


def test_invalid_inputs_and_bounds_are_rejected():
    with pytest.raises(ValueError):
        evaluate_fuzzy_trust(-0.1, 0.1, 0.5)
    with pytest.raises(ValueError):
        evaluate_fuzzy_trust(0.5, -0.1, 0.5)
    with pytest.raises(ValueError):
        evaluate_fuzzy_trust(0.5, 0.3, 1.1)
    with pytest.raises(ValueError):
        evaluate_fuzzy_trust(np.nan, 0.1, 0.5)


def test_no_rule_fallback_is_explicit_and_guarded():
    result = evaluate_fuzzy_trust(0.5, 0.12, 0.5)
    assert result["fallback_used"] is False
    assert 0.0 <= result["cts"] <= 1.0

    result = evaluate_fuzzy_trust(0.5, 0.50, 0.50)
    assert result["fallback_used"] is False
    assert 0.0 <= result["cts"] <= 1.0


def test_repeated_runs_are_deterministic():
    first = evaluate_fuzzy_trust(0.85, 0.04, 0.10)
    second = evaluate_fuzzy_trust(0.85, 0.04, 0.10)
    assert first["cts"] == pytest.approx(second["cts"])
    assert first["fired_rules"] == second["fired_rules"]
    assert first["fallback_used"] == second["fallback_used"]


def test_default_config_is_documented_and_usable():
    assert "confidence" in DEFAULT_FUZZY_CONFIG["membership_functions"]
    assert "uncertainty" in DEFAULT_FUZZY_CONFIG["membership_functions"]
    assert "bias" in DEFAULT_FUZZY_CONFIG["membership_functions"]
    assert DEFAULT_FUZZY_CONFIG["fallback_label"] == "Guarded"
    assert 0.0 <= evaluate_fuzzy_trust(0.5, 0.05, 0.1)["cts"] <= 1.0
