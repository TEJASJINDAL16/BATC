from __future__ import annotations

import pandas as pd
import pytest

from demo_app import (
    align_prediction_and_trust,
    build_review_queue,
    interpret_risk_score,
    load_hybrid_case_table,
    safe_display_value,
)


def test_load_hybrid_case_table_reads_row_aligned_export(tmp_path):
    predictions = pd.DataFrame(
        {
            "partition": ["validation", "validation"],
            "row_index": [10, 11],
            "target": [0, 1],
            "ensemble_probability": [0.8, 0.4],
            "predicted_class": [1, 0],
        }
    )
    trust = pd.DataFrame(
        {
            "partition": ["validation", "validation"],
            "row_index": [10, 11],
            "confidence": [0.8, 0.6],
            "normalized_uncertainty": [0.1, 0.2],
            "cts": [0.4, 0.7],
            "lfd_aggregated": [0.2, 0.8],
        }
    )
    predictions_path = tmp_path / "validation_predictions.csv"
    trust_path = tmp_path / "validation_trust_predictions.csv"
    predictions.to_csv(predictions_path, index=False)
    trust.to_csv(trust_path, index=False)

    rows = load_hybrid_case_table(predictions_path, trust_path)
    assert list(rows.columns) == [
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
    assert rows["partition"].tolist() == ["validation", "validation"]


def test_align_prediction_and_trust_rejects_mismatch():
    predictions = pd.DataFrame(
        {
            "partition": ["validation"],
            "row_index": [1],
            "target": [0],
            "predicted_class": [0],
        }
    )
    trust = pd.DataFrame(
        {
            "partition": ["validation"],
            "row_index": [99],
            "cts": [0.2],
        }
    )

    with pytest.raises(ValueError, match="Row alignment mismatch"):
        align_prediction_and_trust(predictions, trust)


def test_interpret_risk_score_handles_direction_and_missing_values():
    assert interpret_risk_score(0.9, "hybrid_error_risk") == "higher risk"
    assert interpret_risk_score(0.2, "confidence") == "higher confidence / lower risk"
    assert interpret_risk_score(float("nan"), "cts") == "missing"


def test_safe_display_value_handles_missing_and_lists():
    assert safe_display_value(None) == "Missing"
    assert safe_display_value(["A", "B"]) == "A, B"
    assert safe_display_value(0.25) == 0.25


def test_review_queue_budget_uses_eligible_scores():
    frame = pd.DataFrame(
        {
            "row_index": [1, 2, 3, 4, 5],
            "confidence": [0.2, 0.4, 0.8, 0.1, 0.3],
            "normalized_uncertainty": [0.1, 0.2, 0.3, 0.1, 0.2],
            "cts": [0.4, 0.5, 0.6, 0.3, float("nan")],
            "hybrid_error_risk": [0.9, 0.7, float("nan"), 0.2, float("nan")],
        }
    )

    queue = build_review_queue(frame, method="hybrid_error_risk", budget_fraction=0.25)

    assert queue["row_index"].tolist() == [1]
    assert queue["risk_score"].tolist() == [0.9]
