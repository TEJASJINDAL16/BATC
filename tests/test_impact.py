import numpy as np
import pandas as pd
import pytest

from batc.impact import (
    build_risk_frame,
    budget_metrics,
    compute_lfd_error_association,
    compute_subgroup_metrics,
    error_priority_metrics,
    evaluate_dual_queue_strategy,
    evaluate_method_comparison,
    select_review_indices,
    validate_row_alignment,
    write_diagnostic_audit,
    write_dual_queue_outputs,
    write_redesign_outputs,
    write_subgroup_outputs,
)


def test_budget_metrics_match_expected_review_selection():
    error_indicator = np.array([1, 0, 1, 0, 1, 0], dtype=int)
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1], dtype=float)

    metrics = budget_metrics(error_indicator, scores, budget_fraction=0.5)

    assert metrics["n_selected"] == 3
    assert metrics["selected_fraction"] == pytest.approx(0.5)
    assert metrics["error_capture_rate"] == pytest.approx(2.0 / 3.0)
    assert metrics["review_precision"] == pytest.approx(2.0 / 3.0)
    assert metrics["lift_over_random"] == pytest.approx(4.0 / 3.0)


def test_select_review_indices_stable_on_ties():
    scores = np.array([0.5, 0.5, 0.4, 0.2], dtype=float)
    selected = select_review_indices(scores, budget_fraction=0.5)
    assert selected.tolist() == [0, 1]


def test_error_priority_metrics_return_nan_for_single_class():
    metrics = error_priority_metrics(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))
    assert metrics["auroc"] is None
    assert metrics["average_precision"] is None


def test_validate_row_alignment_rejects_mismatches():
    predictions = pd.DataFrame(
        {
            "partition": ["validation", "validation"],
            "row_index": [10, 11],
            "target": [0, 1],
            "predicted_class": [0, 1],
        }
    )
    trust = pd.DataFrame(
        {
            "partition": ["validation", "validation"],
            "row_index": [10, 99],
            "confidence": [0.8, 0.4],
            "normalized_uncertainty": [0.2, 0.8],
            "cts": [0.6, 0.4],
        }
    )

    with pytest.raises(ValueError, match="Row alignment mismatch"):
        validate_row_alignment(predictions, trust)


def test_evaluate_method_comparison_excludes_missing_cts_without_zero_fill():
    predictions = pd.DataFrame(
        {
            "partition": ["validation", "validation", "validation"],
            "row_index": [10, 11, 12],
            "target": [0, 1, 1],
            "predicted_class": [0, 0, 1],
        }
    )
    trust = pd.DataFrame(
        {
            "partition": ["validation", "validation", "validation"],
            "row_index": [10, 11, 12],
            "confidence": [0.8, 0.6, 0.4],
            "normalized_uncertainty": [0.1, 0.3, 0.5],
            "cts": [0.7, np.nan, 0.2],
        }
    )

    budget_frame, summary = evaluate_method_comparison(predictions, trust, budgets=(0.5,))

    assert summary["n_missing_cts"] == 1
    assert summary["n_complete_case_rows"] == 2
    assert budget_frame["method"].isin(["confidence_only", "uncertainty_only", "batc"]).all()
    assert (budget_frame["method"] == "batc").sum() == 1
    assert budget_frame["n_selected"].tolist() == [1, 1, 1]


def test_evaluate_method_comparison_accepts_predictions_probability_schema():
    predictions = pd.DataFrame(
        {
            "partition": ["validation", "validation", "validation"],
            "row_index": [20, 21, 22],
            "target": [1, 0, 1],
            "ensemble_probability": [0.20, 0.60, 0.90],
        }
    )
    trust = pd.DataFrame(
        {
            "partition": ["validation", "validation", "validation"],
            "row_index": [20, 21, 22],
            "target": [1, 0, 1],
            "confidence": [0.80, 0.40, 0.10],
            "normalized_uncertainty": [0.15, 0.35, 0.55],
            "cts": [0.30, 0.80, 0.25],
            "predicted_class": [0, 1, 1],
        }
    )

    budget_frame, summary = evaluate_method_comparison(predictions, trust, budgets=(0.5,))

    assert summary["n_complete_case_rows"] == 3
    assert (budget_frame["method"] == "confidence_only").sum() == 1
    assert (budget_frame["method"] == "batc").sum() == 1


def test_compute_subgroup_metrics_handles_missing_protected_attributes_and_small_groups():
    frame = pd.DataFrame(
        {
            "partition": ["validation"] * 4,
            "row_index": [1, 2, 3, 4],
            "target": [0, 1, 1, 0],
            "predicted_class": [0, 1, 1, 1],
            "action": ["REJECT", "REJECT", "ACCEPT", "ACCEPT"],
            "protected_sex": ["Male", "Male", "Female", None],
            "protected_race": ["White", "White", "Black", "White"],
        }
    )

    stats = compute_subgroup_metrics(frame, "protected_sex")
    assert "Female" in stats["group"].tolist()
    assert any(stats["small_group"])
    assert "accept_error_rate" in stats.columns

    with pytest.raises(ValueError, match="protected attribute"):
        compute_subgroup_metrics(frame.drop(columns=["protected_sex"]), "protected_sex")


def test_compute_lfd_error_association_reports_missingness_and_coverage():
    frame = pd.DataFrame(
        {
            "error_indicator": [0, 1, 1, 0],
            "lfd_aggregated": [0.10, 0.20, np.nan, 0.30],
        }
    )

    summary = compute_lfd_error_association(frame)
    assert summary["valid_lfd_coverage"] == pytest.approx(0.75)
    assert summary["missing_lfd_fraction"] == pytest.approx(0.25)
    assert summary["valid_rows"] == 3


def test_build_risk_frame_includes_lfd_and_dual_objective_scores():
    frame = pd.DataFrame(
        {
            "partition": ["validation"] * 3,
            "row_index": [1, 2, 3],
            "target": [0, 1, 0],
            "predicted_class": [1, 1, 0],
            "confidence": [0.2, 0.7, 0.9],
            "normalized_uncertainty": [0.8, 0.2, 0.1],
            "cts": [0.2, 0.8, 0.6],
            "lfd_aggregated": [0.9, 0.1, 0.6],
        }
    )

    risk = build_risk_frame(frame)
    assert {"confidence_only_risk", "uncertainty_only_risk", "lfd_only_risk", "dual_objective_risk"}.issubset(risk.columns)
    assert risk["lfd_only_risk"].iloc[0] > risk["lfd_only_risk"].iloc[1]
    assert risk["dual_objective_risk"].iloc[0] > risk["dual_objective_risk"].iloc[1]


def test_write_redesign_outputs_handles_missing_values_and_row_alignment(tmp_path):
    predictions = pd.DataFrame(
        {
            "partition": ["validation", "validation", "validation"],
            "row_index": [10, 11, 12],
            "target": [0, 1, 0],
            "predicted_class": [0, 1, 1],
        }
    )
    trust = pd.DataFrame(
        {
            "partition": ["validation", "validation", "validation"],
            "row_index": [10, 11, 12],
            "confidence": [0.9, 0.4, 0.8],
            "normalized_uncertainty": [0.1, 0.6, 0.2],
            "cts": [0.3, np.nan, 0.5],
            "lfd_aggregated": [0.8, 0.3, np.nan],
        }
    )

    result = write_redesign_outputs(predictions, trust, output_dir=tmp_path)
    assert (tmp_path / "redesign_budget_comparisons.csv").exists()
    assert (tmp_path / "REDESIGN_REPORT.md").exists()
    assert result["n_valid_rows"] == 1
    assert result["n_methods"] >= 5


def test_evaluate_dual_queue_strategy_uses_exact_budget_and_deduplicates_overlaps():
    predictions = pd.DataFrame(
        {
            "partition": ["validation"] * 4,
            "row_index": [1, 2, 3, 4],
            "target": [0, 1, 0, 1],
            "predicted_class": [1, 1, 0, 0],
        }
    )
    trust = pd.DataFrame(
        {
            "partition": ["validation"] * 4,
            "row_index": [1, 2, 3, 4],
            "confidence": [0.95, 0.80, 0.40, 0.90],
            "normalized_uncertainty": [0.05, 0.20, 0.70, 0.10],
            "cts": [0.20, 0.60, 0.80, 0.30],
            "lfd_aggregated": [0.90, 0.10, 0.80, 0.70],
        }
    )

    result = evaluate_dual_queue_strategy(predictions, trust, budgets=(0.5,))
    assert result["n_selected"].tolist() == [2]
    assert result["selected_fraction"].tolist() == pytest.approx([0.5])


def test_write_diagnostic_audit_records_score_direction_and_missingness(tmp_path):
    predictions = pd.DataFrame(
        {
            "partition": ["validation"] * 4,
            "row_index": [1, 2, 3, 4],
            "target": [0, 0, 1, 1],
            "predicted_class": [1, 0, 1, 0],
        }
    )
    trust = pd.DataFrame(
        {
            "partition": ["validation"] * 4,
            "row_index": [1, 2, 3, 4],
            "confidence": [0.20, 0.90, 0.40, 0.80],
            "normalized_uncertainty": [0.80, 0.10, 0.60, 0.20],
            "cts": [0.10, 0.85, 0.20, 0.75],
            "lfd_aggregated": [0.90, 0.10, 0.80, 0.30],
            "fuzzy_fallback": [False, False, True, False],
            "fuzzy_output_label": ["Very Low", "Guarded", "Guarded", "High"],
        }
    )

    result = write_diagnostic_audit(predictions, trust, output_dir=tmp_path)
    assert (tmp_path / "diagnostic_audit.csv").exists()
    assert result["n_total_rows"] == 4
    assert result["n_valid_rows"] == 4

    audit = pd.read_csv(tmp_path / "diagnostic_audit.csv")
    batc_gap = audit.loc[audit["metric"] == "batc_risk_gap_error_minus_correct", "value"].iloc[0]
    confidence_gap = audit.loc[audit["metric"] == "confidence_only_risk_gap_error_minus_correct", "value"].iloc[0]
    assert batc_gap > 0.0 or confidence_gap > 0.0


def test_write_dual_queue_outputs_handles_missing_scores_and_row_alignment(tmp_path):
    predictions = pd.DataFrame(
        {
            "partition": ["validation", "validation", "validation"],
            "row_index": [10, 11, 12],
            "target": [0, 1, 0],
            "predicted_class": [1, 1, 0],
        }
    )
    trust = pd.DataFrame(
        {
            "partition": ["validation", "validation", "validation"],
            "row_index": [10, 11, 12],
            "confidence": [0.9, 0.4, np.nan],
            "normalized_uncertainty": [0.1, 0.6, 0.2],
            "cts": [0.3, np.nan, 0.5],
            "lfd_aggregated": [0.8, 0.3, 0.6],
        }
    )

    result = write_dual_queue_outputs(predictions, trust, output_dir=tmp_path)
    assert (tmp_path / "dual_queue_comparisons.csv").exists()
    assert (tmp_path / "DUAL_QUEUE_REPORT.md").exists()
    assert result["n_valid_rows"] == 1
    assert result["n_rows"] == 4


def test_write_subgroup_outputs_creates_tables_and_report(tmp_path):
    predictions = pd.DataFrame(
        {
            "partition": ["validation", "validation"],
            "row_index": [10, 11],
            "target": [0, 1],
            "protected_sex": ["Male", "Female"],
            "protected_race": ["White", "Black"],
        }
    )
    trust = pd.DataFrame(
        {
            "partition": ["validation", "validation"],
            "row_index": [10, 11],
            "predicted_class": [0, 1],
            "action": ["REJECT", "ACCEPT"],
            "lfd_aggregated": [0.1, 0.5],
            "confidence": [0.8, 0.7],
            "normalized_uncertainty": [0.1, 0.2],
            "cts": [0.2, 0.8],
        }
    )

    result = write_subgroup_outputs(predictions, trust, output_dir=tmp_path)
    assert (tmp_path / "subgroup_diagnostics.csv").exists()
    assert (tmp_path / "SUBGROUP_REPORT.md").exists()
    assert (tmp_path / "figures").exists()
    assert result["n_group_rows"] >= 4
