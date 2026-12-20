"""Run a leakage-safe BATC-Hybrid comparison against the existing baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from batc.data import create_partition_indices, load_dataset
from batc.hybrid import build_hybrid_case_table, evaluate_hybrid_results


def _read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required artifact is missing: {path}")
    return pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the BATC-Hybrid error-risk experiment.")
    parser.add_argument("--metrics-dir", type=Path, default=Path("outputs/metrics"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/impact/hybrid"))
    parser.add_argument(
        "--case-rows-only",
        action="store_true",
        help=(
            "Write the sanitized case-level hybrid score export "
            "without replacing comparison outputs."
        ),
    )
    args = parser.parse_args()

    config = {
        "data": {
            "dataset_name": "adult",
            "dataset_version": 2,
            "target_column": "income",
            "protected_attributes": ["sex", "race"],
            "exclude_protected": True,
            "split": {"train": 0.60, "validation": 0.20, "test": 0.20},
        },
        "random_seed": 7,
    }
    dataset, _ = load_dataset(config)
    train_idx, validation_idx, test_idx = create_partition_indices(
        dataset["income"],
        train_fraction=0.60,
        validation_fraction=0.20,
        test_fraction=0.20,
        random_state=7,
    )
    train_df = dataset.iloc[train_idx].copy()

    validation_predictions = _read_table(
        args.metrics_dir / "predictions" / "validation_predictions.csv"
    )
    validation_trust = _read_table(args.metrics_dir / "trust" / "validation_trust_predictions.csv")
    test_predictions = _read_table(args.metrics_dir / "predictions" / "test_predictions.csv")
    test_trust = _read_table(args.metrics_dir / "trust" / "test_trust_predictions.csv")

    if args.case_rows_only:
        case_rows = build_hybrid_case_table(
            train_df,
            validation_predictions,
            validation_trust,
            test_predictions,
            test_trust,
            target_column="income",
            protected_attributes=["sex", "race"],
            random_state=7,
            include_lfd=False,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        case_rows_path = args.output_dir / "hybrid_case_rows.csv"
        case_rows.to_csv(case_rows_path, index=False)
        print(f"Saved sanitized hybrid case rows to {case_rows_path}")
        return

    summary = evaluate_hybrid_results(
        train_df,
        validation_predictions,
        validation_trust,
        test_predictions,
        test_trust,
        target_column="income",
        protected_attributes=["sex", "race"],
        budgets=(0.05, 0.10, 0.20, 0.30),
        random_state=7,
        include_lfd=False,
    )

    validation_records = summary["validation"]
    test_records = summary["test"]
    comparison = pd.DataFrame(validation_records + test_records)
    comparison_path = args.output_dir / "hybrid_comparisons.csv"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(comparison_path, index=False)

    case_rows = build_hybrid_case_table(
        train_df,
        validation_predictions,
        validation_trust,
        test_predictions,
        test_trust,
        target_column="income",
        protected_attributes=["sex", "race"],
        random_state=7,
        include_lfd=False,
    )
    case_rows_path = args.output_dir / "hybrid_case_rows.csv"
    case_rows.to_csv(case_rows_path, index=False)

    summary_path = args.output_dir / "hybrid_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=True)

    model_metrics = summary["model_selection_metrics"]
    report_lines = [
        "# BATC-Hybrid evaluation",
        "",
        "This is a hybrid error-prioritization experiment. It compares the selected meta-model "
        "against confidence-only, uncertainty-only, and the existing fuzzy CTS on identical "
        "eligible rows.",
        "",
        "- Validation data was used to choose the error-risk model.",
        "- The test holdout is exploratory and should be treated as such unless confirmed on a "
        "fresh holdout or cross-validation.",
        "- Protected attributes are excluded from the hybrid error model. LFD remains separate "
        "in this initial comparison.",
        "",
        f"- Selected meta-model: {summary['selected_model']}",
        f"- Validation AUROC: {model_metrics['auroc']:.4f}",
        f"- Validation average precision: {model_metrics['average_precision']:.4f}",
        "",
        "## Validation and test comparison",
        "",
    ]
    preview_columns = [
        "partition",
        "method",
        "budget_fraction",
        "n_selected",
        "selected_fraction",
        "error_capture_rate",
        "review_precision",
        "auroc",
        "average_precision",
        "brier_score",
        "ece",
    ]
    preview = comparison[preview_columns].copy()
    try:
        table = preview.to_markdown(index=False)
    except Exception:
        table = preview.to_csv(index=False)
    report_lines.append(table)
    report_lines.append("")
    report_lines.append("## Notes")
    for note in summary["notes"]:
        report_lines.append(f"- {note}")

    report_path = args.output_dir / "HYBRID_REPORT.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print(f"Saved hybrid comparison CSV to {comparison_path}")
    print(f"Saved hybrid summary JSON to {summary_path}")
    print(f"Saved hybrid report to {report_path}")


if __name__ == "__main__":
    main()
