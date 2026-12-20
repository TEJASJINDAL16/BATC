"""Load saved experiment outputs and generate calibration/error-detection summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from batc.calibration import (
    apply_calibration,
    expected_calibration_error,
    fit_calibration_model,
    reliability_diagram_data,
)
from batc.metrics import brier_score, log_loss_score
from batc.uncertainty import (
    ensemble_variance,
    error_detection_metrics,
    predictive_uncertainty,
)


def join_prediction_scores(
    predictions: pd.DataFrame | np.ndarray,
    scores: pd.DataFrame | np.ndarray,
    *,
    id_columns: tuple[str, ...] = ("partition", "row_index"),
) -> pd.DataFrame:
    """Join prediction rows to score rows on the original row identifier without reordering."""
    if not isinstance(predictions, pd.DataFrame):
        predictions = pd.DataFrame(predictions.tolist() if isinstance(predictions, np.ndarray) else predictions)
    if not isinstance(scores, pd.DataFrame):
        scores = pd.DataFrame(scores.tolist() if isinstance(scores, np.ndarray) else scores)
    return predictions.merge(scores, on=list(id_columns), how="inner", validate="one_to_one")


def _plot_reliability(
    path: Path,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    title: str,
) -> None:
    """Save a reliability diagram for a probability vector."""
    data = reliability_diagram_data(y_true, probabilities, bins=10)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="gray", label="perfect calibration")
    valid = ~np.isnan(np.asarray(data["avg_confidence"], dtype=float))
    if np.any(valid):
        ax.plot(
            np.asarray(data["avg_confidence"], dtype=float)[valid],
            np.asarray(data["avg_accuracy"], dtype=float)[valid],
            marker="o",
            linestyle="-",
            label="observed",
        )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _baseline_calibration_record(
    model_name: str,
    split_name: str,
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float | str | int]:
    """Summarize calibration quality for one model on one split."""
    ece = expected_calibration_error(y_true, probabilities, bins=10)
    return {
        "model": model_name,
        "split": split_name,
        "n_samples": int(len(y_true)),
        "ece": float(ece),
        "brier_score": float(brier_score(y_true, probabilities)),
        "log_loss": float(log_loss_score(y_true, probabilities)),
    }


def _error_eval_record(
    model_name: str,
    signal_name: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, float | int | str]:
    """Compute and package an error-detection score summary for one signal."""
    metrics = error_detection_metrics(y_true, scores, threshold=threshold)
    record = {
        "model": model_name,
        "signal": signal_name,
        "threshold": float(metrics["threshold"]),
        "error_prevalence": float(metrics["error_prevalence"]),
        "n_positive": int(metrics["n_positive"]),
        "n_negative": int(metrics["n_negative"]),
        "auroc": float(metrics["auroc"]) if not np.isnan(metrics["auroc"]) else None,
        "auprc": float(metrics["auprc"]) if not np.isnan(metrics["auprc"]) else None,
    }
    return record


def main() -> None:
    """Compute calibration and error-detection diagnostics for the saved Adult baseline outputs."""
    parser = argparse.ArgumentParser(description="Analyze BATC Lab experiment outputs.")
    parser.add_argument("--metrics-dir", type=Path, default=Path("outputs/metrics"))
    parser.add_argument("--figures-dir", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()

    metrics_dir = args.metrics_dir
    figures_dir = args.figures_dir
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    predictions_dir = metrics_dir / "predictions"
    validation_df = pd.read_csv(predictions_dir / "validation_predictions.csv")
    test_df = pd.read_csv(predictions_dir / "test_predictions.csv")

    probability_columns = [
        column for column in validation_df.columns if column.endswith("_probability")
    ]
    calibration_rows: list[dict[str, float | str | int]] = []
    error_rows: list[dict[str, float | int | str | None]] = []

    member_probability_columns = [
        column for column in probability_columns if not column.startswith("ensemble")
    ]

    for column in probability_columns:
        model_name = column.replace("_probability", "")
        val_probs = validation_df[column].to_numpy(dtype=float)
        test_probs = test_df[column].to_numpy(dtype=float)
        val_labels = validation_df["target"].to_numpy(dtype=int)
        test_labels = test_df["target"].to_numpy(dtype=int)

        calibration_rows.append(
            _baseline_calibration_record(model_name, "validation", val_labels, val_probs)
        )
        calibration_rows.append(
            _baseline_calibration_record(model_name, "test", test_labels, test_probs)
        )

        _plot_reliability(
            figures_dir / f"reliability_{model_name}_raw.png",
            test_labels,
            test_probs,
            title=f"{model_name}: raw test reliability",
        )

        calibrator = fit_calibration_model(val_labels, val_probs, method="platt")
        calibrated_test_probs = apply_calibration(test_probs, calibrator)
        _plot_reliability(
            figures_dir / f"reliability_{model_name}_calibrated.png",
            test_labels,
            calibrated_test_probs,
            title=f"{model_name}: calibrated test reliability",
        )

        calibration_rows.append(
            {
                "model": model_name,
                "split": "test_calibrated",
                "n_samples": int(len(test_labels)),
                "ece": float(expected_calibration_error(test_labels, calibrated_test_probs, bins=10)),
                "brier_score": float(brier_score(test_labels, calibrated_test_probs)),
                "log_loss": float(log_loss_score(test_labels, calibrated_test_probs)),
            }
        )

        val_error = (validation_df[column].ge(0.5).astype(int) != val_labels).astype(int)
        test_error = (test_df[column].ge(0.5).astype(int) != test_labels).astype(int)

        confidence_val = predictive_uncertainty(val_probs)
        confidence_test = predictive_uncertainty(test_probs)
        calibrated_test_uncertainty = predictive_uncertainty(calibrated_test_probs)

        member_matrix = validation_df[member_probability_columns].to_numpy(dtype=float).T
        member_matrix_test = test_df[member_probability_columns].to_numpy(dtype=float).T
        val_ensemble_variance = ensemble_variance(member_matrix)
        test_ensemble_variance = ensemble_variance(member_matrix_test)

        error_rows.append(
            _error_eval_record(model_name, "confidence", test_error, confidence_test)
        )
        error_rows.append(
            _error_eval_record(
                model_name,
                "calibrated_confidence",
                test_error,
                calibrated_test_uncertainty,
            )
        )
        error_rows.append(
            _error_eval_record(model_name, "ensemble_variance", test_error, test_ensemble_variance)
        )

        if np.unique(val_error).size >= 2:
            combined_features_val = np.column_stack([confidence_val, val_ensemble_variance])
            clf = __import__("sklearn.linear_model", fromlist=["LogisticRegression"]).LogisticRegression(
                max_iter=2000, random_state=7
            )
            clf.fit(combined_features_val, val_error)
            combined_features_test = np.column_stack([confidence_test, test_ensemble_variance])
            combined_scores = clf.predict_proba(combined_features_test)[:, 1]
        else:
            combined_scores = np.full_like(confidence_test, np.nan, dtype=float)
        error_rows.append(
            _error_eval_record(model_name, "combined_confidence_variance", test_error, combined_scores)
        )

    calibration_df = pd.DataFrame(calibration_rows)
    error_df = pd.DataFrame(error_rows)

    calibration_df.to_csv(metrics_dir / "calibration_metrics.csv", index=False)
    error_df.to_csv(metrics_dir / "error_detection_metrics.csv", index=False)
    (metrics_dir / "calibration_summary.json").write_text(
        json.dumps(calibration_df.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )
    (metrics_dir / "error_detection_summary.json").write_text(
        json.dumps(error_df.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )

    print(f"Saved calibration metrics to {metrics_dir / 'calibration_metrics.csv'}")
    print(f"Saved error-detection metrics to {metrics_dir / 'error_detection_metrics.csv'}")
    print(f"Saved reliability plots to {figures_dir}")


if __name__ == "__main__":
    main()
