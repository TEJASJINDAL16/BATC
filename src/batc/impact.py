"""Core impact-evaluation utilities for BATC review-priority comparisons."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from batc.decisions import cts_to_action, review_budget_count

DEFAULT_BUDGETS: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30)
RISK_METHODS: tuple[str, ...] = ("confidence_only", "uncertainty_only", "lfd_only", "batc", "dual_objective")
REDESIGN_METHODS: tuple[str, ...] = ("confidence_only", "uncertainty_only", "lfd_only", "batc", "dual_objective")
DUAL_OBJECTIVE_WEIGHTS: dict[str, float] = {"error_risk": 0.7, "lfd_risk": 0.3}
ID_COLUMNS: tuple[str, ...] = ("partition", "row_index")
ACTION_ORDER: tuple[str, ...] = ("REJECT", "REVIEW", "ACCEPT")
SMALL_GROUP_THRESHOLD: int = 30


def _binomial_interval(rate: float, n: int, *, z_value: float = 1.96) -> tuple[float, float]:
    """Return a 95% Wilson-style confidence interval for a Bernoulli rate."""
    if n <= 0 or not np.isfinite(rate):
        return np.nan, np.nan
    rate_value = float(np.clip(rate, 0.0, 1.0))
    standard_error = math.sqrt(max(rate_value * (1.0 - rate_value) / n, 0.0))
    half_width = z_value * standard_error
    lower = max(0.0, rate_value - half_width)
    upper = min(1.0, rate_value + half_width)
    return float(lower), float(upper)


def _safely_derive_predicted_class(frame: pd.DataFrame) -> pd.DataFrame:
    """Ensure each aligned frame has a predicted_class column derived from the schema in use."""
    result = frame.copy()
    if "predicted_class" not in result.columns:
        if "ensemble_probability" in result.columns:
            result["predicted_class"] = (
                pd.to_numeric(result["ensemble_probability"], errors="coerce") >= 0.5
            ).astype(int)
        else:
            raise ValueError("A predicted_class column is required for subgroup diagnostics.")
    return result


def _safely_derive_action(frame: pd.DataFrame) -> pd.DataFrame:
    """Ensure each aligned frame has an action label, deriving it from CTS when needed."""
    result = frame.copy()
    if "action" not in result.columns:
        if "cts" in result.columns:
            result["action"] = cts_to_action(result["cts"]).astype(str)
        else:
            result["action"] = "UNKNOWN"
    result["action"] = result["action"].astype(str).str.upper()
    return result


def compute_subgroup_metrics(
    frame: pd.DataFrame,
    protected_attribute: str,
    *,
    small_group_threshold: int = SMALL_GROUP_THRESHOLD,
) -> pd.DataFrame:
    """Compute subgroup rates for sample counts, classification errors, and action assignment."""
    if protected_attribute not in frame.columns:
        raise ValueError(f"protected attribute '{protected_attribute}' is missing from the evaluation frame.")
    if "target" not in frame.columns or "predicted_class" not in frame.columns:
        raise ValueError("Subgroup diagnostics require target and predicted_class columns.")

    analysis = frame.copy()
    analysis["error_indicator"] = (
        pd.to_numeric(analysis["target"], errors="coerce").astype(float)
        != pd.to_numeric(analysis["predicted_class"], errors="coerce").astype(float)
    ).astype(int)
    analysis = _safely_derive_action(analysis)

    valid_groups = analysis[protected_attribute].notna()
    analysis = analysis.loc[valid_groups].copy()
    if analysis.empty:
        return pd.DataFrame(
            columns=[
                "partition",
                "protected_attribute",
                "group",
                "n_samples",
                "error_rate",
                "reject_rate",
                "review_rate",
                "accept_rate",
                "reject_error_capture",
                "review_error_capture",
                "accept_error_capture",
                "accept_error_rate",
                "small_group",
                "n_errors",
                "ci_error_rate_lower",
                "ci_error_rate_upper",
                "ci_accept_rate_lower",
                "ci_accept_rate_upper",
            ]
        )

    rows: list[dict[str, Any]] = []
    total_errors = int(analysis["error_indicator"].sum())
    if "partition" in analysis.columns:
        grouped = analysis.groupby(["partition", protected_attribute], dropna=True, sort=True)
    else:
        grouped = analysis.groupby([protected_attribute], dropna=True, sort=True)
    for group_key, group_frame in grouped:
        if isinstance(group_key, tuple):
            partition_name, group_name = group_key
        else:
            partition_name, group_name = None, group_key
        group_frame = group_frame.copy()
        n_samples = int(len(group_frame))
        total_group_errors = int(group_frame["error_indicator"].sum())
        action_counts = group_frame["action"].value_counts(dropna=False).reindex(ACTION_ORDER, fill_value=0)
        reject_count = int(action_counts.get("REJECT", 0))
        review_count = int(action_counts.get("REVIEW", 0))
        accept_count = int(action_counts.get("ACCEPT", 0))

        reject_errors = int(group_frame.loc[group_frame["action"].eq("REJECT") & (group_frame["error_indicator"] == 1), "error_indicator"].sum())
        review_errors = int(group_frame.loc[group_frame["action"].eq("REVIEW") & (group_frame["error_indicator"] == 1), "error_indicator"].sum())
        accept_errors = int(group_frame.loc[group_frame["action"].eq("ACCEPT") & (group_frame["error_indicator"] == 1), "error_indicator"].sum())

        error_rate = float(group_frame["error_indicator"].mean()) if n_samples else np.nan
        reject_rate = float(reject_count / n_samples) if n_samples else np.nan
        review_rate = float(review_count / n_samples) if n_samples else np.nan
        accept_rate = float(accept_count / n_samples) if n_samples else np.nan
        reject_error_capture = float(reject_errors / total_errors) if total_errors > 0 else np.nan
        review_error_capture = float(review_errors / total_errors) if total_errors > 0 else np.nan
        accept_error_capture = float(accept_errors / total_errors) if total_errors > 0 else np.nan
        accept_error_rate = float(group_frame.loc[group_frame["action"].eq("ACCEPT"), "error_indicator"].mean()) if accept_count > 0 else np.nan

        lower_err, upper_err = _binomial_interval(error_rate, n_samples)
        lower_acc, upper_acc = _binomial_interval(accept_rate, n_samples)

        rows.append(
            {
                "partition": partition_name if partition_name is not None else (analysis.get("partition", pd.Series([None] * len(analysis))).iloc[0] if "partition" in analysis.columns else "combined"),
                "protected_attribute": protected_attribute,
                "group": str(group_name),
                "n_samples": n_samples,
                "error_rate": error_rate,
                "reject_rate": reject_rate,
                "review_rate": review_rate,
                "accept_rate": accept_rate,
                "reject_error_capture": reject_error_capture,
                "review_error_capture": review_error_capture,
                "accept_error_capture": accept_error_capture,
                "accept_error_rate": accept_error_rate,
                "small_group": bool(n_samples < small_group_threshold),
                "n_errors": total_group_errors,
                "ci_error_rate_lower": lower_err,
                "ci_error_rate_upper": upper_err,
                "ci_accept_rate_lower": lower_acc,
                "ci_accept_rate_upper": upper_acc,
            }
        )

    table = pd.DataFrame(rows)
    if "partition" not in table.columns:
        table["partition"] = "combined"
    return table


def compute_lfd_error_association(
    frame: pd.DataFrame,
    *,
    lfd_column: str = "lfd_aggregated",
    error_column: str = "error_indicator",
) -> dict[str, Any]:
    """Summarize valid LFD coverage and its descriptive association with classification errors."""
    if lfd_column not in frame.columns:
        raise ValueError(f"LFD column '{lfd_column}' is missing from the evaluation frame.")
    if error_column not in frame.columns:
        raise ValueError(f"Error indicator column '{error_column}' is missing from the evaluation frame.")

    valid_mask = frame[lfd_column].notna()
    valid_rows = int(valid_mask.sum())
    missing_rows = int((~valid_mask).sum())
    total_rows = int(len(frame))
    valid_coverage = float(valid_rows / total_rows) if total_rows else 0.0
    missing_fraction = float(missing_rows / total_rows) if total_rows else 0.0

    summary: dict[str, Any] = {
        "lfd_column": lfd_column,
        "error_column": error_column,
        "valid_lfd_coverage": valid_coverage,
        "missing_lfd_fraction": missing_fraction,
        "valid_rows": valid_rows,
        "missing_rows": missing_rows,
        "total_rows": total_rows,
        "lfd_error_correlation": np.nan,
        "error_rate_high_lfd": np.nan,
        "error_rate_low_lfd": np.nan,
        "error_rate_gap_high_low": np.nan,
        "lfd_median": np.nan,
        "diagnostic_note": "Association is descriptive only and does not imply causation or fairness guarantees.",
    }

    if valid_rows > 1:
        valid_lfd = pd.to_numeric(frame.loc[valid_mask, lfd_column], errors="coerce")
        valid_errors = pd.to_numeric(frame.loc[valid_mask, error_column], errors="coerce")
        valid_lfd = valid_lfd.dropna()
        valid_errors = valid_errors.loc[valid_lfd.index]
        valid_errors = valid_errors.dropna()
        full_valid = pd.concat({lfd_column: valid_lfd, error_column: valid_errors}, axis=1).dropna()
        if len(full_valid) > 1:
            summary["lfd_error_correlation"] = float(full_valid[lfd_column].corr(full_valid[error_column]))
            median_lfd = float(full_valid[lfd_column].median())
            summary["lfd_median"] = median_lfd
            high_mask = full_valid[lfd_column] >= median_lfd
            low_mask = full_valid[lfd_column] < median_lfd
            if high_mask.any() and low_mask.any():
                summary["error_rate_high_lfd"] = float(full_valid.loc[high_mask, error_column].mean())
                summary["error_rate_low_lfd"] = float(full_valid.loc[low_mask, error_column].mean())
                summary["error_rate_gap_high_low"] = float(summary["error_rate_high_lfd"] - summary["error_rate_low_lfd"])
    return summary


def _summarize_group_gap(table: pd.DataFrame, metric_name: str) -> dict[str, float | None]:
    """Summarize the max absolute gap across eligible groups for a metric."""
    if table.empty or metric_name not in table.columns:
        return {"max_abs_gap": None, "n_eligible_groups": 0}
    eligible = table.loc[table["n_samples"] >= SMALL_GROUP_THRESHOLD].copy()
    if eligible.empty or eligible[metric_name].notna().sum() < 2:
        return {"max_abs_gap": None, "n_eligible_groups": int(len(eligible))}
    low = eligible[metric_name].min()
    high = eligible[metric_name].max()
    return {"max_abs_gap": float(high - low), "n_eligible_groups": int(len(eligible))}


def _build_subgroup_figures(summary_table: pd.DataFrame, *, output_dir: Path) -> None:
    """Create clear subgroup plots for action rates, error rates, and action-specific error rates."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for protected_attribute in ["protected_sex", "protected_race"]:
        subtable = summary_table.loc[summary_table["protected_attribute"] == protected_attribute].copy()
        if subtable.empty:
            continue

        action_plot_path = output_dir / f"{protected_attribute}_action_rates.png"
        error_plot_path = output_dir / f"{protected_attribute}_error_rates.png"
        by_action_plot_path = output_dir / f"{protected_attribute}_error_rates_by_action.png"

        partitions = sorted(subtable["partition"].dropna().unique().tolist())
        for partition_name in partitions:
            partition_df = subtable.loc[subtable["partition"] == partition_name].copy()
            partition_df = partition_df.sort_values("group")
            groups = partition_df["group"].tolist()
            x = np.arange(len(groups))
            if len(groups) == 0:
                continue

            rate_cols = ["reject_rate", "review_rate", "accept_rate"]
            fig, ax = plt.subplots(figsize=(9, 5))
            widths = 0.24
            for idx, col in enumerate(rate_cols):
                values = partition_df[col].to_numpy(dtype=float)
                ci_lower = [
                    _binomial_interval(v, int(partition_df.iloc[i]["n_samples"]))[0] if np.isfinite(v) and int(partition_df.iloc[i]["n_samples"]) > 0 else np.nan
                    for i, v in enumerate(values)
                ]
                ci_upper = [
                    _binomial_interval(v, int(partition_df.iloc[i]["n_samples"]))[1] if np.isfinite(v) and int(partition_df.iloc[i]["n_samples"]) > 0 else np.nan
                    for i, v in enumerate(values)
                ]
                lower_err = np.array([max(0.0, v - l) if np.isfinite(v) and np.isfinite(l) else 0.0 for v, l in zip(values, ci_lower)])
                upper_err = np.array([max(0.0, u - v) if np.isfinite(v) and np.isfinite(u) else 0.0 for v, u in zip(values, ci_upper)])
                ax.bar(
                    x + (idx - 1) * widths,
                    values,
                    width=widths,
                    label={"reject_rate": "REJECT", "review_rate": "REVIEW", "accept_rate": "ACCEPT"}[col],
                    yerr=np.vstack([lower_err, upper_err]),
                    capsize=3,
                    alpha=0.85,
                )
            ax.set_xticks(x)
            ax.set_xticklabels(groups, rotation=35, ha="right")
            ax.set_ylabel("Rate")
            ax.set_title(f"{partition_name} subgroup action rates by {protected_attribute.replace('protected_', '')}")
            ax.legend()
            for idx, value in enumerate(partition_df["small_group"].tolist()):
                if value:
                    ax.annotate("small", (x[idx], 0.0), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8, color="dimgray")
            fig.tight_layout()
            fig.savefig(action_plot_path)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(9, 5))
            values = partition_df["error_rate"].to_numpy(dtype=float)
            ci_lower = [
                _binomial_interval(v, int(partition_df.iloc[i]["n_samples"]))[0] if np.isfinite(v) and int(partition_df.iloc[i]["n_samples"]) > 0 else np.nan
                for i, v in enumerate(values)
            ]
            ci_upper = [
                _binomial_interval(v, int(partition_df.iloc[i]["n_samples"]))[1] if np.isfinite(v) and int(partition_df.iloc[i]["n_samples"]) > 0 else np.nan
                for i, v in enumerate(values)
            ]
            lower_err = np.array([max(0.0, v - l) if np.isfinite(v) and np.isfinite(l) else 0.0 for v, l in zip(values, ci_lower)])
            upper_err = np.array([max(0.0, u - v) if np.isfinite(v) and np.isfinite(u) else 0.0 for v, u in zip(values, ci_upper)])
            ax.bar(x, values, yerr=np.vstack([lower_err, upper_err]), capsize=3, color="tab:orange")
            ax.set_xticks(x)
            ax.set_xticklabels(groups, rotation=35, ha="right")
            ax.set_ylabel("Error rate")
            ax.set_title(f"{partition_name} subgroup error rate by {protected_attribute.replace('protected_', '')}")
            for idx, value in enumerate(partition_df["small_group"].tolist()):
                if value:
                    ax.annotate("small", (x[idx], 0.0), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8, color="dimgray")
            fig.tight_layout()
            fig.savefig(error_plot_path)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(9, 5))
            action_error_cols = ["reject_error_capture", "review_error_capture", "accept_error_capture"]
            action_labels = ["REJECT", "REVIEW", "ACCEPT"]
            for idx, col in enumerate(action_error_cols):
                values = partition_df[col].to_numpy(dtype=float)
                ax.bar(x + (idx - 1) * widths, values, width=widths, label=action_labels[idx], alpha=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(groups, rotation=35, ha="right")
            ax.set_ylabel("Errors captured")
            ax.set_title(f"{partition_name} error capture by action for {protected_attribute.replace('protected_', '')}")
            ax.legend()
            fig.tight_layout()
            fig.savefig(by_action_plot_path)
            plt.close(fig)



def _build_subgroup_report(
    summary_table: pd.DataFrame,
    lfd_summary: dict[str, Any],
    *,
    output_dir: Path,
) -> str:
    """Create a concise markdown report summarizing the subgroup findings and caveats."""
    report_lines: list[str] = []
    report_lines.append("# BATC Lab Stage 5B subgroup diagnostics")
    report_lines.append("")
    report_lines.append("This report summarizes subgroup-level review behavior using the verified prediction and trust artifacts. It is descriptive only and does not imply that a group is unfairly treated or that any observed association is causal.")
    report_lines.append("")
    report_lines.append("- Small groups are flagged when n < 30 and should be interpreted cautiously.")
    report_lines.append("- Metrics are undefined when a denominator is zero or when protected attributes are missing.")
    report_lines.append("- Test-set findings are exploratory because the holdout set has already been inspected.")
    report_lines.append("")

    report_lines.append("## LFD and classification-error association")
    report_lines.append(f"- Valid LFD coverage: {lfd_summary['valid_lfd_coverage']:.3f} ({lfd_summary['valid_rows']} / {lfd_summary['total_rows']})")
    report_lines.append(f"- Missing LFD fraction: {lfd_summary['missing_lfd_fraction']:.3f}")
    if np.isfinite(lfd_summary["lfd_error_correlation"]):
        report_lines.append(f"- Correlation between LFD and classification errors: {lfd_summary['lfd_error_correlation']:.3f}")
    else:
        report_lines.append("- Correlation between LFD and classification errors: undefined due to insufficient valid LFD data.")
    if np.isfinite(lfd_summary["error_rate_gap_high_low"]):
        report_lines.append(f"- Mean error-rate gap between higher-LFD and lower-LFD rows: {lfd_summary['error_rate_gap_high_low']:.3f} absolute points")
    else:
        report_lines.append("- Mean error-rate gap between higher-LFD and lower-LFD rows: undefined because valid LFD coverage is too sparse or non-informative.")
    report_lines.append("")

    for protected_attribute in ["protected_sex", "protected_race"]:
        subtable = summary_table.loc[summary_table["protected_attribute"] == protected_attribute].copy()
        if subtable.empty:
            continue
        report_lines.append(f"## {protected_attribute.replace('protected_', '').title()} subgroup diagnostics")
        for partition_name in sorted(subtable["partition"].dropna().unique().tolist()):
            partition_df = subtable.loc[subtable["partition"] == partition_name].copy().sort_values("group")
            report_lines.append(f"### {partition_name}")
            selection = partition_df[["group", "n_samples", "error_rate", "reject_rate", "review_rate", "accept_rate", "accept_error_rate", "small_group"]].copy()
            selection.columns = ["group", "n_samples", "error_rate", "reject_rate", "review_rate", "accept_rate", "accept_error_rate", "small_group"]
            try:
                table = selection.to_markdown(index=False)
            except Exception:
                table = selection.to_csv(index=False)
            report_lines.append(table)
            report_lines.append("")

        max_gap = _summarize_group_gap(subtable, "error_rate")
        if max_gap["max_abs_gap"] is not None:
            report_lines.append(f"- Max absolute error-rate gap across groups with n >= {SMALL_GROUP_THRESHOLD}: {max_gap['max_abs_gap']:.3f} absolute points.")
        else:
            report_lines.append(f"- Max absolute error-rate gap across groups with n >= {SMALL_GROUP_THRESHOLD}: undefined because there are too few eligible groups.")
        report_lines.append("")

    report_lines.append("## Limitations")
    report_lines.append("- These subgroup comparisons are purely diagnostic. They do not establish causation or fairness guarantees.")
    report_lines.append("- Confidence intervals are approximate binomial intervals and should be interpreted alongside small-group warnings.")
    report_lines.append("- Missing LFD values are excluded from the association analysis; this affects the representativeness of the descriptive pattern.")
    report_lines.append("")
    return "\n".join(report_lines)


def write_subgroup_outputs(
    predictions: pd.DataFrame | str | Path,
    trust: pd.DataFrame | str | Path,
    *,
    output_dir: str | Path = "outputs/impact",
) -> dict[str, Any]:
    """Compute subgroup diagnostics, save the CSV tables, plots, and brief markdown report."""
    if isinstance(predictions, (str, Path)):
        predictions = pd.read_csv(predictions)
    if isinstance(trust, (str, Path)):
        trust = pd.read_csv(trust)

    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    aligned = validate_row_alignment(predictions, trust)
    if "target" not in aligned.columns and "target_x" in aligned.columns:
        aligned["target"] = aligned["target_x"]
    if "target" not in aligned.columns and "target_y" in aligned.columns:
        aligned["target"] = aligned["target_y"]
    if "predicted_class" not in aligned.columns and "predicted_class_x" in aligned.columns:
        aligned["predicted_class"] = aligned["predicted_class_x"]
    if "predicted_class" not in aligned.columns and "predicted_class_y" in aligned.columns:
        aligned["predicted_class"] = aligned["predicted_class_y"]

    analysis = aligned.copy()
    analysis = _safely_derive_predicted_class(analysis)
    analysis = _safely_derive_action(analysis)
    if "error_indicator" not in analysis.columns:
        analysis["error_indicator"] = (
            pd.to_numeric(analysis["target"], errors="coerce") != pd.to_numeric(analysis["predicted_class"], errors="coerce")
        ).astype(int)
    if "confidence" not in analysis.columns and "ensemble_probability" in analysis.columns:
        analysis["confidence"] = np.maximum(
            pd.to_numeric(analysis["ensemble_probability"], errors="coerce"),
            1.0 - pd.to_numeric(analysis["ensemble_probability"], errors="coerce"),
        )
    if "normalized_uncertainty" not in analysis.columns and "raw_uncertainty" in analysis.columns:
        analysis["normalized_uncertainty"] = np.clip(
            pd.to_numeric(analysis["raw_uncertainty"], errors="coerce") / 0.25,
            0.0,
            1.0,
        )

    summary_rows: list[pd.DataFrame] = []
    for protected_attribute in ("protected_sex", "protected_race"):
        if protected_attribute not in analysis.columns:
            continue
        if "partition" in analysis.columns:
            for partition_name in sorted(analysis["partition"].dropna().unique().tolist()):
                stats = compute_subgroup_metrics(
                    analysis.loc[analysis["partition"].eq(partition_name)].copy(),
                    protected_attribute,
                )
                if not stats.empty:
                    summary_rows.append(stats)
        else:
            stats = compute_subgroup_metrics(analysis, protected_attribute)
            if not stats.empty:
                summary_rows.append(stats)
    if not summary_rows:
        raise ValueError("No subgroup diagnostics could be computed because no protected attributes are available.")

    summary_table = pd.concat(summary_rows, ignore_index=True)
    summary_table["partition"] = summary_table["partition"].fillna("combined")
    if "partition" not in summary_table.columns or summary_table["partition"].eq("combined").all():
        summary_table["partition"] = analysis["partition"].iloc[0] if "partition" in analysis.columns else "combined"

    summary_table = summary_table.sort_values(["partition", "protected_attribute", "group"]).reset_index(drop=True)
    csv_path = output_dir / "subgroup_diagnostics.csv"
    summary_table.to_csv(csv_path, index=False)

    lfd_association = compute_lfd_error_association(analysis)
    _build_subgroup_figures(summary_table, output_dir=figures_dir)
    report_path = output_dir / "SUBGROUP_REPORT.md"
    report_path.write_text(_build_subgroup_report(summary_table, lfd_association, output_dir=output_dir), encoding="utf-8")

    return {
        "csv": str(csv_path),
        "report": str(report_path),
        "figures_dir": str(figures_dir),
        "n_group_rows": int(len(summary_table)),
        "valid_lfd_coverage": float(lfd_association["valid_lfd_coverage"]),
        "missing_lfd_fraction": float(lfd_association["missing_lfd_fraction"]),
    }


def _require_unique_identifiers(frame: pd.DataFrame, *, id_columns: tuple[str, ...] = ID_COLUMNS) -> None:
    """Validate that row identifiers are unique and present in the frame."""
    missing = [column for column in id_columns if column not in frame.columns]
    if missing:
        raise KeyError(f"Missing required identifier columns: {missing}")
    if frame.empty:
        raise ValueError("Frame cannot be empty for impact evaluation.")
    duplicates = frame.duplicated(subset=list(id_columns), keep=False)
    if duplicates.any():
        raise ValueError(f"Duplicate identifiers detected in {id_columns}: {frame.loc[duplicates, list(id_columns)].head().to_dict(orient='records')}")


def validate_row_alignment(
    predictions: pd.DataFrame,
    trust: pd.DataFrame,
    *,
    id_columns: tuple[str, ...] = ID_COLUMNS,
) -> pd.DataFrame:
    """Merge prediction and trust artifacts on stable identifiers after verifying alignment."""
    _require_unique_identifiers(predictions, id_columns=id_columns)
    _require_unique_identifiers(trust, id_columns=id_columns)

    left = predictions[list(id_columns)].copy()
    right = trust[list(id_columns)].copy()
    merged = left.merge(right, on=list(id_columns), how="outer", indicator=True)
    if not merged["_merge"].eq("both").all():
        mismatched = merged.loc[merged["_merge"] != "both", list(id_columns)]
        raise ValueError(f"Row alignment mismatch between prediction and trust artifacts: {mismatched.head().to_dict(orient='records')}")

    inner = predictions.merge(trust, on=list(id_columns), how="inner", validate="one_to_one")
    for column_name in sorted(set(predictions.columns) & set(trust.columns) - set(id_columns)):
        x_name = f"{column_name}_x"
        y_name = f"{column_name}_y"
        if x_name in inner.columns and y_name in inner.columns:
            inner[column_name] = inner[x_name].combine_first(inner[y_name])
            inner = inner.drop(columns=[x_name, y_name], errors="ignore")
        elif x_name in inner.columns:
            inner = inner.rename(columns={x_name: column_name})
        elif y_name in inner.columns:
            inner = inner.rename(columns={y_name: column_name})
    return inner


def _priority_score_confidence(confidence: pd.Series) -> np.ndarray:
    values = pd.to_numeric(confidence, errors="coerce").to_numpy(dtype=float)
    return 1.0 - values


def _priority_score_uncertainty(uncertainty: pd.Series) -> np.ndarray:
    values = pd.to_numeric(uncertainty, errors="coerce").to_numpy(dtype=float)
    maximum = 0.25
    if maximum <= 0.0:
        raise ValueError("Uncertainty maximum must be positive.")
    return np.clip(values / maximum, 0.0, 1.0)


def _priority_score_batc(cts: pd.Series) -> np.ndarray:
    values = pd.to_numeric(cts, errors="coerce").to_numpy(dtype=float)
    return 1.0 - values


def _priority_score_lfd(lfd: pd.Series) -> np.ndarray:
    values = pd.to_numeric(lfd, errors="coerce").to_numpy(dtype=float)
    return np.clip(values, 0.0, 1.0)


def _priority_score_dual_objective(
    confidence: pd.Series,
    lfd: pd.Series,
    *,
    error_weight: float = DUAL_OBJECTIVE_WEIGHTS["error_risk"],
    lfd_weight: float = DUAL_OBJECTIVE_WEIGHTS["lfd_risk"],
) -> np.ndarray:
    if not np.isclose(error_weight + lfd_weight, 1.0):
        raise ValueError("Dual-objective weights must sum to 1.0.")
    confidence_values = pd.to_numeric(confidence, errors="coerce").to_numpy(dtype=float)
    lfd_values = pd.to_numeric(lfd, errors="coerce").to_numpy(dtype=float)
    error_score = 1.0 - np.clip(confidence_values, 0.0, 1.0)
    lfd_score = np.clip(lfd_values, 0.0, 1.0)
    result = np.full(confidence_values.shape[0], np.nan, dtype=float)
    valid = np.isfinite(error_score) & np.isfinite(lfd_score)
    result[valid] = error_weight * error_score[valid] + lfd_weight * lfd_score[valid]
    return result


def build_risk_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a comparison frame with risk scores for confidence, uncertainty, LFD, BATC, and dual objectives."""
    required = {"partition", "row_index", "target", "predicted_class"}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"Missing required columns for risk comparison: {sorted(missing)}")

    result = frame.copy()
    if "confidence" in result.columns:
        result["confidence_only_risk"] = _priority_score_confidence(result["confidence"])
    else:
        result["confidence_only_risk"] = np.nan
    if "normalized_uncertainty" in result.columns:
        result["uncertainty_only_risk"] = _priority_score_uncertainty(result["normalized_uncertainty"])
    else:
        result["uncertainty_only_risk"] = np.nan
    if "lfd_aggregated" in result.columns:
        result["lfd_only_risk"] = _priority_score_lfd(result["lfd_aggregated"])
    else:
        result["lfd_only_risk"] = np.nan
    if "cts" in result.columns:
        result["batc_risk"] = _priority_score_batc(result["cts"])
    else:
        result["batc_risk"] = np.nan
    if "confidence" in result.columns and "lfd_aggregated" in result.columns:
        result["dual_objective_risk"] = _priority_score_dual_objective(
            result["confidence"],
            result["lfd_aggregated"],
        )
    else:
        result["dual_objective_risk"] = np.nan
    result["error_indicator"] = (result["predicted_class"] != result["target"]).astype(int)
    return result


def select_review_indices(scores: np.ndarray, *, budget_fraction: float) -> np.ndarray:
    """Select the highest-priority indices for a fixed review budget."""
    score_array = np.asarray(scores, dtype=float)
    if score_array.ndim != 1:
        raise ValueError("scores must be a one-dimensional array.")
    if score_array.size == 0:
        raise ValueError("scores cannot be empty.")
    if not 0.0 < budget_fraction < 1.0:
        raise ValueError("budget_fraction must lie in the open interval (0, 1).")

    n_to_review = review_budget_count(score_array.size, budget_fraction)
    order = np.lexsort((np.arange(score_array.size), -score_array))
    return order[:n_to_review]


def budget_metrics(
    error_indicator: np.ndarray,
    scores: np.ndarray,
    *,
    budget_fraction: float,
) -> dict[str, float | int]:
    """Compute fixed-budget review metrics for a binary error indicator and ranking score."""
    errors = np.asarray(error_indicator, dtype=int)
    scores_array = np.asarray(scores, dtype=float)
    if errors.shape != scores_array.shape:
        raise ValueError("error_indicator and scores must have the same shape.")
    if errors.size == 0:
        raise ValueError("error_indicator and scores cannot be empty.")
    if not np.isin(errors, [0, 1]).all():
        raise ValueError("error_indicator must contain only binary values 0 and 1.")

    n_total = int(errors.size)
    n_to_review = review_budget_count(n_total, budget_fraction)
    selected = select_review_indices(scores_array, budget_fraction=budget_fraction)
    selected = np.asarray(selected, dtype=int)
    selected = selected[:n_to_review]
    selected_error_count = int(np.sum(errors[selected]))
    total_error_count = int(np.sum(errors))
    selected_fraction = n_to_review / n_total
    overall_error_prevalence = float(np.mean(errors)) if errors.size else np.nan

    error_capture_rate = (
        selected_error_count / total_error_count if total_error_count > 0 else np.nan
    )
    review_precision = (
        selected_error_count / n_to_review if n_to_review > 0 else np.nan
    )
    random_reference = overall_error_prevalence
    lift_over_random = (
        review_precision / random_reference if (random_reference is not None and random_reference > 0.0) else np.nan
    )

    return {
        "budget_fraction": float(budget_fraction),
        "n_selected": int(n_to_review),
        "selected_fraction": float(selected_fraction),
        "error_capture_rate": float(error_capture_rate) if not np.isnan(error_capture_rate) else np.nan,
        "review_precision": float(review_precision) if not np.isnan(review_precision) else np.nan,
        "lift_over_random": float(lift_over_random) if not np.isnan(lift_over_random) else np.nan,
        "overall_error_prevalence": float(overall_error_prevalence),
        "random_reference_error_rate": float(random_reference),
        "selected_error_count": selected_error_count,
        "total_error_count": total_error_count,
    }


def error_priority_metrics(error_indicator: np.ndarray, scores: np.ndarray) -> dict[str, float | None]:
    """Compute AUROC and average precision for a binary error indicator and risk score."""
    errors = np.asarray(error_indicator, dtype=int)
    score_array = np.asarray(scores, dtype=float)
    if errors.shape != score_array.shape:
        raise ValueError("error_indicator and scores must have the same shape.")
    if errors.size == 0:
        raise ValueError("error_indicator and scores cannot be empty.")
    if not np.isin(errors, [0, 1]).all():
        raise ValueError("error_indicator must contain only binary values 0 and 1.")

    if np.unique(errors).size < 2:
        auroc = np.nan
        ap = np.nan
    else:
        auroc = float(roc_auc_score(errors, score_array))
        ap = float(average_precision_score(errors, score_array))

    return {
        "auroc": float(auroc) if not np.isnan(auroc) else None,
        "average_precision": float(ap) if not np.isnan(ap) else None,
    }


def evaluate_method_comparison(
    predictions: pd.DataFrame,
    trust: pd.DataFrame,
    *,
    budgets: tuple[float, ...] = DEFAULT_BUDGETS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate all risk methods on the aligned prediction/trust artifacts."""
    predictions_frame = predictions.copy()
    trust_frame = trust.copy()

    if "predicted_class" not in predictions_frame.columns and "ensemble_probability" in predictions_frame.columns:
        predictions_frame["predicted_class"] = (
            pd.to_numeric(predictions_frame["ensemble_probability"], errors="coerce") >= 0.5
        ).astype(int)
    if "predicted_class" not in trust_frame.columns and "ensemble_probability" in trust_frame.columns:
        trust_frame["predicted_class"] = (
            pd.to_numeric(trust_frame["ensemble_probability"], errors="coerce") >= 0.5
        ).astype(int)
    if "confidence" not in trust_frame.columns and "ensemble_probability" in trust_frame.columns:
        trust_frame["confidence"] = np.maximum(
            pd.to_numeric(trust_frame["ensemble_probability"], errors="coerce"),
            1.0 - pd.to_numeric(trust_frame["ensemble_probability"], errors="coerce"),
        )
    if "normalized_uncertainty" not in trust_frame.columns and "raw_uncertainty" in trust_frame.columns:
        trust_frame["normalized_uncertainty"] = np.clip(
            pd.to_numeric(trust_frame["raw_uncertainty"], errors="coerce") / 0.25,
            0.0,
            1.0,
        )

    aligned = validate_row_alignment(predictions_frame, trust_frame)
    if "target" not in aligned.columns:
        if "target" in predictions_frame.columns:
            aligned["target"] = predictions_frame["target"].values
        elif "target" in trust_frame.columns:
            aligned["target"] = trust_frame["target"].values

    if "predicted_class" not in aligned.columns:
        if "predicted_class" in predictions_frame.columns:
            aligned["predicted_class"] = predictions_frame["predicted_class"].values
        elif "predicted_class" in trust_frame.columns:
            aligned["predicted_class"] = trust_frame["predicted_class"].values
        elif "ensemble_probability" in predictions_frame.columns:
            aligned["predicted_class"] = (
                pd.to_numeric(predictions_frame["ensemble_probability"], errors="coerce") >= 0.5
            ).astype(int).to_numpy()
        elif "ensemble_probability" in trust_frame.columns:
            aligned["predicted_class"] = (
                pd.to_numeric(trust_frame["ensemble_probability"], errors="coerce") >= 0.5
            ).astype(int).to_numpy()

    merged = aligned[["partition", "row_index", "target", "predicted_class", "confidence", "normalized_uncertainty", "cts"]].copy()
    merged = merged.sort_values(["partition", "row_index"]).reset_index(drop=True)

    complete_case = (
        merged["confidence"].notna()
        & merged["normalized_uncertainty"].notna()
        & merged["cts"].notna()
    )
    complete = merged.loc[complete_case].copy().reset_index(drop=True)
    missing_cts = int((merged["cts"].isna()).sum())
    missing_cts_rows = int((merged["cts"].isna()).sum())
    full_case_total = int(len(merged))

    summary_rows: list[dict[str, Any]] = []
    method_scores: dict[str, np.ndarray] = {
        "confidence_only": _priority_score_confidence(complete["confidence"]),
        "uncertainty_only": _priority_score_uncertainty(complete["normalized_uncertainty"]),
        "batc": _priority_score_batc(complete["cts"]),
    }

    for method_name, scores in method_scores.items():
        errors = (complete["predicted_class"].to_numpy(dtype=int) != complete["target"].to_numpy(dtype=int)).astype(int)
        metrics = error_priority_metrics(errors, scores)
        summary_rows.append(
            {
                "method": method_name,
                "split": "combined",
                "n_rows": int(len(complete)),
                "n_missing_cts": missing_cts_rows,
                "error_prevalence": float(np.mean(errors)) if errors.size else np.nan,
                **metrics,
            }
        )

    budget_records: list[dict[str, Any]] = []
    for method_name, scores in method_scores.items():
        errors = (complete["predicted_class"].to_numpy(dtype=int) != complete["target"].to_numpy(dtype=int)).astype(int)
        for budget in budgets:
            metrics = budget_metrics(errors, scores, budget_fraction=budget)
            budget_records.append(
                {
                    "method": method_name,
                    "split": "combined",
                    "budget_fraction": float(budget),
                    "n_rows": int(len(complete)),
                    "n_missing_cts": missing_cts_rows,
                    "n_selected": int(metrics["n_selected"]),
                    "selected_fraction": float(metrics["selected_fraction"]),
                    "error_capture_rate": float(metrics["error_capture_rate"]),
                    "review_precision": float(metrics["review_precision"]),
                    "lift_over_random": float(metrics["lift_over_random"]),
                    "overall_error_prevalence": float(metrics["overall_error_prevalence"]),
                    "random_reference_error_rate": float(metrics["random_reference_error_rate"]),
                    "auroc": None,
                    "average_precision": None,
                }
            )

    budget_frame = pd.DataFrame(budget_records)
    for method_name in method_scores:
        method_frame = budget_frame.loc[budget_frame["method"] == method_name].copy()
        for _, row in method_frame.iterrows():
            method_errors = (complete["predicted_class"].to_numpy(dtype=int) != complete["target"].to_numpy(dtype=int)).astype(int)
            method_scores_array = method_scores[method_name]
            pr = error_priority_metrics(method_errors, method_scores_array)
            row_index = budget_frame.index[(budget_frame["method"] == method_name) & (budget_frame["budget_fraction"] == row["budget_fraction"])][0]
            budget_frame.at[row_index, "auroc"] = pr["auroc"]
            budget_frame.at[row_index, "average_precision"] = pr["average_precision"]

    full_case_summary = {
        "n_total_rows": full_case_total,
        "n_complete_case_rows": int(len(complete)),
        "n_missing_cts": missing_cts,
        "missing_cts_fraction": float(missing_cts / full_case_total) if full_case_total else 0.0,
        "methods": {
            method_name: {
                "n_rows_scored": int(len(complete)),
                "score_column": method_name,
            }
            for method_name in method_scores
        },
    }

    summary = {
        "n_total_rows": full_case_total,
        "n_complete_case_rows": int(len(complete)),
        "n_missing_cts": missing_cts,
        "missing_cts_fraction": float(missing_cts / full_case_total) if full_case_total else 0.0,
        "budgets": [float(b) for b in budgets],
        "methods": {
            method_name: {
                "auroc": float(summary_rows[idx]["auroc"]) if summary_rows[idx].get("auroc") is not None else None,
                "average_precision": float(summary_rows[idx]["average_precision"]) if summary_rows[idx].get("average_precision") is not None else None,
            }
            for idx, method_name in enumerate(method_scores)
        },
        "full_case_summary": full_case_summary,
    }

    return budget_frame, summary


def evaluate_redesign_comparison(
    predictions: pd.DataFrame,
    trust: pd.DataFrame,
    * ,
    budgets: tuple[float, ...] = DEFAULT_BUDGETS,
    error_weight: float = DUAL_OBJECTIVE_WEIGHTS["error_risk"],
    lfd_weight: float = DUAL_OBJECTIVE_WEIGHTS["lfd_risk"],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compare alternative review-prioritization strategies on the same valid rows."""
    predictions_frame = predictions.copy()
    trust_frame = trust.copy()

    if "predicted_class" not in predictions_frame.columns and "ensemble_probability" in predictions_frame.columns:
        predictions_frame["predicted_class"] = (
            pd.to_numeric(predictions_frame["ensemble_probability"], errors="coerce") >= 0.5
        ).astype(int)
    if "predicted_class" not in trust_frame.columns and "ensemble_probability" in trust_frame.columns:
        trust_frame["predicted_class"] = (
            pd.to_numeric(trust_frame["ensemble_probability"], errors="coerce") >= 0.5
        ).astype(int)
    if "confidence" not in trust_frame.columns and "ensemble_probability" in trust_frame.columns:
        trust_frame["confidence"] = np.maximum(
            pd.to_numeric(trust_frame["ensemble_probability"], errors="coerce"),
            1.0 - pd.to_numeric(trust_frame["ensemble_probability"], errors="coerce"),
        )
    if "normalized_uncertainty" not in trust_frame.columns and "raw_uncertainty" in trust_frame.columns:
        trust_frame["normalized_uncertainty"] = np.clip(
            pd.to_numeric(trust_frame["raw_uncertainty"], errors="coerce") / 0.25,
            0.0,
            1.0,
        )

    aligned = validate_row_alignment(predictions_frame, trust_frame)
    for column_name in ("target", "predicted_class", "confidence", "normalized_uncertainty", "cts", "lfd_aggregated"):
        if column_name not in aligned.columns:
            source = predictions_frame if column_name in predictions_frame.columns else trust_frame
            if column_name in source.columns:
                aligned[column_name] = source[column_name].values

    score_columns = ["confidence", "normalized_uncertainty", "cts", "lfd_aggregated"]
    valid_mask = aligned[score_columns].notna().all(axis=1)
    valid_frame = aligned.loc[valid_mask].copy().reset_index(drop=True)
    if valid_frame.empty:
        raise ValueError("No valid rows remain for the redesign comparison; all rows are missing required scores.")

    risk_frame = build_risk_frame(valid_frame)
    risk_frame["dual_objective_risk"] = _priority_score_dual_objective(
        risk_frame["confidence"],
        risk_frame["lfd_aggregated"],
        error_weight=error_weight,
        lfd_weight=lfd_weight,
    )

    method_scores: dict[str, np.ndarray] = {
        "confidence_only": _priority_score_confidence(risk_frame["confidence"]),
        "uncertainty_only": _priority_score_uncertainty(risk_frame["normalized_uncertainty"]),
        "lfd_only": _priority_score_lfd(risk_frame["lfd_aggregated"]),
        "batc": _priority_score_batc(risk_frame["cts"]),
        "dual_objective": risk_frame["dual_objective_risk"].to_numpy(dtype=float),
    }

    error_indicator = (risk_frame["predicted_class"].to_numpy(dtype=int) != risk_frame["target"].to_numpy(dtype=int)).astype(int)
    budget_records: list[dict[str, Any]] = []
    for method_name, scores in method_scores.items():
        selected_indices = None
        for budget in budgets:
            selected_indices = select_review_indices(scores, budget_fraction=budget)
            metrics = budget_metrics(error_indicator, scores, budget_fraction=budget)
            selected_values = risk_frame.iloc[selected_indices]
            selected_lfd = pd.to_numeric(selected_values["lfd_aggregated"], errors="coerce")
            threshold = pd.to_numeric(risk_frame["lfd_aggregated"], errors="coerce").median()
            high_lfd_fraction = float((selected_lfd >= threshold).mean()) if not selected_lfd.empty else np.nan
            budget_records.append(
                {
                    "method": method_name,
                    "budget_fraction": float(budget),
                    "n_valid_rows": int(len(risk_frame)),
                    "n_selected": int(metrics["n_selected"]),
                    "selected_fraction": float(metrics["selected_fraction"]),
                    "error_capture_rate": float(metrics["error_capture_rate"]),
                    "review_precision": float(metrics["review_precision"]),
                    "lift_over_random": float(metrics["lift_over_random"]),
                    "overall_error_prevalence": float(metrics["overall_error_prevalence"]),
                    "random_reference_error_rate": float(metrics["random_reference_error_rate"]),
                    "selected_lfd_mean": float(selected_lfd.mean()) if not selected_lfd.empty else np.nan,
                    "selected_lfd_median": float(selected_lfd.median()) if not selected_lfd.empty else np.nan,
                    "selected_high_lfd_fraction": high_lfd_fraction,
                    "overall_high_lfd_fraction": float((pd.to_numeric(risk_frame["lfd_aggregated"], errors="coerce") >= threshold).mean()) if threshold is not None and not pd.isna(threshold) else np.nan,
                    "n_missing_rows": int(len(aligned) - len(risk_frame)),
                    "n_total_rows": int(len(aligned)),
                }
            )

    subgroup_rows: list[dict[str, Any]] = []
    for method_name, scores in method_scores.items():
        for budget in budgets:
            selected_index_set = set(select_review_indices(scores, budget_fraction=budget).tolist())
            selected_frame = risk_frame.iloc[list(selected_index_set)].copy()
            for protected_attribute in ("protected_sex", "protected_race"):
                if protected_attribute not in risk_frame.columns:
                    continue
                for partition_name in sorted(risk_frame["partition"].dropna().unique().tolist()):
                    base_partition = risk_frame.loc[risk_frame["partition"].eq(partition_name)]
                    selected_partition = selected_frame.loc[selected_frame["partition"].eq(partition_name)] if not selected_frame.empty else pd.DataFrame(columns=risk_frame.columns)
                    if base_partition.empty:
                        continue
                    for group_name, group_total in base_partition.groupby(protected_attribute, dropna=False).size().items():
                        selected_count = int(selected_partition.loc[selected_partition[protected_attribute].eq(group_name), protected_attribute].count()) if not selected_partition.empty else 0
                        subgroup_rows.append(
                            {
                                "method": method_name,
                                "budget_fraction": float(budget),
                                "partition": partition_name,
                                "protected_attribute": protected_attribute,
                                "group": str(group_name),
                                "n_total": int(group_total),
                                "n_selected": selected_count,
                                "review_rate": float(selected_count / group_total) if group_total > 0 else np.nan,
                            }
                        )

    budget_frame = pd.DataFrame(budget_records)
    subgroup_frame = pd.DataFrame(subgroup_rows)
    summary = {
        "n_total_rows": int(len(aligned)),
        "n_valid_rows": int(len(risk_frame)),
        "n_missing_rows": int(len(aligned) - len(risk_frame)),
        "budgets": [float(b) for b in budgets],
        "methods": list(method_scores.keys()),
        "weights": {
            "error_risk": float(error_weight),
            "lfd_risk": float(lfd_weight),
            "description": "Dual-objective score = error_weight * (1 - confidence) + lfd_weight * lfd_aggregated, using fixed weights and only valid rows.",
        },
    }
    return budget_frame, subgroup_frame, summary


def write_redesign_outputs(
    predictions: pd.DataFrame | str | Path,
    trust: pd.DataFrame | str | Path,
    *,
    output_dir: str | Path = "outputs/impact",
    budgets: tuple[float, ...] = DEFAULT_BUDGETS,
) -> dict[str, Any]:
    """Write the experimental redesign comparison CSV and a concise markdown summary."""
    if isinstance(predictions, (str, Path)):
        predictions = pd.read_csv(predictions)
    if isinstance(trust, (str, Path)):
        trust = pd.read_csv(trust)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    budget_frame, subgroup_frame, summary = evaluate_redesign_comparison(predictions, trust, budgets=budgets)
    comparison_path = output_dir / "redesign_budget_comparisons.csv"
    subgroup_path = output_dir / "redesign_subgroup_review_rates.csv"
    budget_frame.to_csv(comparison_path, index=False)
    subgroup_frame.to_csv(subgroup_path, index=False)

    if not subgroup_frame.empty:
        subgroup_summary = subgroup_frame.groupby(["method", "budget_fraction", "protected_attribute"], dropna=False)["review_rate"].mean().reset_index()
    else:
        subgroup_summary = pd.DataFrame(columns=["method", "budget_fraction", "protected_attribute", "review_rate"])

    report_lines: list[str] = []
    report_lines.append("# BATC Lab Stage 5C redesign comparison")
    report_lines.append("")
    report_lines.append("This is an experimental comparison of alternative review-prioritization strategies. It is not proof of fairness improvement or a claim that one strategy is superior overall. The test holdout has already been inspected and is treated as exploratory.")
    report_lines.append("")
    report_lines.append(f"- Fixed dual-objective weight: {DUAL_OBJECTIVE_WEIGHTS['error_risk']:.1f} * error risk + {DUAL_OBJECTIVE_WEIGHTS['lfd_risk']:.1f} * LFD risk")
    report_lines.append(f"- Valid rows used for the fair comparison: {summary['n_valid_rows']} / {summary['n_total_rows']}")
    report_lines.append(f"- Rows excluded because of missing valid scores: {summary['n_missing_rows']}")
    report_lines.append("")
    report_lines.append("## Ranking strategies")
    report_lines.append("- Confidence-only: 1 - confidence")
    report_lines.append("- Uncertainty-only: normalized uncertainty")
    report_lines.append("- LFD-only: LFD aggregated score")
    report_lines.append("- Current BATC: 1 - CTS")
    report_lines.append("- Dual-objective: 0.7 * (1 - confidence) + 0.3 * LFD")
    report_lines.append("")
    report_lines.append("## Fixed-budget results")
    metrics_table = budget_frame[["method", "budget_fraction", "n_selected", "selected_fraction", "error_capture_rate", "review_precision", "lift_over_random", "selected_lfd_mean", "selected_high_lfd_fraction"]].copy()
    try:
        markdown = metrics_table.to_markdown(index=False)
    except Exception:
        markdown = metrics_table.to_csv(index=False)
    report_lines.append(markdown)
    report_lines.append("")
    report_lines.append("## Subgroup review-rate summary")
    if subgroup_summary.empty:
        report_lines.append("No protected attributes were available for subgroup review-rate comparison.")
    else:
        try:
            subgroup_markdown = subgroup_summary.to_markdown(index=False)
        except Exception:
            subgroup_markdown = subgroup_summary.to_csv(index=False)
        report_lines.append(subgroup_markdown)
    report_lines.append("")
    report_lines.append("## Limitations")
    report_lines.append("- Uses only valid rows with non-missing confidence, uncertainty, CTS, and LFD values for a fair comparison.")
    report_lines.append("- High-LFD selection is reported as descriptive exposure to potentially biased patterns rather than a fairness guarantee.")
    report_lines.append("- The comparison is exploratory and not a proof that a redesign is better than the original BATC logic.")
    report_lines.append("")

    report_path = output_dir / "REDESIGN_REPORT.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    return {
        "csv": str(comparison_path),
        "subgroup_csv": str(subgroup_path),
        "report": str(report_path),
        "n_valid_rows": int(summary["n_valid_rows"]),
        "n_missing_rows": int(summary["n_missing_rows"]),
        "n_methods": len(summary["methods"]),
    }


def _stable_priority_order(scores: pd.Series, *, partition: pd.Series | None = None, row_index: pd.Series | None = None) -> list[int]:
    """Return deterministic descending order with stable partition and row_index tie breaks."""
    frame = pd.DataFrame({"score": pd.to_numeric(scores, errors="coerce")})
    if partition is None:
        partition = pd.Series(np.arange(len(frame)), index=frame.index)
    if row_index is None:
        row_index = pd.Series(np.arange(len(frame)), index=frame.index)
    frame["partition"] = partition.reset_index(drop=True)
    frame["row_index"] = row_index.reset_index(drop=True)
    frame = frame.sort_values(["score", "partition", "row_index"], ascending=[False, True, True], na_position="last").reset_index(drop=True)
    return frame.index.to_list()


def _eligible_review_frame(predictions: pd.DataFrame, trust: pd.DataFrame) -> pd.DataFrame:
    """Return the fair-comparison row set using valid confidence, uncertainty, CTS, and LFD values."""
    aligned = validate_row_alignment(predictions, trust)
    for column_name in ("target", "predicted_class", "confidence", "normalized_uncertainty", "cts", "lfd_aggregated"):
        if column_name not in aligned.columns:
            source = predictions if column_name in predictions.columns else trust
            if column_name in source.columns:
                aligned[column_name] = source[column_name].values
    score_columns = ["confidence", "normalized_uncertainty", "cts", "lfd_aggregated"]
    valid_mask = aligned[score_columns].notna().all(axis=1)
    valid_frame = aligned.loc[valid_mask].copy().reset_index(drop=True)
    if valid_frame.empty:
        raise ValueError("No valid rows remain for the review-priority comparison because required scores are missing.")
    return valid_frame


def _priority_queue_selection(frame: pd.DataFrame, *, budget_fraction: float) -> list[int]:
    """Select a fixed-budget review set using a 50/50 split between error and fairness priority queues."""
    if len(frame) == 0:
        return []
    total_slots = review_budget_count(len(frame), budget_fraction)
    error_slots = (total_slots + 1) // 2
    fair_slots = total_slots - error_slots

    error_score = pd.to_numeric(frame["confidence"], errors="coerce")
    fair_score = pd.to_numeric(frame["lfd_aggregated"], errors="coerce")
    error_risk = 1.0 - np.clip(error_score.to_numpy(dtype=float), 0.0, 1.0)
    fair_risk = np.clip(fair_score.to_numpy(dtype=float), 0.0, 1.0)
    combined_score = 0.5 * error_risk + 0.5 * fair_risk

    error_order = np.asarray(_stable_priority_order(pd.Series(error_risk, index=frame.index), partition=frame["partition"], row_index=frame["row_index"]))
    fair_order = np.asarray(_stable_priority_order(pd.Series(fair_risk, index=frame.index), partition=frame["partition"], row_index=frame["row_index"]))
    combined_order = np.asarray(_stable_priority_order(pd.Series(combined_score, index=frame.index), partition=frame["partition"], row_index=frame["row_index"]))

    selected = set(error_order[:error_slots].tolist())
    selected |= set(fair_order[:fair_slots].tolist())
    if len(selected) < total_slots:
        for idx in combined_order.tolist():
            if idx not in selected:
                selected.add(idx)
            if len(selected) >= total_slots:
                break
    final = sorted(selected, key=lambda idx: combined_order.tolist().index(idx))
    return final[:total_slots]


def evaluate_dual_queue_strategy(
    predictions: pd.DataFrame,
    trust: pd.DataFrame,
    *,
    budgets: tuple[float, ...] = DEFAULT_BUDGETS,
) -> pd.DataFrame:
    """Evaluate a fixed 50/50 dual-queue review strategy on the same eligible rows as Stage 5C."""
    eligible = _eligible_review_frame(predictions, trust)
    eligible = eligible.sort_values(["partition", "row_index"]).reset_index(drop=True)
    eligible["error_indicator"] = (
        pd.to_numeric(eligible["target"], errors="coerce")
        != pd.to_numeric(eligible["predicted_class"], errors="coerce")
    ).astype(int)
    eligible["error_priority_score"] = 1.0 - np.clip(pd.to_numeric(eligible["confidence"], errors="coerce"), 0.0, 1.0)
    eligible["fairness_priority_score"] = np.clip(pd.to_numeric(eligible["lfd_aggregated"], errors="coerce"), 0.0, 1.0)
    eligible["combined_fill_score"] = 0.5 * eligible["error_priority_score"] + 0.5 * eligible["fairness_priority_score"]

    rows: list[dict[str, Any]] = []
    for budget in budgets:
        selected_indices = _priority_queue_selection(eligible, budget_fraction=budget)
        selected = eligible.iloc[selected_indices].copy()
        selected_error_count = int(selected["error_indicator"].sum())
        total_error_count = int(eligible["error_indicator"].sum())
        n_selected = int(len(selected))
        selected_fraction = float(n_selected / len(eligible))
        error_capture = float(selected_error_count / total_error_count) if total_error_count > 0 else np.nan
        review_precision = float(selected_error_count / n_selected) if n_selected > 0 else np.nan
        random_reference = float(eligible["error_indicator"].mean()) if len(eligible) else np.nan
        lift_over_random = float(review_precision / random_reference) if random_reference and random_reference > 0.0 else np.nan
        mean_lfd = float(pd.to_numeric(selected["lfd_aggregated"], errors="coerce").mean()) if len(selected) else np.nan
        threshold = pd.to_numeric(eligible["lfd_aggregated"], errors="coerce").quantile(0.75)
        high_lfd_fraction = float((pd.to_numeric(selected["lfd_aggregated"], errors="coerce") >= threshold).mean()) if len(selected) else np.nan
        rows.append(
            {
                "method": "dual_queue",
                "budget_fraction": float(budget),
                "n_valid_rows": int(len(eligible)),
                "n_selected": n_selected,
                "selected_fraction": selected_fraction,
                "error_capture_rate": error_capture,
                "review_precision": review_precision,
                "lift_over_random": lift_over_random,
                "mean_lfd_selected": mean_lfd,
                "selected_high_lfd_fraction": high_lfd_fraction,
                "queue_error_slots": int((n_selected + 1) // 2),
                "queue_fair_slots": int(n_selected - ((n_selected + 1) // 2)),
                "n_missing_rows": int(len(validate_row_alignment(predictions, trust)) - len(eligible)),
                "n_total_rows": int(len(validate_row_alignment(predictions, trust))),
                "valid_score_coverage": float(len(eligible) / len(validate_row_alignment(predictions, trust))) if len(validate_row_alignment(predictions, trust)) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def write_diagnostic_audit(
    predictions: pd.DataFrame | str | Path,
    trust: pd.DataFrame | str | Path,
    *,
    output_dir: str | Path = "outputs/impact",
) -> dict[str, Any]:
    """Write a compact audit table describing score coverage, CTS distribution, fuzzy diagnostics, and score-direction sanity checks."""
    if isinstance(predictions, (str, Path)):
        predictions = pd.read_csv(predictions)
    if isinstance(trust, (str, Path)):
        trust = pd.read_csv(trust)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    aligned = validate_row_alignment(predictions, trust)
    if "target" not in aligned.columns:
        if "target" in predictions.columns:
            aligned["target"] = predictions["target"].values
        elif "target" in trust.columns:
            aligned["target"] = trust["target"].values
    if "predicted_class" not in aligned.columns:
        if "predicted_class" in predictions.columns:
            aligned["predicted_class"] = predictions["predicted_class"].values
        elif "predicted_class" in trust.columns:
            aligned["predicted_class"] = trust["predicted_class"].values
    if "confidence" not in aligned.columns and "ensemble_probability" in aligned.columns:
        aligned["confidence"] = np.maximum(
            pd.to_numeric(aligned["ensemble_probability"], errors="coerce"),
            1.0 - pd.to_numeric(aligned["ensemble_probability"], errors="coerce"),
        )

    aligned["error_indicator"] = (
        pd.to_numeric(aligned["target"], errors="coerce")
        != pd.to_numeric(aligned["predicted_class"], errors="coerce")
    ).astype(int)
    audit_rows: list[dict[str, Any]] = []
    score_columns = ["confidence", "normalized_uncertainty", "cts", "lfd_aggregated"]
    for score_name in score_columns:
        values = pd.to_numeric(aligned[score_name], errors="coerce") if score_name in aligned.columns else pd.Series([np.nan] * len(aligned))
        valid_count = int(values.notna().sum())
        audit_rows.append({"metric": f"{score_name}_valid_count", "value": valid_count})
        audit_rows.append({"metric": f"{score_name}_missing_fraction", "value": float((~values.notna()).mean()) if len(values) else np.nan})
        if values.notna().any():
            audit_rows.append({"metric": f"{score_name}_mean", "value": float(values.mean())})
            audit_rows.append({"metric": f"{score_name}_median", "value": float(values.median())})
            audit_rows.append({"metric": f"{score_name}_min", "value": float(values.min())})
            audit_rows.append({"metric": f"{score_name}_max", "value": float(values.max())})

    if "cts" in aligned.columns:
        cts_values = pd.to_numeric(aligned["cts"], errors="coerce")
        if "action" in aligned.columns:
            action_series = aligned["action"].astype(str).str.upper()
        else:
            action_series = pd.Series(cts_to_action(cts_values.to_numpy()), index=aligned.index).astype(str).str.upper()
        action_counts = action_series.value_counts(dropna=False).to_dict()
        for action_name in ACTION_ORDER:
            audit_rows.append({"metric": f"action_{action_name}_count", "value": int(action_counts.get(action_name, 0))})
        audit_rows.append({"metric": "cts_missing_fraction", "value": float(cts_values.isna().mean())})

    for score_name, risk_name in [("confidence", "confidence_only_risk"), ("cts", "batc_risk")]:
        if score_name in aligned.columns:
            risk_values = pd.to_numeric(aligned[score_name], errors="coerce")
            if score_name == "confidence":
                risk_values = 1.0 - np.clip(risk_values, 0.0, 1.0)
            else:
                risk_values = 1.0 - np.clip(risk_values, 0.0, 1.0)
            errors = aligned["error_indicator"].to_numpy(dtype=int)
            error_mean = float(risk_values.loc[errors == 1].mean()) if (errors == 1).any() else np.nan
            correct_mean = float(risk_values.loc[errors == 0].mean()) if (errors == 0).any() else np.nan
            audit_rows.append({"metric": f"{risk_name}_mean_error", "value": error_mean})
            audit_rows.append({"metric": f"{risk_name}_mean_correct", "value": correct_mean})
            audit_rows.append({"metric": f"{risk_name}_gap_error_minus_correct", "value": float(error_mean - correct_mean) if np.isfinite(error_mean) and np.isfinite(correct_mean) else np.nan})

    if "fuzzy_fallback" in aligned.columns:
        audit_rows.append({"metric": "fuzzy_fallback_count", "value": int(aligned["fuzzy_fallback"].fillna(False).astype(bool).sum())})
    if "fuzzy_output_label" in aligned.columns:
        label_counts = aligned["fuzzy_output_label"].fillna("UNKNOWN").astype(str).value_counts(dropna=False).to_dict()
        for label_name, count in label_counts.items():
            audit_rows.append({"metric": f"fuzzy_output_label_{label_name}", "value": int(count)})
    if "fuzzy_fired_rules" in aligned.columns:
        fired_rule_count = 0
        for cell in aligned["fuzzy_fired_rules"].dropna():
            if isinstance(cell, str):
                fired_rule_count += max(len(cell.split("'id': '")) - 1, 0)
        audit_rows.append({"metric": "fuzzy_rule_instances_observed", "value": int(fired_rule_count)})

    audit_frame = pd.DataFrame(audit_rows)
    audit_path = output_dir / "diagnostic_audit.csv"
    audit_frame.to_csv(audit_path, index=False)
    return {
        "csv": str(audit_path),
        "n_total_rows": int(len(aligned)),
        "n_valid_rows": int(aligned[["confidence", "normalized_uncertainty", "cts", "lfd_aggregated"]].notna().all(axis=1).sum()),
    }


def write_dual_queue_outputs(
    predictions: pd.DataFrame | str | Path,
    trust: pd.DataFrame | str | Path,
    *,
    output_dir: str | Path = "outputs/impact",
    budgets: tuple[float, ...] = DEFAULT_BUDGETS,
) -> dict[str, Any]:
    """Write the two-priority queue comparison CSV and a concise markdown summary without altering the original BATC strategy."""
    if isinstance(predictions, (str, Path)):
        predictions = pd.read_csv(predictions)
    if isinstance(trust, (str, Path)):
        trust = pd.read_csv(trust)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison = evaluate_dual_queue_strategy(predictions, trust, budgets=budgets)
    comparison_path = output_dir / "dual_queue_comparisons.csv"
    comparison.to_csv(comparison_path, index=False)

    aligned = validate_row_alignment(predictions, trust)
    score_columns = ["confidence", "normalized_uncertainty", "cts", "lfd_aggregated"]
    valid_rows = int(aligned[score_columns].notna().all(axis=1).sum()) if all(column in aligned.columns for column in score_columns) else 0

    report_lines: list[str] = []
    report_lines.append("# BATC Lab Stage 6 dual-queue review strategy")
    report_lines.append("")
    report_lines.append("This comparison keeps the existing BATC implementation unchanged and adds an experimental 50/50 split between an error-priority queue and a fairness-priority queue. The test holdout remains exploratory and is not used to tune the design.")
    report_lines.append("")
    report_lines.append("- Error-priority queue: rank by 1 - confidence")
    report_lines.append("- Fairness-priority queue: rank by LFD")
    report_lines.append("- Allocation: half of each review budget to each queue, deduplicated overlaps, then deterministic fill until the exact total budget is reached.")
    report_lines.append(f"- Valid rows used for the fair comparison: {valid_rows} / {len(aligned)}")
    report_lines.append("- Only rows with valid confidence, uncertainty, CTS, and LFD scores are used in the fair comparison.")
    report_lines.append("")
    report_lines.append("## Fixed-budget results")
    try:
        markdown = comparison.to_markdown(index=False)
    except Exception:
        markdown = comparison.to_csv(index=False)
    report_lines.append(markdown)
    report_lines.append("")
    report_lines.append("## Limitations")
    report_lines.append("- This is a fixed experimental allocation, not an optimized or fairness-guaranteed policy.")
    report_lines.append("- The comparison is descriptive only; it does not establish that a two-priority strategy improves BATC or fairness outcomes.")
    report_lines.append("- Missing scores are excluded to keep evaluation comparable; the reported missingness should be considered when interpreting the results.")
    report_lines.append("")

    report_path = output_dir / "DUAL_QUEUE_REPORT.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    return {
        "csv": str(comparison_path),
        "report": str(report_path),
        "n_valid_rows": int(valid_rows),
        "n_rows": int(len(comparison)),
    }


def evaluate_partition_impact(
    partition_name: str,
    *,
    metrics_dir: str | Path = "outputs/metrics",
    budgets: tuple[float, ...] = DEFAULT_BUDGETS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate a validation or test split against the fixed-budget review baselines."""
    metrics_dir = Path(metrics_dir)
    predictions = pd.read_csv(metrics_dir / "predictions" / f"{partition_name}_predictions.csv")
    trust = pd.read_csv(metrics_dir / "trust" / f"{partition_name}_trust_predictions.csv")
    budget_frame, summary = evaluate_method_comparison(predictions, trust, budgets=budgets)
    budget_frame["partition"] = partition_name
    return budget_frame, {"partition": partition_name, **summary}


def write_impact_outputs(
    *,
    metrics_dir: str | Path = "outputs/metrics",
    impact_dir: str | Path = "outputs/impact",
    budgets: tuple[float, ...] = DEFAULT_BUDGETS,
) -> dict[str, Any]:
    """Write the impact comparison CSV and JSON summary to a dedicated directory."""
    metrics_dir = Path(metrics_dir)
    impact_dir = Path(impact_dir)
    impact_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "budgets": [float(b) for b in budgets],
        "methods": ["confidence_only", "uncertainty_only", "batc"],
        "notes": [
            "All methods are evaluated on the same complete-case rows with valid confidence, uncertainty, and CTS values.",
            "Rows with missing CTS are excluded from the fair comparison and counted separately as BATC missingness.",
            "Ground-truth labels are used only for classification-error evaluation and never to build risk scores.",
        ],
        "partitions": {},
    }

    records: list[dict[str, Any]] = []
    for split_name in ("validation", "test"):
        if not (metrics_dir / "predictions" / f"{split_name}_predictions.csv").exists():
            continue
        if not (metrics_dir / "trust" / f"{split_name}_trust_predictions.csv").exists():
            continue
        frame, partition_summary = evaluate_partition_impact(split_name, metrics_dir=metrics_dir, budgets=budgets)
        records.append(frame)
        summary["partitions"][split_name] = partition_summary

    comparison = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
    comparison_path = impact_dir / "budget_comparisons.csv"
    comparison.to_csv(comparison_path, index=False)
    summary_path = impact_dir / "impact_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=True), encoding="utf-8")
    return {"csv": str(comparison_path), "json": str(summary_path), "n_rows": int(len(comparison))}


__all__ = [
    "DEFAULT_BUDGETS",
    "RISK_METHODS",
    "REDESIGN_METHODS",
    "DUAL_OBJECTIVE_WEIGHTS",
    "ID_COLUMNS",
    "budget_metrics",
    "build_risk_frame",
    "error_priority_metrics",
    "evaluate_method_comparison",
    "evaluate_partition_impact",
    "evaluate_redesign_comparison",
    "evaluate_dual_queue_strategy",
    "select_review_indices",
    "validate_row_alignment",
    "write_impact_outputs",
    "write_redesign_outputs",
    "write_diagnostic_audit",
    "write_dual_queue_outputs",
]
