from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
except ImportError:
    go = None

from batc.decisions import cts_to_action, review_budget_count
from batc.fuzzy import evaluate_fuzzy_trust
from batc.impact import validate_row_alignment

APP_ROOT = Path(__file__).resolve().parent
METRICS_DIR = APP_ROOT / "outputs" / "metrics"
HYBRID_DIR = APP_ROOT / "outputs" / "impact" / "hybrid"
METHOD_LABELS = {
    "confidence_only": "Confidence only",
    "uncertainty_only": "Uncertainty only",
    "fuzzy_cts": "Fuzzy BATC (CTS)",
    "hybrid": "BATC-Hybrid",
    "lfd_only": "LFD only",
}
METHOD_COLORS = {
    "confidence_only": "#55b6a8",
    "fuzzy_cts": "#e2ad62",
    "hybrid": "#6e9fd4",
    "uncertainty_only": "#c77979",
    "lfd_only": "#91a879",
}
DISPLAY_COLUMNS = [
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


@st.cache_data(show_spinner=False)
def load_hybrid_summary() -> dict[str, Any]:
    path = HYBRID_DIR / "hybrid_summary.json"
    if not path.exists():
        return {"selected_model": "unknown", "validation": [], "test": [], "notes": []}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


@st.cache_data(show_spinner=False)
def load_hybrid_comparison() -> pd.DataFrame:
    path = HYBRID_DIR / "hybrid_comparisons.csv"
    if not path.exists():
        return pd.DataFrame()
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return pd.DataFrame()
    required = {"partition", "method", "budget_fraction", "review_precision", "error_capture_rate"}
    return frame if required.issubset(frame.columns) else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_partition_cases(partition: str) -> pd.DataFrame:
    predictions_path = METRICS_DIR / "predictions" / f"{partition}_predictions.csv"
    trust_path = METRICS_DIR / "trust" / f"{partition}_trust_predictions.csv"
    if not predictions_path.exists() or not trust_path.exists():
        return pd.DataFrame()
    try:
        return load_hybrid_case_table(predictions_path, trust_path, partition=partition)
    except (OSError, ValueError, KeyError, pd.errors.ParserError):
        return pd.DataFrame()


def safe_display_value(value: Any) -> Any:
    if value is None:
        return "Missing"
    if isinstance(value, (list, tuple, set, np.ndarray, pd.Series)):
        values = list(value)
        return ", ".join(str(item) for item in values) if values else "Missing"
    try:
        if pd.isna(value):
            return "Missing"
    except (TypeError, ValueError):
        pass
    return value


def align_prediction_and_trust(predictions: pd.DataFrame, trust: pd.DataFrame) -> pd.DataFrame:
    if predictions.empty or trust.empty:
        raise ValueError("Prediction and trust artifacts are empty.")
    aligned = validate_row_alignment(predictions, trust)
    if "partition" in aligned.columns and aligned["partition"].nunique() != 1:
        raise ValueError(
            "Aligned rows include multiple partitions; use a single partition at a time."
        )
    return aligned


def load_hybrid_case_table(
    predictions_path: str | Path,
    trust_path: str | Path,
    *,
    partition: str | None = None,
) -> pd.DataFrame:
    predictions = pd.read_csv(predictions_path)
    trust = pd.read_csv(trust_path)
    aligned = align_prediction_and_trust(predictions, trust)
    if partition is not None:
        aligned = aligned.loc[aligned["partition"].eq(partition)].copy()
    for column in DISPLAY_COLUMNS:
        if column not in aligned.columns:
            aligned[column] = np.nan
    display = aligned[DISPLAY_COLUMNS].copy().reset_index(drop=True)
    if display["row_index"].notna().all():
        display["row_index"] = display["row_index"].astype(int)
    return display


def interpret_risk_score(score: float | int | pd.Series | np.ndarray, score_type: str) -> str:
    if isinstance(score, (pd.Series, np.ndarray)):
        score = score.iloc[0] if hasattr(score, "iloc") else score[0]
    try:
        numeric = float(score)
    except (TypeError, ValueError):
        return "missing"
    if pd.isna(numeric):
        return "missing"
    if score_type in {
        "hybrid_error_risk",
        "lfd_error_risk",
        "uncertainty",
        "uncertainty_only",
        "cts",
    }:
        return "higher risk" if numeric >= 0.5 else "lower risk"
    if score_type in {"confidence", "confidence_only"}:
        return (
            "higher confidence / lower risk" if numeric <= 0.5 else "lower confidence / higher risk"
        )
    return "higher risk" if numeric >= 0.5 else "lower risk"


def format_metric(value: Any, digits: int = 3) -> str:
    if value is None:
        return "Missing"
    if isinstance(value, (pd.Series, np.ndarray)):
        value = value.iloc[0] if hasattr(value, "iloc") else value[0]
    try:
        numeric = float(value)
        return "Missing" if not np.isfinite(numeric) else f"{numeric:.{digits}f}"
    except (TypeError, ValueError, IndexError):
        return str(value)


def compute_method_scores(frame: pd.DataFrame, method: str) -> pd.Series:
    if method == "confidence_only":
        return 1.0 - pd.to_numeric(frame["confidence"], errors="coerce")
    score_columns = {
        "hybrid_error_risk": "hybrid_error_risk",
        "fuzzy_cts": "cts",
        "uncertainty_only": "normalized_uncertainty",
        "lfd_only": "lfd_aggregated",
    }
    if method not in score_columns:
        raise ValueError(f"Unsupported method: {method}")
    score_column = score_columns[method]
    values = pd.to_numeric(
        frame.get(score_column, pd.Series(np.nan, index=frame.index)), errors="coerce"
    )
    if method == "fuzzy_cts":
        return 1.0 - values
    return values


def _review_eligible_mask(frame: pd.DataFrame, method: str) -> pd.Series:
    required = ["confidence", "normalized_uncertainty", "cts"]
    if any(column not in frame.columns for column in required):
        return pd.Series(False, index=frame.index)
    mask = frame[required].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
    if method == "lfd_only":
        mask &= pd.to_numeric(
            frame.get("lfd_aggregated", pd.Series(np.nan, index=frame.index)),
            errors="coerce",
        ).notna()
    return mask & compute_method_scores(frame, method).notna()


def build_review_queue(frame: pd.DataFrame, *, method: str, budget_fraction: float) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    score_values = compute_method_scores(frame, method)
    eligible_scores = score_values.loc[_review_eligible_mask(frame, method)]
    if eligible_scores.empty:
        return pd.DataFrame()
    review_count = review_budget_count(len(eligible_scores), budget_fraction)
    selected_index = eligible_scores.sort_values(ascending=False, kind="stable").index[
        :review_count
    ]
    selected = frame.loc[selected_index].copy()
    selected["risk_score"] = score_values.loc[selected.index]
    selected["selected_method"] = method
    return selected.sort_values("risk_score", ascending=False, kind="stable")


@st.cache_data(show_spinner=False)
def load_case_from_export(partition: str) -> pd.DataFrame:
    case_path = HYBRID_DIR / "hybrid_case_rows.csv"
    if case_path.exists():
        try:
            rows = pd.read_csv(case_path)
            if "partition" in rows.columns:
                rows = rows.loc[rows["partition"].eq(partition)].copy()
                for column in DISPLAY_COLUMNS:
                    if column not in rows.columns:
                        rows[column] = np.nan
                return rows[DISPLAY_COLUMNS].reset_index(drop=True)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError):
            return pd.DataFrame()
    return load_partition_cases(partition)


def _comparison_slice(comparison: pd.DataFrame, partition: str, methods: list[str]) -> pd.DataFrame:
    if comparison.empty:
        return pd.DataFrame()
    return comparison.loc[
        comparison["partition"].eq(partition) & comparison["method"].isin(methods)
    ].copy()


def _plotly_theme(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Aptos, Segoe UI, sans-serif", "color": "#d8e2e8", "size": 12},
        margin={"l": 12, "r": 12, "t": 35, "b": 12},
        legend={"orientation": "h", "y": -0.22},
        hoverlabel={"bgcolor": "#14232d", "font_color": "#edf5f5"},
    )
    fig.update_xaxes(gridcolor="rgba(170,195,205,0.12)", zerolinecolor="rgba(170,195,205,0.16)")
    fig.update_yaxes(gridcolor="rgba(170,195,205,0.12)", zerolinecolor="rgba(170,195,205,0.16)")
    return fig


def _architecture_figure() -> go.Figure:
    if go is None:
        raise RuntimeError("Plotly is not installed.")
    fig = go.Figure(
        go.Sankey(
            arrangement="snap",
            node={
                "label": [
                    "Ensemble probabilities",
                    "Confidence + disagreement",
                    "Local fairness discrepancy",
                    "Fuzzy inference",
                    "CTS action policy",
                    "Error-risk meta-model",
                    "Human review queue",
                ],
                "color": [
                    "#3d7180",
                    "#398b83",
                    "#b1844d",
                    "#3d7180",
                    "#398b83",
                    "#527fa8",
                    "#548b79",
                ],
                "pad": 22,
                "thickness": 18,
                "line": {"color": "rgba(220,240,240,0.25)", "width": 0.6},
            },
            link={
                "source": [0, 0, 1, 2, 3, 5, 4, 6],
                "target": [1, 5, 3, 3, 4, 6, 6, 6],
                "value": [2, 1, 1, 1, 1, 1, 1, 0.4],
                "color": [
                    "rgba(57,198,176,0.28)",
                    "rgba(110,159,212,0.28)",
                    "rgba(57,198,176,0.20)",
                    "rgba(226,173,98,0.28)",
                    "rgba(57,198,176,0.28)",
                    "rgba(110,159,212,0.30)",
                    "rgba(57,198,176,0.22)",
                    "rgba(220,240,240,0.12)",
                ],
            },
        )
    )
    fig.update_layout(height=330, title="Two distinct review signals, one operational queue")
    return _plotly_theme(fig)


def _render_overview(comparison: pd.DataFrame, summary: dict[str, Any]) -> None:
    st.markdown("# Bias-aware trust calibration")
    st.markdown(
        "A research prototype for examining how confidence, local fairness context, and estimated "
        "error risk can inform a limited human-review budget."
    )
    st.caption("Saved experiment artifacts only. No model is trained when this application starts.")

    model_metrics = summary.get("model_selection_metrics", {})
    validation = (
        comparison.loc[comparison["partition"].eq("validation")]
        if not comparison.empty
        else pd.DataFrame()
    )
    hybrid_five = (
        validation.loc[validation["method"].eq("hybrid") & validation["budget_fraction"].eq(0.05)]
        if not validation.empty
        else pd.DataFrame()
    )
    confidence_five = (
        validation.loc[
            validation["method"].eq("confidence_only") & validation["budget_fraction"].eq(0.05)
        ]
        if not validation.empty
        else pd.DataFrame()
    )
    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Selected meta-model", summary.get("selected_model", "Unavailable"))
    kpi_cols[1].metric("Validation AUROC", format_metric(model_metrics.get("auroc")))
    kpi_cols[2].metric(
        "Validation average precision", format_metric(model_metrics.get("average_precision"))
    )
    if not hybrid_five.empty and not confidence_five.empty:
        capture_delta = float(hybrid_five.iloc[0]["error_capture_rate"]) - float(
            confidence_five.iloc[0]["error_capture_rate"]
        )
        kpi_cols[3].metric(
            "Error capture at 5% review",
            f"{hybrid_five.iloc[0]['error_capture_rate']:.1%}",
            delta=f"{capture_delta:+.1%} vs confidence",
        )
    else:
        kpi_cols[3].metric("Error capture at 5% review", "Unavailable")

    left, right = st.columns([1.25, 0.75], gap="large")
    with left:
        if go is not None:
            st.plotly_chart(
                _architecture_figure(), use_container_width=True, config={"displaylogo": False}
            )
        else:
            st.markdown(
                "**Ensemble probabilities** → confidence / disagreement → **fuzzy CTS** "
                "→ action policy"
            )
            st.markdown(
                "**Ensemble probabilities** → prediction-time error meta-model → human review queue"
            )
            st.markdown(
                "**Local fairness discrepancy** → fuzzy CTS context · LFD remains separate from "
                "hybrid error risk"
            )
    with right:
        st.subheader("Research question")
        st.write(
            "With a fixed review budget, which signals place more incorrect predictions "
            "near the top of the queue?"
        )
        st.subheader("Measured validation snapshot")
        if not hybrid_five.empty and not confidence_five.empty:
            hybrid_row = hybrid_five.iloc[0]
            confidence_row = confidence_five.iloc[0]
            st.write(
                f"At a 5% budget, BATC-Hybrid captured "
                f"**{hybrid_row['error_capture_rate']:.1%}** of errors "
                f"with **{hybrid_row['review_precision']:.1%}** review precision. "
                "Confidence-only captured "
                f"**{confidence_row['error_capture_rate']:.1%}** with "
                f"**{confidence_row['review_precision']:.1%}** precision."
            )
            st.caption(
                "These are saved validation measurements; model selection used validation data. "
                "The test results remain exploratory."
            )
        else:
            st.info("The saved comparison artifact is unavailable or incomplete.")

    st.markdown("#### Interpretation guardrails")
    guard_cols = st.columns(3)
    guard_cols[0].markdown(
        "**CTS is not error probability**\n\n"
        "It is a fixed fuzzy trust score used by the BATC policy."
    )
    guard_cols[1].markdown(
        "**LFD is separate**\n\n"
        "A descriptive local disparity signal, not proof of fairness improvement."
    )
    guard_cols[2].markdown(
        "**Test is exploratory**\n\nUse a fresh holdout or cross-validation for confirmation."
    )


def _render_case_explorer(case_table: pd.DataFrame, partition: str) -> None:
    st.markdown("# Case explorer")
    st.write(
        "Inspect prediction-time signals, trust policy output, and a saved hybrid score "
        "when one is available."
    )
    if case_table.empty:
        st.warning(
            "Case-level artifacts are unavailable. Add the sanitized hybrid_case_rows.csv export "
            "for a hosted case explorer, or restore local prediction and trust artifacts."
        )
        return
    if partition == "test":
        st.info(
            "Retrospective test rows are exploratory. The target stays hidden until you "
            "explicitly reveal it."
        )

    case_source = case_table.copy()
    if "predicted_class" in case_source.columns:
        classes = ["All", "Negative", "Positive"]
        chosen_class = st.selectbox("Predicted class", classes, key="case_class")
        if chosen_class != "All":
            class_value = 0 if chosen_class == "Negative" else 1
            case_source = case_source.loc[
                pd.to_numeric(case_source["predicted_class"], errors="coerce").eq(class_value)
            ]

    strategies = ["confidence_only", "fuzzy_cts", "uncertainty_only", "lfd_only"]
    if (
        pd.to_numeric(case_source.get("hybrid_error_risk", pd.Series(dtype=float)), errors="coerce")
        .notna()
        .any()
    ):
        strategies.insert(0, "hybrid_error_risk")
    strategy = st.selectbox(
        "Rank cases by",
        strategies,
        format_func=lambda value: METHOD_LABELS.get(value, value),
        key="case_rank_method",
    )
    score_values = compute_method_scores(case_source, strategy)
    ranked = case_source.loc[score_values.notna()].copy()
    ranked["_rank_score"] = score_values.loc[ranked.index]
    ranked = ranked.sort_values("_rank_score", ascending=False, kind="stable").reset_index(
        drop=True
    )
    if ranked.empty:
        st.warning("There are no eligible rows for this ranking signal.")
        if strategy == "hybrid_error_risk":
            st.caption(
                "No saved row-level hybrid scores were found. This app does not train a model "
                "to fill them in."
            )
        return

    rank = st.slider("Priority rank", min_value=1, max_value=len(ranked), value=1, key="case_rank")
    row = ranked.iloc[rank - 1]
    signal_cols = st.columns(3)
    signal_cols[0].metric("Ensemble probability", format_metric(row.get("ensemble_probability")))
    signal_cols[1].metric("Confidence", format_metric(row.get("confidence")))
    signal_cols[2].metric(
        "Normalized uncertainty", format_metric(row.get("normalized_uncertainty"))
    )

    trust_col, hybrid_col = st.columns(2, gap="large")
    with trust_col:
        st.markdown("#### BATC trust policy")
        cts_cols = st.columns(3)
        cts_cols[0].metric("CTS", format_metric(row.get("cts")))
        cts_cols[1].metric("LFD", format_metric(row.get("lfd_aggregated")))
        action = cts_to_action(float(row["cts"])) if pd.notna(row.get("cts")) else "Unavailable"
        cts_cols[2].metric("Action", action)
        st.caption(
            "CTS is a rule-based trust score. Lower CTS maps to greater review concern in the "
            "existing action policy."
        )
    with hybrid_col:
        st.markdown("#### BATC-Hybrid error risk")
        risk = row.get("hybrid_error_risk")
        st.metric("Saved estimated error risk", format_metric(risk))
        if pd.isna(risk):
            st.caption(
                "This artifact set has no case-level hybrid score export. "
                "No score is estimated at app startup."
            )
        else:
            st.caption(
                "Prediction-time meta-model score; it is distinct from CTS and is not a "
                "fairness-risk measure."
            )

    show_outcome = st.checkbox(
        "Reveal retrospective outcome for this row", value=False, key="case_reveal"
    )
    if show_outcome:
        target = row.get("target")
        predicted = row.get("predicted_class")
        if pd.isna(target) or pd.isna(predicted):
            st.info("Outcome labels are unavailable for this row.")
        else:
            is_error = int(target) != int(predicted)
            st.warning(
                f"Retrospective outcome: "
                f"{'prediction error' if is_error else 'correct prediction'}. "
                "Exploratory example only."
            )

    st.caption(
        f"Partition: {partition} · Case row: {safe_display_value(row.get('row_index'))} · "
        f"Display rank: {rank:,} of {len(ranked):,}"
    )
    with st.expander("CTS sandbox · hypothetical inputs"):
        conf_default = float(row["confidence"]) if pd.notna(row.get("confidence")) else 0.5
        unc_default = (
            float(row["normalized_uncertainty"]) * 0.25
            if pd.notna(row.get("normalized_uncertainty"))
            else 0.1
        )
        lfd_default = float(row["lfd_aggregated"]) if pd.notna(row.get("lfd_aggregated")) else 0.25
        sandbox_conf = st.slider(
            "Confidence", 0.0, 1.0, float(np.clip(conf_default, 0, 1)), 0.01, key="sandbox_conf"
        )
        sandbox_unc = st.slider(
            "Raw uncertainty",
            0.0,
            0.25,
            float(np.clip(unc_default, 0, 0.25)),
            0.005,
            key="sandbox_unc",
        )
        sandbox_lfd = st.slider(
            "LFD", 0.0, 1.0, float(np.clip(lfd_default, 0, 1)), 0.01, key="sandbox_lfd"
        )
        result = evaluate_fuzzy_trust(sandbox_conf, sandbox_unc, sandbox_lfd)
        result_cols = st.columns(3)
        result_cols[0].metric("Hypothetical CTS", f"{result['cts']:.3f}")
        result_cols[1].metric("Output label", result["output_label"])
        result_cols[2].metric("Action", cts_to_action(result["cts"]))
        st.json(result["fired_rules"])


def _render_review_simulator(
    case_table: pd.DataFrame, comparison: pd.DataFrame, partition: str
) -> None:
    st.markdown("# Review simulator")
    st.write(
        "Re-rank saved case-level signals under a fixed review capacity. "
        "The model and experiment outputs are not refit."
    )
    if case_table.empty:
        st.warning(
            "Case-level artifacts are unavailable. The performance lab can still use the "
            "saved aggregate comparison artifact."
        )
        return

    methods = ["confidence_only", "fuzzy_cts", "uncertainty_only", "lfd_only"]
    if (
        pd.to_numeric(case_table.get("hybrid_error_risk", pd.Series(dtype=float)), errors="coerce")
        .notna()
        .any()
    ):
        methods.insert(0, "hybrid_error_risk")
    method = st.selectbox(
        "Ranking strategy", methods, format_func=lambda value: METHOD_LABELS.get(value, value)
    )
    budget = st.select_slider(
        "Review capacity",
        options=[0.05, 0.10, 0.20, 0.30],
        value=0.10,
        format_func=lambda value: f"{value:.0%}",
    )
    queue = build_review_queue(case_table, method=method, budget_fraction=float(budget))
    if queue.empty:
        st.warning("No eligible cases have a score for this strategy.")
        if method == "hybrid_error_risk":
            st.caption(
                "A case-level hybrid score export is required; the app will not train or infer one."
            )
        return

    eligible_count = int(_review_eligible_mask(case_table, method).sum())
    chart_col, metrics_col = st.columns([1.2, 0.8], gap="large")
    with chart_col:
        plot_rows = queue.head(min(len(queue), 500)).copy().reset_index(drop=True)
        plot_rows["review_rank"] = np.arange(1, len(plot_rows) + 1)
        if go is not None:
            fig = go.Figure(
                go.Scatter(
                    x=plot_rows["review_rank"],
                    y=plot_rows["risk_score"],
                    mode="lines",
                    line={"color": "#55b6a8", "width": 2},
                    customdata=plot_rows[["row_index"]],
                    hovertemplate=(
                        "Rank %{x}<br>Case row %{customdata[0]}<br>"
                        "Priority score %{y:.3f}<extra></extra>"
                    ),
                    name="Priority score",
                )
            )
            fig.update_layout(
                title="Highest-priority cases",
                xaxis_title="Review rank",
                yaxis_title="Ranking score",
                height=330,
            )
            st.plotly_chart(
                _plotly_theme(fig), use_container_width=True, config={"displaylogo": False}
            )
        else:
            st.line_chart(plot_rows.set_index("review_rank")["risk_score"], height=330)
    with metrics_col:
        st.markdown("#### Queue snapshot")
        st.metric("Eligible cases", f"{eligible_count:,}")
        st.metric(
            "Selected for review",
            f"{len(queue):,}",
            delta=f"{len(queue) / eligible_count:.1%} of eligible rows",
        )
        method_key = {
            "confidence_only": "confidence_only",
            "fuzzy_cts": "fuzzy_cts",
            "uncertainty_only": "uncertainty_only",
            "hybrid_error_risk": "hybrid",
            "lfd_only": "lfd_only",
        }[method]
        match = (
            comparison.loc[
                comparison["partition"].eq(partition)
                & comparison["method"].eq(method_key)
                & np.isclose(
                    pd.to_numeric(comparison["budget_fraction"], errors="coerce"), float(budget)
                )
            ]
            if not comparison.empty
            else pd.DataFrame()
        )
        if not match.empty:
            saved = match.iloc[0]
            st.metric("Saved error capture", f"{saved['error_capture_rate']:.1%}")
            st.metric("Saved review precision", f"{saved['review_precision']:.1%}")
            st.caption(
                "Evaluation values come from the saved experiment comparison, "
                "not this interactive display."
            )
        else:
            st.caption("No matching saved evaluation row exists for this strategy and budget.")

    columns = [
        "row_index",
        "predicted_class",
        "ensemble_probability",
        "confidence",
        "normalized_uncertainty",
        "cts",
        "lfd_aggregated",
        "risk_score",
    ]
    visible = [column for column in columns if column in queue.columns]
    st.dataframe(queue[visible].reset_index(drop=True), use_container_width=True, hide_index=True)
    if partition == "test":
        st.caption(
            "Test-partition results are retrospective and exploratory; this simulator "
            "is not a confirmatory estimate."
        )


def _render_performance_lab(comparison: pd.DataFrame, partition: str) -> None:
    st.markdown("# Performance lab")
    st.write("Compare measured error-prioritization results from the saved hybrid experiment.")
    if comparison.empty:
        st.warning(
            "The saved hybrid comparison artifact is missing or does not match the expected "
            "schema."
        )
        return
    if partition == "test":
        st.warning(
            "The test partition is exploratory. Validation was used for model selection; "
            "do not treat test outcomes as confirmation."
        )

    metric_names = {
        "review_precision": "Review precision",
        "error_capture_rate": "Error capture rate",
        "auroc": "AUROC",
        "average_precision": "Average precision",
        "brier_score": "Brier score",
        "ece": "Expected calibration error",
    }
    controls = st.columns([1, 1, 2])
    metric = controls[0].selectbox("Metric", list(metric_names), format_func=metric_names.get)
    budget = controls[1].selectbox(
        "Review budget", [0.05, 0.10, 0.20, 0.30], index=1, format_func=lambda value: f"{value:.0%}"
    )
    show_uncertainty = controls[2].checkbox("Include uncertainty-only baseline", value=False)
    methods = ["confidence_only", "fuzzy_cts", "hybrid"]
    if show_uncertainty:
        methods.append("uncertainty_only")
    selected = _comparison_slice(comparison, partition, methods)
    selected = selected.loc[
        np.isclose(pd.to_numeric(selected["budget_fraction"], errors="coerce"), float(budget))
    ]
    if metric not in selected.columns:
        st.info(f"The saved artifact does not contain {metric_names[metric]}.")
        return
    selected = selected.dropna(subset=[metric]).copy()
    if selected.empty:
        st.info("No saved measurements are available for this partition and selection.")
        return
    selected["strategy"] = selected["method"].map(METHOD_LABELS)
    selected["display_value"] = pd.to_numeric(selected[metric], errors="coerce")
    colors = [METHOD_COLORS.get(method_name, "#8aa3ad") for method_name in selected["method"]]
    if go is not None:
        fig = go.Figure(
            go.Bar(
                x=selected["strategy"],
                y=selected["display_value"],
                marker_color=colors,
                customdata=selected[["n_selected", "n_total_rows", "budget_fraction"]]
                if {"n_selected", "n_total_rows", "budget_fraction"}.issubset(selected.columns)
                else None,
                hovertemplate=(
                    "%{x}<br>"
                    + metric_names[metric]
                    + ": %{y:.3f}<br>Selected: %{customdata[0]:,} / "
                    + "%{customdata[1]:,}<br>Budget: %{customdata[2]:.0%}<extra></extra>"
                    if {"n_selected", "n_total_rows", "budget_fraction"}.issubset(selected.columns)
                    else "%{x}<br>" + metric_names[metric] + ": %{y:.3f}<extra></extra>"
                ),
            )
        )
        fig.update_layout(
            title=f"{metric_names[metric]} at {budget:.0%} review",
            xaxis_title=None,
            yaxis_title=metric_names[metric],
            height=400,
        )
        st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displaylogo": False})
    else:
        st.bar_chart(selected.set_index("strategy")["display_value"], height=400)

    review_metrics = comparison.loc[
        comparison["partition"].eq(partition)
        & comparison["method"].isin(methods)
        & np.isclose(pd.to_numeric(comparison["budget_fraction"], errors="coerce"), float(budget))
    ].copy()
    if not review_metrics.empty:
        table_columns = [
            column
            for column in [
                "method",
                "n_total_rows",
                "n_selected",
                "error_capture_rate",
                "review_precision",
                "auroc",
                "average_precision",
                "brier_score",
                "ece",
            ]
            if column in review_metrics.columns
        ]
        display = review_metrics[table_columns].copy()
        display["method"] = display["method"].map(METHOD_LABELS)
        display = display.rename(
            columns={
                "method": "Strategy",
                "n_total_rows": "Eligible rows",
                "n_selected": "Selected",
                "error_capture_rate": "Error capture",
                "review_precision": "Review precision",
                "auroc": "AUROC",
                "average_precision": "Average precision",
                "brier_score": "Brier score",
                "ece": "ECE",
            }
        )
        st.dataframe(display, use_container_width=True, hide_index=True)
    st.caption(
        "Error capture is the share of all incorrect predictions included in the review queue. "
        "Review precision is the error rate among selected cases. AUROC/AP measure ranking "
        "discrimination; Brier/ECE are calibration summaries and are not comparable for "
        "arbitrary non-probability scores such as CTS."
    )


def _render_methodology(summary: dict[str, Any]) -> None:
    st.markdown("# Methodology")
    st.write(
        "The application presents saved experimental outputs; it does not fit preprocessing, "
        "estimators, or calibration models at runtime."
    )
    with st.expander("Local fairness discrepancy (LFD)", expanded=True):
        st.write(
            "LFD is a local neighborhood statistic. The implementation uses Euclidean distance in "
            "model-space features (excluding protected attributes and target), then finds the K "
            "nearest "
            "reference rows, and measures the spread in positive-prediction rates across "
            "represented "
            "protected groups. Aggregated LFD is descriptive fairness-risk context. It is not a "
            "causal measure and does not establish fairness improvement."
        )
    with st.expander("Ensemble uncertainty and confidence"):
        st.write(
            "The prediction artifacts contain probabilities from several ensemble members. "
            "Confidence is the ensemble probability's distance from indecision, while normalized "
            "uncertainty scales member disagreement to the project's bounded range. "
            "They are ranking "
            "signals, not guarantees that an individual prediction is correct or incorrect."
        )
    with st.expander("Fuzzy inference and CTS"):
        st.write(
            "The original deterministic Mamdani-style fuzzy system maps confidence, uncertainty, "
            "and LFD context through fixed linguistic memberships and rules to a crisp confidence/"
            "trust score (CTS). The existing action policy maps CTS to ACCEPT, REVIEW, or REJECT. "
            "The score is not a calibrated probability of error; its rules and thresholds are "
            "unchanged by this demo."
        )
    with st.expander("BATC-Hybrid error prioritization"):
        st.write(
            "The hybrid meta-model estimates whether the ensemble prediction is incorrect from "
            "out-of-fold training predictions. Its prediction-time inputs include member-model "
            "probabilities, ensemble confidence, normalized variance, model disagreement, and "
            "distance from the 0.5 threshold. Protected attributes are excluded. LFD is kept "
            "separate in this experiment."
        )
        st.write(
            "Selected model in the saved experiment: "
            f"**{summary.get('selected_model', 'Unavailable')}**. "
            "Validation drove selection. Test metrics are retrospective and exploratory; "
            "a fresh holdout or cross-validation is needed for confirmatory evaluation."
        )
    with st.expander("Limitations and interpretation"):
        st.write(
            "This benchmark is Adult Income and is not a reproduction of the paper's diabetes "
            "experiment. Review-prioritization metrics are dataset- and split-dependent. LFD "
            "availability can be incomplete. Calibration metrics should be interpreted only for "
            "probability-like scores and do not make fuzzy CTS directly comparable to a calibrated "
            "error model. No fairness or deployment-suitability claim is made."
        )
    notes = summary.get("notes", [])
    if notes:
        with st.expander("Saved experiment notes"):
            for note in notes:
                st.write(f"- {note}")


def main() -> None:
    st.set_page_config(page_title="BATC Lab | Research Console", page_icon="B", layout="wide")
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(ellipse at 82% 0%, rgba(35, 91, 94, .18), transparent 34%),
                #101820;
        }
        .block-container {
            max-width: 1440px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3 { font-family: Aptos, 'Segoe UI', sans-serif; letter-spacing: 0; }
        h1 { font-size: 2.35rem; font-weight: 650; color: #eef5f5; }
        h2 { margin-top: 1.25rem; color: #e4eeee; }
        h3 { color: #d3e2e3; }
        [data-testid="stMetric"] {
            background: rgba(26, 40, 49, .72);
            border: 1px solid rgba(126, 166, 173, .16);
            border-radius: 6px;
            padding: 14px 16px;
        }
        [data-testid="stTabs"] button { font-weight: 600; }
        [data-testid="stSidebar"] {
            background: #131e27;
            border-right: 1px solid rgba(126, 166, 173, .16);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    comparison = load_hybrid_comparison()
    summary = load_hybrid_summary()
    available_partitions = sorted(
        set(comparison.get("partition", pd.Series(dtype=str)).dropna().astype(str))
    )
    if not available_partitions:
        available_partitions = [
            partition
            for partition in ("validation", "test")
            if (METRICS_DIR / "predictions" / f"{partition}_predictions.csv").exists()
        ]
    if not available_partitions:
        available_partitions = ["validation", "test"]
    partition = st.sidebar.selectbox("Evaluation partition", available_partitions, index=0)
    st.sidebar.caption("Validation is for selection context. Test results are exploratory.")
    case_table = load_case_from_export(partition)

    st.markdown(
        "<div class='eyebrow'>BATC LAB &nbsp; / &nbsp; DECISION SUPPORT RESEARCH</div>",
        unsafe_allow_html=True,
    )
    overview_tab, cases_tab, simulator_tab, performance_tab, methodology_tab = st.tabs(
        ["Overview", "Case explorer", "Review simulator", "Performance lab", "Methodology"]
    )
    with overview_tab:
        _render_overview(comparison, summary)
    with cases_tab:
        _render_case_explorer(case_table, partition)
    with simulator_tab:
        _render_review_simulator(case_table, comparison, partition)
    with performance_tab:
        _render_performance_lab(comparison, partition)
    with methodology_tab:
        _render_methodology(summary)


if __name__ == "__main__":
    main()
