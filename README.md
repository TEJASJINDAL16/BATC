# BATC Lab

BATC Lab is a research prototype for studying trust signals and human-review prioritization for tabular classification. The current benchmark is Adult Income. This is not a reproduction of the paper's diabetes experiment, and the saved results do not establish fairness improvement or deployment suitability.

The Streamlit research console presents saved predictions and evaluation artifacts. It does not download data, fit models, or recompute experiment results on app startup.

## Research components

- An ensemble prediction pipeline with fixed train, validation, and test partitions.
- Local fairness discrepancy (LFD) diagnostics and a deterministic fuzzy trust-score (CTS) policy.
- BATC-Hybrid error prioritization, trained from leakage-free out-of-fold ensemble predictions and prediction-time-only features.
- Saved comparisons for confidence-only, uncertainty-only, fuzzy CTS, and hybrid ranking strategies.

Protected attributes remain available for subgroup diagnostics but are excluded from model features. LFD is separate from the hybrid error-risk model. The retrospective test results are exploratory; validation was used for model selection. A fresh holdout or cross-validation is needed for confirmatory evaluation.

## Setup

Use Python 3.11 in PowerShell from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The dependency file pins Streamlit, Plotly, Pillow, and PyArrow to compatible versions. Plotly charts are used when Plotly is available; native Streamlit chart fallbacks remain available for local troubleshooting.

## Run the application

From the repository root:

```powershell
.\.venv\Scripts\python -m streamlit run demo_app.py
```

The app loads artifacts relative to `demo_app.py`. Its five sections cover the research overview, case exploration, review simulation, saved performance comparisons, and methodology. Missing artifacts are reported in the relevant section rather than triggering training.

## Community Cloud deployment

1. Push the source tree and dependency files to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository and set the main file to `demo_app.py`.
3. Keep the compact evaluation artifacts alongside the app:
	- `outputs/impact/hybrid/hybrid_summary.json`
	- `outputs/impact/hybrid/hybrid_comparisons.csv`
	- `outputs/impact/hybrid/hybrid_case_rows.csv` for the de-identified case explorer and row-level review simulator.
4. Do not upload `.venv`, caches, secrets, downloaded Adult source data, or full prediction tables containing protected attributes. The case export contains only partition/row identifiers, outcomes, predictions, and model/trust scores; it does not contain protected columns.

The app can display the aggregate performance lab without case-level exports. If `hybrid_case_rows.csv` is absent, case exploration and review simulation report that row-level data is unavailable; the app will not synthesize hybrid risk scores. A sanitized export is present in this workspace. Confirm it is included in the repository deployment source so hosted case-level features are available.

## Reproduce experiments and tests

Run the core pipeline with:

```powershell
python -m experiments.run_core --config configs/default.yaml
```

Run the hybrid comparison with:

```powershell
python experiments/run_hybrid.py --metrics-dir outputs/metrics --output-dir outputs/impact/hybrid
```

To prepare only the sanitized row-level case artifact for the demo without replacing the saved comparison, summary, or report:

```powershell
python experiments/run_hybrid.py --metrics-dir outputs/metrics --output-dir outputs/impact/hybrid --case-rows-only
```

This preparation command runs outside the app and needs the configured Adult dataset available through scikit-learn/OpenML. It writes only `hybrid_case_rows.csv`; do not commit source data or full prediction tables containing protected attributes.

Run the full test suite with:

```powershell
.\.venv\Scripts\python -m pytest -q
```

Generated predictions and raw CSV outputs are ignored by default. Only the compact hybrid comparison and case-export CSV paths are allow-listed for deployment; inspect their contents before publishing.
