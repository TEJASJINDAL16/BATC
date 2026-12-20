"""Dataset loading, preprocessing, and leakage-safe split utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def validate_split_proportions(
    train: float,
    validation: float,
    test: float,
    *,
    atol: float = 1e-8,
) -> tuple[float, float, float]:
    """Validate train/validation/test proportions and return the tuple in order."""
    values = (float(train), float(validation), float(test))
    if any(value <= 0 for value in values):
        raise ValueError("Train, validation, and test proportions must all be positive.")
    if not np.isclose(sum(values), 1.0, atol=atol):
        raise ValueError("Train, validation, and test proportions must sum to 1.0.")
    return values


def split_dataset(
    n_samples: int,
    *,
    train: float = 0.60,
    validation: float = 0.20,
    test: float = 0.20,
    random_state: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create reproducible train/validation/test index partitions with stratification."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    validate_split_proportions(train, validation, test)

    indices = np.arange(n_samples)
    train_size = float(train)
    train_idx, remainder = train_test_split(
        indices,
        train_size=train_size,
        random_state=random_state,
        shuffle=True,
    )
    remainder_size = float(validation + test)
    if remainder_size <= 0:
        raise ValueError("Validation and test split fractions must be positive.")
    val_fraction = validation / (validation + test)
    val_idx, test_idx = train_test_split(
        remainder,
        train_size=val_fraction,
        random_state=random_state + 1,
        shuffle=True,
    )
    if set(train_idx).intersection(val_idx) or set(train_idx).intersection(test_idx):
        raise ValueError("Split allocations overlap; partition construction failed.")
    if set(val_idx).intersection(test_idx):
        raise ValueError("Validation and test partitions are not disjoint.")
    return train_idx, val_idx, test_idx


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and return its dictionary contents."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as source:
        config = yaml.safe_load(source) or {}
    if not isinstance(config, dict):
        raise TypeError(f"Configuration at {config_path} must be a dictionary.")
    return config


def check_no_data_leakage(
    columns: list[str],
    target_column: str,
    protected_columns: list[str] | None = None,
) -> None:
    """Raise an informative error when target or fairness columns are used unsafely."""
    if target_column not in columns:
        raise ValueError(f"Target column '{target_column}' was not found in the data columns.")
    if protected_columns is None:
        protected_columns = []
    overlap = set(protected_columns) & {target_column}
    if overlap:
        raise ValueError(
            "Protected attributes and target columns should be disjoint to avoid leakage: "
            f"overlap={sorted(overlap)}"
        )


def prepare_dataset(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    protected: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Validate numeric feature arrays and optional protected attributes."""
    X = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=float)
    if X.shape[0] != y.shape[0]:
        raise ValueError("features and labels must contain the same number of rows.")
    if protected is not None:
        P = np.asarray(protected)
        if P.shape[0] != X.shape[0]:
            raise ValueError("Protected attribute array must align with the feature rows.")
        return X, y, P
    return X, y, None


def _canonicalize_income_labels(target_values: pd.Series) -> pd.Series:
    """Map the Adult income target to 0/1 binary values."""
    if target_values.isna().any():
        missing = target_values[target_values.isna()].tolist()
        raise ValueError(
            "Missing target values are not allowed for the Adult income benchmark. "
            f"Observed missing values: {missing}."
        )

    normalized_values: list[int] = []
    invalid_values: set[str] = set()

    for raw_value in target_values.tolist():
        value = str(raw_value).strip()
        if value.endswith("."):
            value = value[:-1]
        normalized = value.upper()
        if normalized == "<=50K":
            normalized_values.append(0)
        elif normalized == ">50K":
            normalized_values.append(1)
        else:
            invalid_values.add(str(raw_value))

    if invalid_values:
        raise ValueError(
            "Unexpected target labels for the Adult income benchmark. "
            f"Observed unique values: {sorted(invalid_values)}."
        )

    return pd.Series(normalized_values, index=target_values.index, dtype=int)


def load_dataset(config: dict[str, Any] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the configured UCI Adult benchmark and return the DataFrame plus metadata."""
    config = config or {}
    data_cfg = config.get("data", {})
    dataset_name = data_cfg.get("dataset_name") or data_cfg.get("dataset_id")
    dataset_version = data_cfg.get("dataset_version", 2)
    target_column = data_cfg.get("target_column") or "income"
    protected_attributes = list(data_cfg.get("protected_attributes", ["sex", "race"]))
    exclude_protected = bool(data_cfg.get("exclude_protected", True))

    if not dataset_name:
        raise ValueError("Dataset configuration is missing the required dataset name.")
    if dataset_name != "adult":
        raise ValueError(
            "This phase expects the Adult Income benchmark, but configuration "
            f"requests '{dataset_name}'."
        )

    try:
        dataset = fetch_openml(
            name=dataset_name, version=int(dataset_version), as_frame=True, parser="auto"
        )
    except Exception as exc:  # pragma: no cover - network-dependent path
        raise RuntimeError(
            "Could not fetch the configured Adult Income dataset from OpenML. "
            "Check network access and the dataset name/version in the configuration."
        ) from exc

    df = dataset.frame.copy()
    if "class" in df.columns and target_column == "income":
        df = df.rename(columns={"class": "income"})

    if target_column not in df.columns:
        raise ValueError(
            f"Expected target column '{target_column}' was not found in the loaded dataset. "
            f"Columns present: {list(df.columns)}"
        )

    if not set(protected_attributes).issubset(set(df.columns)):
        missing = [attribute for attribute in protected_attributes if attribute not in df.columns]
        raise ValueError(f"Protected attributes missing from the dataset: {missing}")

    df = df.replace({"?": np.nan})
    df[target_column] = _canonicalize_income_labels(df[target_column])
    df[target_column] = df[target_column].astype(int)
    if df[target_column].isna().any():
        raise ValueError("The target column contains missing values after encoding.")

    metadata = {
        "dataset_name": dataset_name,
        "dataset_version": int(dataset_version),
        "source": "OpenML",
        "target_column": target_column,
        "protected_attributes": protected_attributes,
        "exclude_protected": exclude_protected,
        "assumptions": [
            "Adult benchmark from OpenML version 2 is the default source dataset.",
            "The target is encoded as binary 0/1 where >50K = 1 and <=50K = 0.",
            "Protected attributes are retained separately for subgroup evaluation and "
            "excluded from the predictive feature matrix by default.",
        ],
    }
    return df, metadata


def build_preprocessor(
    features: pd.DataFrame,
    *,
    protected_attributes: list[str] | None = None,
    target_column: str | None = None,
) -> ColumnTransformer:
    """Build a preprocessing pipeline for numeric and categorical columns.

    Protected attributes are excluded from the feature matrix by default to avoid
    leakage into the model itself while still enabling subgroup evaluation.
    """
    excluded = set(protected_attributes or [])
    if target_column is not None:
        excluded.add(target_column)

    feature_columns = [column for column in features.columns if column not in excluded]
    if not feature_columns:
        raise ValueError("No predictive feature columns remain after filtering.")

    numeric_columns = [
        column for column in feature_columns if pd.api.types.is_numeric_dtype(features[column])
    ]
    categorical_columns = [column for column in feature_columns if column not in numeric_columns]

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))
    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def prepare_feature_matrix(
    df: pd.DataFrame,
    *,
    target_column: str,
    protected_attributes: list[str] | None = None,
    exclude_protected: bool = True,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Prepare the feature matrix, target, and protected metadata for a partition."""
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' was not found in the dataset.")
    protected_attributes = list(protected_attributes or [])
    check_no_data_leakage(list(df.columns), target_column, protected_attributes)

    feature_columns = [column for column in df.columns if column != target_column]
    if exclude_protected:
        feature_columns = [
            column for column in feature_columns if column not in protected_attributes
        ]
    if not feature_columns:
        raise ValueError("No predictive feature columns remain after filtering.")

    X = df[feature_columns].copy()
    y = df[target_column].copy()
    protected = (
        df[protected_attributes].copy() if protected_attributes else pd.DataFrame(index=df.index)
    )
    return X, y, protected


def create_partition_indices(
    target: pd.Series,
    *,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
    test_fraction: float = 0.20,
    random_state: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create disjoint train/validation/test indices while preserving label proportions."""
    validate_split_proportions(train_fraction, validation_fraction, test_fraction)
    indices = np.arange(len(target))
    train_idx, remainder = train_test_split(
        indices,
        train_size=train_fraction,
        stratify=target.to_numpy(),
        random_state=random_state,
        shuffle=True,
    )
    val_fraction = validation_fraction / (validation_fraction + test_fraction)
    val_idx, test_idx = train_test_split(
        remainder,
        train_size=val_fraction,
        stratify=target.iloc[remainder].to_numpy(),
        random_state=random_state + 1,
        shuffle=True,
    )
    if set(train_idx).intersection(val_idx) or set(train_idx).intersection(test_idx):
        raise ValueError("Train partition overlaps with validation or test indices.")
    if set(val_idx).intersection(test_idx):
        raise ValueError("Validation and test partitions overlap.")
    return train_idx, val_idx, test_idx


__all__ = [
    "build_preprocessor",
    "check_no_data_leakage",
    "create_partition_indices",
    "load_dataset",
    "load_yaml_config",
    "prepare_dataset",
    "prepare_feature_matrix",
    "split_dataset",
    "validate_split_proportions",
]
