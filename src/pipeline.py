"""Leakage-aware preprocessing helpers for tabular regression data.

This module intentionally does not load or store the project's private dataset.
Fit every learned transform on the training partition only.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted


def _normalize_one_column_name(value: Any) -> str:
    """Convert a raw label into a readable, Python-friendly column name."""
    name = re.sub(r"[^0-9A-Za-z]+", "_", str(value).strip()).strip("_")
    if not name:
        name = "column"
    if name[0].isdigit():
        name = f"column_{name}"
    return name


def normalize_column_names(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with normalized, unique column names.

    Collisions created by normalization are retained with numeric suffixes
    instead of silently dropping columns.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")

    result = frame.copy()
    used: set[str] = set()
    names: list[str] = []
    for raw_name in result.columns:
        base = _normalize_one_column_name(raw_name)
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        names.append(candidate)
    result.columns = names
    return result


def engineer_date_features(
    frame: pd.DataFrame,
    date_columns: Sequence[str] = ("REGN_DATE",),
) -> pd.DataFrame:
    """Replace present date columns with year, month, and weekday features.

    Parsing is deterministic and does not learn from the full dataset. Missing
    or malformed dates become missing values and are imputed after the split.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")

    result = frame.copy()
    for raw_name in date_columns:
        name = _normalize_one_column_name(raw_name)
        if name not in result.columns:
            continue
        parsed = pd.to_datetime(result[name], errors="coerce")
        derived = {
            f"{name}_year": parsed.dt.year,
            f"{name}_month": parsed.dt.month,
            f"{name}_dayofweek": parsed.dt.dayofweek,
        }
        collisions = set(derived).intersection(result.columns)
        if collisions:
            raise ValueError(
                "Date feature names already exist: " + ", ".join(sorted(collisions))
            )
        for feature_name, values in derived.items():
            result[feature_name] = values
        result = result.drop(columns=name)
    return result


def split_regression_data(
    frame: pd.DataFrame,
    target: str,
    *,
    drop_columns: Sequence[str] = ("RESEARCH_ID", "SAMPLE_ID"),
    date_columns: Sequence[str] = ("REGN_DATE",),
    test_size: float = 0.2,
    random_state: int = 42,
    target_min: float | None = None,
    target_max: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Clean the target, remove configured identifier columns, and split data.

    Rows with a missing/non-numeric target or targets outside the optional
    project-defined bounds are excluded before splitting. Duplicate rows are
    not removed automatically: repeated clinical measurements may be valid.
    """
    data = normalize_column_names(frame)
    target_name = _normalize_one_column_name(target)
    if target_name not in data.columns:
        raise KeyError(f"Target column {target_name!r} is missing from the data")
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be strictly between 0 and 1")
    if target_min is not None and target_max is not None and target_min > target_max:
        raise ValueError("target_min cannot be greater than target_max")

    y_all = pd.to_numeric(data[target_name], errors="coerce")
    # Regression scorers cannot handle +/- infinity. Exclude non-finite target
    # values while leaving any domain-specific clinical range configurable.
    valid = pd.Series(
        np.isfinite(y_all.to_numpy(dtype=float, na_value=np.nan)), index=data.index
    )
    if target_min is not None:
        valid &= y_all.ge(target_min)
    if target_max is not None:
        valid &= y_all.le(target_max)

    eligible = data.loc[valid].copy()
    y = y_all.loc[valid].astype(float).rename(target_name)
    normalized_drop_columns = [_normalize_one_column_name(name) for name in drop_columns]
    X = eligible.drop(columns=[target_name, *normalized_drop_columns], errors="ignore")
    X = engineer_date_features(X, date_columns=date_columns)
    # Treat non-finite numeric predictors as missing so the configured
    # imputers can handle them instead of passing infinities to the scaler.
    X = X.replace([np.inf, -np.inf], np.nan)
    if X.shape[1] == 0:
        raise ValueError("No feature columns remain after removing the target and IDs")

    return train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )


def _stringify_categories(values: np.ndarray) -> np.ndarray:
    """Make mixed-type category columns consistent after imputation."""
    return np.asarray(values, dtype=object).astype(str)


class AdaptiveSelectKBest(BaseEstimator, TransformerMixin):
    """Select up to ``k`` features, safely handling narrower input matrices."""

    def __init__(self, k: int | str | None = 70) -> None:
        self.k = k

    def fit(self, X: Any, y: Any) -> "AdaptiveSelectKBest":
        if not hasattr(X, "shape") or len(X.shape) != 2:
            raise ValueError("X must be a two-dimensional feature matrix")
        feature_count = int(X.shape[1])
        if feature_count == 0:
            raise ValueError("Cannot select features from an empty matrix")
        if self.k is None or self.k == "all":
            effective_k: int | str = "all"
        else:
            if isinstance(self.k, bool) or not isinstance(self.k, (int, np.integer)):
                raise TypeError("k must be a positive integer, 'all', or None")
            if self.k < 1:
                raise ValueError("k must be positive")
            effective_k = min(int(self.k), feature_count)

        self.selector_ = SelectKBest(score_func=f_regression, k=effective_k)
        self.selector_.fit(X, y)
        self.n_features_in_ = feature_count
        return self

    def transform(self, X: Any) -> Any:
        check_is_fitted(self, "selector_")
        return self.selector_.transform(X)

    def get_support(self, indices: bool = False) -> np.ndarray:
        check_is_fitted(self, "selector_")
        return self.selector_.get_support(indices=indices)

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> np.ndarray:
        check_is_fitted(self, "selector_")
        if input_features is None:
            names = np.asarray(
                [f"x{i}" for i in range(self.n_features_in_)], dtype=object
            )
        else:
            names = np.asarray(input_features, dtype=object)
            if len(names) != self.n_features_in_:
                raise ValueError("input_features has the wrong number of names")
        return names[self.get_support()]


def build_preprocessing_pipeline(
    X_train: pd.DataFrame,
    *,
    max_categories: int | None = 10,
    n_features: int | str | None = 70,
) -> Pipeline:
    """Build a preprocessing and feature-selection pipeline from training data.

    Column types are inferred from ``X_train`` only. Median imputation and
    scaling are learned on training rows; categorical frequencies and one-hot
    categories are also learned during ``fit``. Unknown categories at
    transform-time are handled without consulting the test set.
    """
    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a pandas DataFrame")
    if X_train.empty or X_train.shape[1] == 0:
        raise ValueError("X_train must contain at least one row and one feature")
    if not X_train.columns.is_unique:
        raise ValueError("X_train columns must be unique; normalize them first")
    if max_categories is not None and max_categories < 2:
        raise ValueError("max_categories must be at least 2 or None")

    numeric_columns = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X_train.select_dtypes(
        include=["object", "category", "string", "bool", "boolean"]
    ).columns.tolist()
    supported = set(numeric_columns) | set(categorical_columns)
    unsupported = [name for name in X_train.columns if name not in supported]
    if unsupported:
        raise TypeError(
            "Unsupported feature dtypes; convert dates to numeric features first: "
            + ", ".join(map(str, unsupported))
        )
    if not supported:
        raise ValueError("No numeric or categorical features were found")

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        add_indicator=True,
                        keep_empty_features=True,
                    ),
                ),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value="__MISSING__",
                        keep_empty_features=True,
                    ),
                ),
                (
                    "stringify",
                    FunctionTransformer(
                        _stringify_categories, feature_names_out="one-to-one"
                    ),
                ),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        max_categories=max_categories,
                    ),
                ),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("feature_selection", AdaptiveSelectKBest(k=n_features)),
        ]
    )


def transform_to_frame(
    pipeline: Pipeline,
    matrix: Any,
    *,
    index: pd.Index,
) -> pd.DataFrame:
    """Return transformed features as a DataFrame without densifying sparse data."""
    if not hasattr(pipeline, "get_feature_names_out"):
        raise TypeError("pipeline must expose get_feature_names_out()")
    columns = pipeline.get_feature_names_out()
    if len(columns) != matrix.shape[1]:
        raise ValueError("Feature-name count does not match transformed matrix width")
    if sparse.issparse(matrix):
        return pd.DataFrame.sparse.from_spmatrix(
            matrix, index=index, columns=columns
        )
    return pd.DataFrame(matrix, index=index, columns=columns)
