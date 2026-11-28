"""End-to-end scikit-learn Pipeline for Soil Organic Matter (%OM) prediction.

Uses strictly RandomForestRegressor with domain-aware scikit-learn data cleaning,
median imputation, interaction feature engineering, and robust scaling.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

# Conventional Van Bemmelen / USDA-ARS starting factor for SOC (%) -> SOM (%)
VAN_BEMMELEN_FACTOR: float = 1.724

# Physical validity bounds for 7-in-1 soil sensors & lab chemistry
DEFAULT_BOUNDS: dict[str, tuple[float, float]] = {
    "N": (0.0, 2000.0),
    "P": (0.0, 1000.0),
    "K": (0.0, 3000.0),
    "pH": (3.0, 10.5),
    "EC": (0.0, 20.0),
    "Temperature": (-5.0, 65.0),
    "Moisture": (0.0, 100.0),
}

# Column alias map so both Kaggle dataset1.csv and 7-in-1 WiFi NPK exports work seamlessly
COLUMN_ALIASES: dict[str, str] = {
    "n": "N",
    "nitrogen": "N",
    "p": "P",
    "phosphorus": "P",
    "phosphorous": "P",
    "k": "K",
    "potassium": "K",
    "ph": "pH",
    "ph_value": "pH",
    "ec": "EC",
    "electrical_conductivity": "EC",
    "temp": "Temperature",
    "temperature": "Temperature",
    "humidity": "Moisture",
    "moisture": "Moisture",
    "soil_moisture": "Moisture",
    "oc": "OC",
    "organic_carbon": "OC",
    "soc": "OC",
    "om": "OM",
    "som": "OM",
    "organic_matter": "OM",
}


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize raw CSV column names to canonical sensor/chemistry names."""
    renamed = {}
    for col in df.columns:
        key = col.strip().lower().replace(" ", "_").replace("-", "_")
        if key in COLUMN_ALIASES:
            renamed[col] = COLUMN_ALIASES[key]
    return df.rename(columns=renamed).copy()


def derive_om_target(df: pd.DataFrame, factor: float = VAN_BEMMELEN_FACTOR) -> pd.Series:
    """Return %OM directly if present, or convert %OC -> %OM using factor (1.724)."""
    clean = standardize_column_names(df)
    if "OM" in clean.columns:
        return pd.to_numeric(clean["OM"], errors="coerce").clip(lower=0.0)
    if "OC" in clean.columns:
        oc = pd.to_numeric(clean["OC"], errors="coerce").clip(lower=0.0)
        return (oc * factor).rename("OM")
    raise ValueError("Input dataframe must contain either an 'OM' (%OM) or 'OC' (%OC) column.")


class SoilDomainCleaner(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Scikit-learn transformer that enforces physical sensor bounds before imputation.

    Values outside realistic agronomic ranges (e.g., transient pH=0.12 sensor glitches
    or negative NPK readings) are converted to NaN so downstream SimpleImputer handles
    them cleanly without leaking target information.
    """

    def __init__(self, bounds: dict[str, tuple[float, float]] | None = None):
        self.bounds = bounds

    def fit(self, X: pd.DataFrame, y=None):
        self.n_features_in_ = X.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        self._active_bounds_ = self.bounds if self.bounds is not None else DEFAULT_BOUNDS
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if col in self._active_bounds_:
                lo, hi = self._active_bounds_[col]
                invalid = (df[col] < lo) | (df[col] > hi)
                df.loc[invalid, col] = np.nan
        return df


class SoilInteractionEngineer(BaseEstimator, TransformerMixin):
    """Creates domain-grounded soil nutrient ratios and sensor interaction features.

    Supports both 5-feature Kaggle soil chemistry datasets (N, P, K, pH, EC) and full
    7-in-1 WiFi NPK sensor streams (adding Temperature and Moisture interactions).
    """

    def __init__(self, eps: float = 1e-3):
        self.eps = eps

    def fit(self, X: pd.DataFrame, y=None):
        self.n_features_in_ = X.shape[1]
        self.input_columns_ = list(X.columns) if isinstance(X, pd.DataFrame) else None
        if self.input_columns_ is not None:
            self.feature_names_in_ = np.asarray(self.input_columns_, dtype=object)
        return self

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return engineered feature names after interaction expansion."""
        if hasattr(self, "feature_names_out_"):
            return np.asarray(self.feature_names_out_, dtype=object)
        base = list(input_features) if input_features is not None else list(self.input_columns_ or [])
        return np.asarray(base, dtype=object)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.input_columns_)
        if {"N", "P", "K"}.issubset(df.columns):
            df["NPK_sum"] = df["N"] + df["P"] + df["K"]
            df["N_to_P"] = df["N"] / (df["P"].abs() + self.eps)
            df["N_to_K"] = df["N"] / (df["K"].abs() + self.eps)
        if {"EC", "pH"}.issubset(df.columns):
            df["EC_per_pH"] = df["EC"] / (df["pH"].abs() + self.eps)
        # 7-in-1 physical interactions: apparent EC shifts with water content
        if {"EC", "Moisture"}.issubset(df.columns):
            df["EC_x_Moisture"] = df["EC"] * df["Moisture"]
        if {"Temperature", "Moisture"}.issubset(df.columns):
            df["Temp_x_Moisture"] = df["Temperature"] * df["Moisture"]
        self.feature_names_out_ = list(df.columns)
        return df


def build_soil_om_pipeline(
    feature_columns: Iterable[str],
    n_estimators: int = 300,
    criterion: str = "squared_error",
    max_depth: int | None = None,
    min_samples_leaf: int = 2,
    random_state: int = 42,
) -> Pipeline:
    """Build the complete scikit-learn cleaning, preprocessing, and Random Forest Pipeline."""
    cols = list(feature_columns)

    numeric_preprocess = Pipeline(
        steps=[
            ("domain_cleaner", SoilDomainCleaner()),
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    column_stage = ColumnTransformer(
        transformers=[("soil_numeric", numeric_preprocess, cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    column_stage.set_output(transform="pandas")

    return Pipeline(
        steps=[
            ("clean_and_impute", column_stage),
            ("feature_engineering", SoilInteractionEngineer()),
            ("scaler", RobustScaler()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    criterion=criterion,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    max_features="sqrt",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


@dataclass(frozen=True)
class PredictionWithUncertainty:
    """Estimated %OM along with 95% tree-ensemble prediction interval."""

    om_pred: np.ndarray
    lower_95: np.ndarray
    upper_95: np.ndarray


def predict_om_with_uncertainty(
    fitted_pipeline: Pipeline, X: pd.DataFrame
) -> PredictionWithUncertainty:
    """Predict %OM and empirical 95% interval across Random Forest decision trees."""
    X_transformed = fitted_pipeline[:-1].transform(X)
    rf: RandomForestRegressor = fitted_pipeline.named_steps["model"]
    tree_preds = np.vstack([tree.predict(X_transformed) for tree in rf.estimators_])
    mean_pred = np.clip(tree_preds.mean(axis=0), 0.0, None)
    low_95 = np.clip(np.percentile(tree_preds, 2.5, axis=0), 0.0, None)
    high_95 = np.clip(np.percentile(tree_preds, 97.5, axis=0), 0.0, None)
    return PredictionWithUncertainty(om_pred=mean_pred, lower_95=low_95, upper_95=high_95)
