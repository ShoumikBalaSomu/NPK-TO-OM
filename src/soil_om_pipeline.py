"""End-to-end scikit-learn Pipeline for Soil Organic Matter (%OM) prediction.

Uses strictly RandomForestRegressor with domain-aware scikit-learn schema
normalization, sensor bounds cleaning, median imputation, interaction feature
engineering, and robust scaling. Supports training on 100% of secondary Kaggle
data and predicting %OM from any 7-in-1 NPK sensor input.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

# Conventional Van Bemmelen / USDA-ARS starting factor for SOC (%) -> SOM (%)
VAN_BEMMELEN_FACTOR: float = 1.724

KAGGLE_DATASET_SLUG: str = "rahuljaiswalonkaggle/soil-fertility-dataset"
DEFAULT_SECONDARY_CSV: Path = Path("data/dataset1.csv")
DEFAULT_MODEL_PATH: Path = Path("models/soil_om_rf_pipeline.joblib")
CANDIDATE_SENSOR_COLS: tuple[str, ...] = (
    "N",
    "P",
    "K",
    "pH",
    "EC",
    "Temperature",
    "Moisture",
)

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
        key = str(col).strip().lower().replace(" ", "_").replace("-", "_")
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


class SchemaStandardizer(BaseEstimator, TransformerMixin):
    """Normalizes raw 7-in-1 sensor or CSV column aliases inside the sklearn Pipeline."""

    def fit(self, X: pd.DataFrame, y=None):
        if isinstance(X, pd.DataFrame):
            self.n_features_in_ = X.shape[1]
            self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
            self._fallback_columns_ = list(X.columns)
        else:
            arr = np.asarray(X)
            self.n_features_in_ = arr.shape[1]
            self._fallback_columns_ = [f"x{i}" for i in range(arr.shape[1])]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = (
            X.copy()
            if isinstance(X, pd.DataFrame)
            else pd.DataFrame(X, columns=self._fallback_columns_)
        )
        standardized = standardize_column_names(frame)
        self.feature_names_out_ = list(standardized.columns)
        return standardized

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return canonical feature names after alias normalization."""
        if hasattr(self, "feature_names_out_"):
            return np.asarray(self.feature_names_out_, dtype=object)
        cols = list(input_features) if input_features is not None else list(self._fallback_columns_)
        return np.asarray(standardize_column_names(pd.DataFrame(columns=cols)).columns, dtype=object)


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
            ("standardize", SchemaStandardizer()),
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


def load_secondary_dataset(csv_path: Path | str = DEFAULT_SECONDARY_CSV) -> pd.DataFrame:
    """Load the Kaggle secondary dataset from disk, or download it via kagglehub."""
    local_path = Path(csv_path)
    if local_path.exists():
        return pd.read_csv(local_path)

    import kagglehub

    download_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET_SLUG))
    csv_files = sorted(download_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV file found inside {download_dir}")
    local_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_files[0])
    df.to_csv(local_path, index=False)
    return df


@dataclass(frozen=True)
class SecondaryTrainingReport:
    """Summary of held-out validation metrics and 100% secondary-data final fit."""

    total_samples: int
    feature_columns: tuple[str, ...]
    best_params: dict[str, Any]
    cv_rmse: float
    test_mae: float
    test_rmse: float
    test_r2: float
    test_bias: float
    pi95_coverage: float
    model_path: Path | None


def train_full_secondary_pipeline(
    csv_path: Path | str = DEFAULT_SECONDARY_CSV,
    model_out: Path | str | None = DEFAULT_MODEL_PATH,
    n_iter: int = 20,
    cv_splits: int = 5,
    random_state: int = 42,
) -> tuple[Pipeline, SecondaryTrainingReport]:
    """Evaluate via 5-fold CV + 80/20 split, then refit RandomForest on 100% of secondary data."""
    raw_df = load_secondary_dataset(csv_path)
    df = standardize_column_names(raw_df)
    df["OM"] = derive_om_target(df)
    df = df.dropna(subset=["OM"]).reset_index(drop=True)

    feature_cols = tuple(c for c in CANDIDATE_SENSOR_COLS if c in df.columns)
    if not feature_cols:
        raise ValueError("Secondary dataset does not contain any supported NPK/sensor columns.")

    X = df[list(feature_cols)]
    y = df["OM"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state
    )

    base_pipeline = build_soil_om_pipeline(feature_cols, random_state=random_state)
    param_distributions = {
        "model__criterion": ["squared_error", "absolute_error"],
        "model__n_estimators": [200, 300, 500],
        "model__max_depth": [None, 8, 12, 18],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", "log2", 0.8],
    }
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        estimator=base_pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=random_state,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)

    eval_pipe = search.best_estimator_
    eval_pred = predict_om_with_uncertainty(eval_pipe, X_test)

    # Refit the winning RandomForestRegressor pipeline on 100% of secondary data
    full_pipeline: Pipeline = clone(eval_pipe)
    full_pipeline.fit(X, y)

    saved_path: Path | None = None
    if model_out is not None:
        saved_path = Path(model_out)
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(full_pipeline, saved_path)

    report = SecondaryTrainingReport(
        total_samples=len(df),
        feature_columns=feature_cols,
        best_params=dict(search.best_params_),
        cv_rmse=float(-search.best_score_),
        test_mae=float(mean_absolute_error(y_test, eval_pred.om_pred)),
        test_rmse=float(np.sqrt(mean_squared_error(y_test, eval_pred.om_pred))),
        test_r2=float(r2_score(y_test, eval_pred.om_pred)),
        test_bias=float(np.mean(eval_pred.om_pred - y_test)),
        pi95_coverage=float(
            np.mean((y_test >= eval_pred.lower_95) & (y_test <= eval_pred.upper_95)) * 100.0
        ),
        model_path=saved_path,
    )
    return full_pipeline, report


def _coerce_sensor_dataframe(
    sensor_data: Mapping[str, Any] | Sequence[Mapping[str, Any]] | pd.DataFrame | Path | str,
) -> pd.DataFrame:
    """Convert a dict, list of dicts, CSV path, or DataFrame into a DataFrame."""
    if isinstance(sensor_data, (str, Path)):
        return pd.read_csv(Path(sensor_data))
    if isinstance(sensor_data, pd.DataFrame):
        return sensor_data.copy()
    if isinstance(sensor_data, Mapping):
        return pd.DataFrame([dict(sensor_data)])
    if isinstance(sensor_data, Sequence):
        return pd.DataFrame([dict(row) for row in sensor_data])
    raise TypeError(f"Unsupported sensor_data type: {type(sensor_data).__name__}")


def predict_7in1_om(
    model_or_path: Pipeline | Path | str,
    sensor_data: Mapping[str, Any] | Sequence[Mapping[str, Any]] | pd.DataFrame | Path | str,
) -> pd.DataFrame:
    """Predict %OM and 95% tree intervals from any 7-in-1 NPK sensor reading or CSV."""
    pipeline = (
        joblib.load(Path(model_or_path))
        if isinstance(model_or_path, (str, Path))
        else model_or_path
    )
    raw_frame = _coerce_sensor_dataframe(sensor_data)
    standardized = standardize_column_names(raw_frame)

    # Ensure every predictor expected by the trained ColumnTransformer exists (NaN if omitted)
    expected_cols = list(pipeline.named_steps["clean_and_impute"].transformers[0][2])
    for col in expected_cols:
        if col not in standardized.columns:
            standardized[col] = np.nan

    preds = predict_om_with_uncertainty(pipeline, standardized)
    output = raw_frame.copy()
    output["Predicted_%OM"] = np.round(preds.om_pred, 4)
    output["Lower_95%"] = np.round(preds.lower_95, 4)
    output["Upper_95%"] = np.round(preds.upper_95, 4)
    return output


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Random Forest on 100% of secondary data and predict %OM from 7-in-1 NPK."
    )
    parser.add_argument("--train", action="store_true", help="Train on 100% of secondary data.")
    parser.add_argument("--secondary-csv", default=str(DEFAULT_SECONDARY_CSV))
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--predict-csv", help="Predict %OM for all rows in a 7-in-1 sensor CSV.")
    parser.add_argument("--n", type=float, help="Nitrogen (mg/kg)")
    parser.add_argument("--p", type=float, help="Phosphorus (mg/kg)")
    parser.add_argument("--k", type=float, help="Potassium (mg/kg)")
    parser.add_argument("--ph", type=float, help="Soil pH")
    parser.add_argument("--ec", type=float, help="Electrical conductivity (mS/cm or dS/m)")
    parser.add_argument("--temp", type=float, default=np.nan, help="Soil temperature (C)")
    parser.add_argument("--moisture", type=float, default=np.nan, help="Soil moisture (%)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for training on full secondary data and predicting 7-in-1 %OM."""
    args = _build_cli_parser().parse_args(argv)
    model_path = Path(args.model_path)

    if args.train or not model_path.exists():
        pipeline, report = train_full_secondary_pipeline(
            csv_path=args.secondary_csv, model_out=model_path
        )
        print(
            f"Trained RandomForestRegressor on 100% of secondary data "
            f"({report.total_samples} samples, features={list(report.feature_columns)})."
        )
        print(
            f"Held-out metrics -> MAE={report.test_mae:.4f}, RMSE={report.test_rmse:.4f}, "
            f"R2={report.test_r2:.4f}, 95% PI Cov={report.pi95_coverage:.2f}%"
        )
    else:
        pipeline = joblib.load(model_path)

    if args.predict_csv:
        result = predict_7in1_om(pipeline, args.predict_csv)
        print(result.to_string(index=False))
        return 0

    if all(v is not None for v in (args.n, args.p, args.k, args.ph, args.ec)):
        sample = {
            "N": args.n,
            "P": args.p,
            "K": args.k,
            "pH": args.ph,
            "EC": args.ec,
            "Temperature": args.temp,
            "Moisture": args.moisture,
        }
        result = predict_7in1_om(pipeline, sample)
        print(result.to_string(index=False))
        return 0

    if not args.train:
        _build_cli_parser().print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
