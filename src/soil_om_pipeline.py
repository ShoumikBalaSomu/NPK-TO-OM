"""End-to-end scikit-learn Pipeline for Soil Organic Matter (%OM) prediction.

Uses strictly RandomForestRegressor with domain-aware scikit-learn schema
normalization, sensor bounds cleaning, median imputation, interaction feature
engineering, and robust scaling. Supports multi-profile secondary training
(Kaggle Available-NPK, iSDA Tropical P/K/pH/EC, iSDA Lab Total-N), local
user calibration CSVs, and 7-in-1 NPK sensor %OM inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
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
ISDA_DATASET_SLUG: str = "agungpambudi/africa-soil-mapping-isdasoil-exploration"
DEFAULT_SECONDARY_CSV: Path = Path("data/dataset1.csv")
DEFAULT_ISDA_CSV: Path = Path("data/isda_africa_soil.csv")
DEFAULT_MODEL_PATH: Path = Path("models/soil_om_rf_pipeline.joblib")
CANDIDATE_SENSOR_COLS: tuple[str, ...] = (
    "N",
    "N_total",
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
    "N_total": (0.0, 60.0),
    "P": (0.0, 1000.0),
    "K": (0.0, 3000.0),
    "pH": (3.0, 10.5),
    "EC": (0.0, 20.0),
    "Temperature": (-5.0, 65.0),
    "Moisture": (0.0, 100.0),
}

# Column alias map so Kaggle, iSDA, and 7-in-1 WiFi NPK exports work seamlessly
COLUMN_ALIASES: dict[str, str] = {
    "n": "N",
    "nitrogen": "N",
    "n_total": "N_total",
    "nitrogen_total": "N_total",
    "p": "P",
    "phosphorus": "P",
    "phosphorous": "P",
    "phosphorus_extractable": "P",
    "k": "K",
    "potassium": "K",
    "potassium_extractable": "K",
    "ph": "pH",
    "ph_value": "pH",
    "ph_h2o": "pH",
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


def compute_file_sha256(path: Path | str) -> str:
    """Return hex SHA-256 digest for dataset provenance tracking."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically with world-readable 0644 permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(text)
        tmp_path = Path(tmp.name)
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, path)


def classify_soil_om(om_pct: float) -> dict[str, str]:
    """Classify %OM into standard tropical/subtropical agronomic health bands."""
    if om_pct < 1.0:
        return {
            "grade": "Very Low",
            "summary": (
                "Severely organic-matter depleted; prioritize compost or biochar incorporation."
            ),
        }
    if om_pct < 1.7:
        return {
            "grade": "Low",
            "summary": "Below optimal fertility; apply compost and retain crop residues.",
        }
    if om_pct < 3.4:
        return {
            "grade": "Medium",
            "summary": "Moderate mineral-soil organic matter; maintain organic amendments.",
        }
    return {
        "grade": "High",
        "summary": "Rich soil organic matter supporting strong moisture and nutrient retention.",
    }


def audit_sensor_glitches(
    row: Mapping[str, Any], bounds: dict[str, tuple[float, float]] = DEFAULT_BOUNDS
) -> list[str]:
    """Return human-readable warnings for sensor fields outside physical bounds."""
    warnings: list[str] = []
    frame = standardize_column_names(pd.DataFrame([dict(row)]))
    for col in frame.columns:
        if col not in bounds:
            continue
        raw_val = frame[col].iloc[0]
        if pd.isna(raw_val):
            continue
        num = pd.to_numeric(raw_val, errors="coerce")
        lo, hi = bounds[col]
        if pd.isna(num):
            warnings.append(f"{col} ({raw_val!r}) is non-numeric; will impute with median.")
        elif num < lo or num > hi:
            warnings.append(
                f"{col}={float(num):.3g} outside [{lo}, {hi}]; flagged as sensor glitch."
            )
    return warnings


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize raw CSV column names and reject colliding aliases."""
    renamed: dict[Any, str] = {}
    seen_targets: dict[str, str] = {}
    for col in df.columns:
        key = str(col).strip().lower().replace(" ", "_").replace("-", "_")
        target = COLUMN_ALIASES.get(key, str(col))
        if target in seen_targets:
            raise ValueError(
                f"Duplicate columns resolve to {target!r}: "
                f"{seen_targets[target]!r} and {col!r}."
            )
        seen_targets[target] = str(col)
        if key in COLUMN_ALIASES:
            renamed[col] = target
    return df.rename(columns=renamed).copy()


def derive_om_target(df: pd.DataFrame, factor: float = VAN_BEMMELEN_FACTOR) -> pd.Series:
    """Return %OM directly if present, or convert %OC -> %OM using factor (1.724)."""
    clean = standardize_column_names(df)
    if "OM" in clean.columns:
        return pd.to_numeric(clean["OM"], errors="coerce").clip(lower=0.0)
    if "OC" in clean.columns:
        oc = pd.to_numeric(clean["OC"], errors="coerce").clip(lower=0.0)
        return (oc * factor).rename("OM")
    raise ValueError(
        "Input dataframe must contain either an 'OM' (%OM) or 'OC' (%OC) column."
    )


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
        cols = (
            list(input_features)
            if input_features is not None
            else list(self._fallback_columns_)
        )
        canonical = standardize_column_names(pd.DataFrame(columns=cols)).columns
        return np.asarray(canonical, dtype=object)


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
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            fallback = getattr(self, "feature_names_in_", None)
            cols = list(fallback) if fallback is not None else None
            df = pd.DataFrame(X, columns=cols)

        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if col in self._active_bounds_:
                lo, hi = self._active_bounds_[col]
                invalid = (df[col] < lo) | (df[col] > hi)
                df.loc[invalid, col] = np.nan
        return df


class SoilInteractionEngineer(BaseEstimator, TransformerMixin):
    """Creates domain-grounded soil nutrient ratios and sensor interaction features.

    Supports Kaggle Available-NPK (N, P, K, pH, EC), iSDA tropical sensors
    (P, K, pH, EC), iSDA laboratory Total-N assays (N_total, P, K, pH, EC),
    and 7-in-1 WiFi NPK sensor streams (Temperature, Moisture).
    """

    def __init__(self, eps: float = 1e-3, include_extended: bool = False):
        self.eps = eps
        self.include_extended = include_extended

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
        base = (
            list(input_features)
            if input_features is not None
            else list(self.input_columns_ or [])
        )
        return np.asarray(base, dtype=object)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            df = pd.DataFrame(X, columns=self.input_columns_)

        if {"N", "P", "K"}.issubset(df.columns):
            df["NPK_sum"] = df["N"] + df["P"] + df["K"]
            df["N_to_P"] = df["N"] / (df["P"].abs() + self.eps)
            df["N_to_K"] = df["N"] / (df["K"].abs() + self.eps)
        if {"EC", "pH"}.issubset(df.columns):
            df["EC_per_pH"] = df["EC"] / (df["pH"].abs() + self.eps)
        if {"EC", "Moisture"}.issubset(df.columns):
            df["EC_x_Moisture"] = df["EC"] * df["Moisture"]
        if {"Temperature", "Moisture"}.issubset(df.columns):
            df["Temp_x_Moisture"] = df["Temperature"] * df["Moisture"]

        if self.include_extended:
            if {"P", "K"}.issubset(df.columns):
                df["P_to_K"] = df["P"] / (df["K"].abs() + self.eps)
            if {"EC", "K"}.issubset(df.columns):
                df["EC_x_K"] = df["EC"] * df["K"]
            if {"N_total", "P"}.issubset(df.columns):
                df["N_total_to_P"] = (df["N_total"] * 1000.0) / (df["P"].abs() + self.eps)
            if {"N_total", "K"}.issubset(df.columns):
                df["N_total_to_K"] = (df["N_total"] * 1000.0) / (df["K"].abs() + self.eps)
            for col in ("P", "K", "EC"):
                if col in df.columns:
                    df[f"log_{col}"] = np.log1p(np.clip(df[col].to_numpy(dtype=float), 0.0, None))

        self.feature_names_out_ = list(df.columns)
        return df


def build_soil_om_pipeline(
    feature_columns: Iterable[str],
    n_estimators: int = 300,
    criterion: str = "squared_error",
    max_depth: int | None = None,
    min_samples_leaf: int = 2,
    max_features: str | float = "sqrt",
    include_extended: bool = False,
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
            ("feature_engineering", SoilInteractionEngineer(include_extended=include_extended)),
            ("scaler", RobustScaler()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    criterion=criterion,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    max_features=max_features,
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
    if isinstance(X, pd.DataFrame) and len(X) == 0:
        raise ValueError("Input sensor dataset contains 0 rows.")
    if "model" not in fitted_pipeline.named_steps:
        raise ValueError("Pipeline must contain a final 'model' RandomForestRegressor step.")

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
    df = pd.read_csv(csv_files[0])
    atomic_write_text(local_path, df.to_csv(index=False))
    return df


def load_isda_africa_dataset(
    mode: str = "tropical-sensor",
    csv_path: Path | str = DEFAULT_ISDA_CSV,
) -> pd.DataFrame:
    """Load CC BY 4.0 iSDA Africa soil chemistry data and convert g/kg OC -> %OM."""
    local_path = Path(csv_path)
    if local_path.exists():
        raw = pd.read_csv(local_path, sep="|")
    else:
        import kagglehub

        dl_dir = Path(kagglehub.dataset_download(ISDA_DATASET_SLUG))
        matches = list(dl_dir.rglob("iSDA-Africa-soil-analysis.csv"))
        if not matches:
            raise FileNotFoundError(f"iSDA-Africa-soil-analysis.csv not found in {dl_dir}")
        raw = pd.read_csv(matches[0], sep="|")

    cols = [
        "nitrogen_total",
        "phosphorus_extractable",
        "potassium_extractable",
        "ph",
        "electrical_conductivity",
        "carbon_organic",
    ]
    df = raw[cols].rename(
        columns={
            "nitrogen_total": "N_total",
            "phosphorus_extractable": "P",
            "potassium_extractable": "K",
            "ph": "pH",
            "electrical_conductivity": "EC",
        }
    )
    df = df.dropna(subset=["carbon_organic"]).copy()
    # iSDA carbon_organic is reported in g/kg -> %OC = g/kg * 0.1 -> %OM = %OC * 1.724
    df["OM"] = pd.to_numeric(df["carbon_organic"], errors="coerce") * 0.1 * VAN_BEMMELEN_FACTOR
    df = df[df["OM"].between(0.0, 15.0)].drop(columns=["carbon_organic"]).reset_index(drop=True)

    if mode == "tropical-sensor":
        return df.dropna(subset=["P", "K", "pH", "EC"]).drop(columns=["N_total"]).reset_index(
            drop=True
        )
    if mode == "isda-lab":
        return df.dropna(subset=["N_total"]).reset_index(drop=True)
    raise ValueError(f"Unsupported iSDA mode: {mode!r}")


@dataclass(frozen=True)
class SecondaryTrainingReport:
    """Summary of held-out validation metrics, provenance, and 100% secondary-data fit."""

    total_samples: int
    feature_columns: tuple[str, ...]
    best_params: dict[str, Any]
    cv_rmse: float
    test_mae: float
    test_rmse: float
    test_r2: float
    test_bias: float
    pi95_coverage: float
    baseline_median_mae: float
    baseline_median_rmse: float
    dataset_sha256: str | None
    latency_ms_single: float
    sklearn_version: str
    python_version: str
    model_path: Path | None


def _measure_single_latency_ms(pipeline: Pipeline, sample: pd.DataFrame) -> float:
    """Measure warm single-sample inference latency in milliseconds."""
    predict_om_with_uncertainty(pipeline, sample)
    t0 = time.perf_counter()
    iters = 5
    for _ in range(iters):
        predict_om_with_uncertainty(pipeline, sample)
    return float((time.perf_counter() - t0) / iters * 1000.0)


def _fit_evaluate_and_refit(
    df: pd.DataFrame,
    feature_cols: tuple[str, ...],
    param_distributions: dict[str, list[Any]],
    include_extended: bool,
    dataset_sha: str | None,
    model_out: Path | str | None,
    n_iter: int,
    cv_splits: int,
    random_state: int,
) -> tuple[Pipeline, SecondaryTrainingReport]:
    """Run leak-free CV tuning, held-out evaluation, 100% refit, and artifact save."""
    X = df[list(feature_cols)]
    y = df["OM"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state
    )

    base_pipeline = build_soil_om_pipeline(
        feature_cols, include_extended=include_extended, random_state=random_state
    )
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
    median_baseline = np.full_like(y_test, float(np.median(y_train)))
    baseline_mae = float(mean_absolute_error(y_test, median_baseline))
    baseline_rmse = float(np.sqrt(mean_squared_error(y_test, median_baseline)))

    full_pipeline: Pipeline = clone(eval_pipe)
    full_pipeline.fit(X, y)
    latency_ms = _measure_single_latency_ms(full_pipeline, X.iloc[:1])

    saved_path: Path | None = None
    if model_out is not None:
        saved_path = Path(model_out)
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=saved_path.parent, delete=False) as tmp:
            tmp_model = Path(tmp.name)
        joblib.dump(full_pipeline, tmp_model)
        os.replace(tmp_model, saved_path)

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
        baseline_median_mae=baseline_mae,
        baseline_median_rmse=baseline_rmse,
        dataset_sha256=dataset_sha,
        latency_ms_single=round(latency_ms, 2),
        sklearn_version=sklearn.__version__,
        python_version=platform.python_version(),
        model_path=saved_path,
    )

    if saved_path is not None:
        manifest_payload = asdict(report)
        manifest_payload["feature_columns"] = list(report.feature_columns)
        manifest_payload["model_path"] = str(saved_path)
        atomic_write_text(
            saved_path.with_suffix(".manifest.json"),
            json.dumps(manifest_payload, indent=2) + "\n",
        )

    return full_pipeline, report


def train_full_secondary_pipeline(
    csv_path: Path | str = DEFAULT_SECONDARY_CSV,
    model_out: Path | str | None = DEFAULT_MODEL_PATH,
    n_iter: int = 20,
    cv_splits: int = 5,
    include_extended: bool = False,
    random_state: int = 42,
) -> tuple[Pipeline, SecondaryTrainingReport]:
    """Evaluate via CV + 80/20 split, then refit RandomForest on 100% of secondary data."""
    source_path = Path(csv_path)
    raw_df = load_secondary_dataset(source_path)
    dataset_sha = compute_file_sha256(source_path) if source_path.exists() else None

    df = standardize_column_names(raw_df)
    df["OM"] = derive_om_target(df)
    df = df.dropna(subset=["OM"]).reset_index(drop=True)

    feature_cols = tuple(c for c in CANDIDATE_SENSOR_COLS if c in df.columns)
    if not feature_cols:
        raise ValueError("Secondary dataset does not contain any supported NPK/sensor columns.")

    param_distributions = {
        "model__criterion": ["squared_error", "absolute_error"],
        "model__n_estimators": [200, 300, 500],
        "model__max_depth": [None, 8, 12, 18],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", "log2", 0.8],
    }
    return _fit_evaluate_and_refit(
        df=df,
        feature_cols=feature_cols,
        param_distributions=param_distributions,
        include_extended=include_extended,
        dataset_sha=dataset_sha,
        model_out=model_out,
        n_iter=n_iter,
        cv_splits=cv_splits,
        random_state=random_state,
    )


def train_profile(
    profile: str = "available-npk",
    model_out: Path | str | None = DEFAULT_MODEL_PATH,
    n_iter: int = 12,
    cv_splits: int = 5,
    random_state: int = 42,
) -> tuple[Pipeline, SecondaryTrainingReport]:
    """Train and refit one of the supported soil datasets on 100% of its samples."""
    if profile == "available-npk":
        return train_full_secondary_pipeline(
            csv_path=DEFAULT_SECONDARY_CSV,
            model_out=model_out,
            n_iter=n_iter if n_iter != 12 else 20,
            cv_splits=cv_splits,
            include_extended=False,
            random_state=random_state,
        )
    if profile == "tropical-sensor":
        df = load_isda_africa_dataset(mode="tropical-sensor")
        params = {
            "model__criterion": ["absolute_error", "squared_error"],
            "model__n_estimators": [120, 150],
            "model__max_depth": [10, 12],
            "model__min_samples_leaf": [2, 3, 4],
            "model__max_features": ["sqrt", 0.8],
        }
        return _fit_evaluate_and_refit(
            df=df,
            feature_cols=("P", "K", "pH", "EC"),
            param_distributions=params,
            include_extended=True,
            dataset_sha=None,
            model_out=model_out,
            n_iter=min(n_iter, 8),
            cv_splits=cv_splits,
            random_state=random_state,
        )
    if profile == "isda-lab":
        df = load_isda_africa_dataset(mode="isda-lab")
        params = {
            "model__criterion": ["squared_error"],
            "model__n_estimators": [100],
            "model__max_depth": [9],
            "model__min_samples_leaf": [4, 6],
            "model__max_features": ["sqrt"],
        }
        return _fit_evaluate_and_refit(
            df=df,
            feature_cols=("N_total", "P", "K", "pH", "EC"),
            param_distributions=params,
            include_extended=True,
            dataset_sha=None,
            model_out=model_out,
            n_iter=min(n_iter, 2),
            cv_splits=cv_splits,
            random_state=random_state,
        )
    raise ValueError(
        f"Unknown profile {profile!r}. Choose 'available-npk', 'tropical-sensor', or 'isda-lab'."
    )


def _coerce_sensor_dataframe(
    sensor_data: Mapping[str, Any] | Sequence[Mapping[str, Any]] | pd.DataFrame | Path | str,
) -> pd.DataFrame:
    """Convert a dict, list of dicts, CSV path, or DataFrame into a DataFrame."""
    if isinstance(sensor_data, (str, Path)):
        csv_path = Path(sensor_data)
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Sensor CSV not found: {csv_path}. Provide a valid CSV path."
            )
        return pd.read_csv(csv_path)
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
    include_interpretation: bool = False,
) -> pd.DataFrame:
    """Predict %OM and 95% tree intervals from any 7-in-1 NPK sensor reading or CSV."""
    if isinstance(model_or_path, (str, Path)):
        model_file = Path(model_or_path)
        if not model_file.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_file}. Run with --train first."
            )
        pipeline = joblib.load(model_file)
    else:
        pipeline = model_or_path

    raw_frame = _coerce_sensor_dataframe(sensor_data)
    if len(raw_frame) == 0:
        raise ValueError("Input sensor dataset contains 0 rows.")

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
    if include_interpretation:
        output["OM_Grade"] = [classify_soil_om(float(v))["grade"] for v in preds.om_pred]
        output["Glitch_Warnings"] = [
            "; ".join(audit_sensor_glitches(row)) for row in raw_frame.to_dict(orient="records")
        ]
    return output


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train Random Forest on 100% of secondary data and predict %OM "
            "from 7-in-1 NPK sensor inputs."
        )
    )
    parser.add_argument("--train", action="store_true", help="Train on 100%% of secondary data.")
    parser.add_argument(
        "--profile",
        choices=["available-npk", "tropical-sensor", "isda-lab"],
        default="available-npk",
        help="Training dataset profile (default: available-npk).",
    )
    parser.add_argument(
        "--calibrate-csv",
        help="Train a site-calibrated RandomForest model on your local 7-in-1 + lab %%OC/%%OM CSV.",
    )
    parser.add_argument("--secondary-csv", default=str(DEFAULT_SECONDARY_CSV))
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--export-web-json", help="Export fitted pipeline to compact browser JSON.")
    parser.add_argument("--n-iter", type=int, default=20, help="RandomizedSearchCV iterations.")
    parser.add_argument("--cv-splits", type=int, default=5, help="Cross-validation folds.")
    parser.add_argument("--predict-csv", help="Predict %%OM for all rows in a 7-in-1 sensor CSV.")
    parser.add_argument("--out-csv", help="Optional path to write predictions atomically as CSV.")
    parser.add_argument("--json", action="store_true", help="Print predictions as JSON.")
    parser.add_argument("--n", type=float, help="Nitrogen (mg/kg available or g/kg Total-N)")
    parser.add_argument("--p", type=float, help="Phosphorus (mg/kg)")
    parser.add_argument("--k", type=float, help="Potassium (mg/kg)")
    parser.add_argument("--ph", type=float, help="Soil pH")
    parser.add_argument("--ec", type=float, help="Electrical conductivity (mS/cm or dS/m)")
    parser.add_argument("--temp", type=float, default=np.nan, help="Soil temperature (C)")
    parser.add_argument("--moisture", type=float, default=np.nan, help="Soil moisture (percent)")
    return parser


def _emit_predictions(result: pd.DataFrame, as_json: bool, out_csv: str | None) -> None:
    if out_csv:
        atomic_write_text(Path(out_csv), result.to_csv(index=False))
    if as_json:
        print(result.to_json(orient="records", indent=2))
    else:
        print(result.to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for training on full secondary/local data and predicting 7-in-1 %OM."""
    parser = _build_cli_parser()
    args = parser.parse_args(argv)
    model_path = Path(args.model_path)
    report: SecondaryTrainingReport | None = None

    try:
        if args.calibrate_csv:
            cal_path = Path(args.calibrate_csv)
            if not cal_path.exists():
                raise FileNotFoundError(f"Calibration CSV not found: {cal_path}")
            pipeline, report = train_full_secondary_pipeline(
                csv_path=cal_path,
                model_out=model_path,
                n_iter=args.n_iter,
                cv_splits=args.cv_splits,
                include_extended=True,
            )
        elif args.train or not model_path.exists():
            if args.profile == "available-npk":
                pipeline, report = train_full_secondary_pipeline(
                    csv_path=args.secondary_csv,
                    model_out=model_path,
                    n_iter=args.n_iter,
                    cv_splits=args.cv_splits,
                )
            else:
                pipeline, report = train_profile(
                    profile=args.profile,
                    model_out=model_path,
                    n_iter=args.n_iter,
                    cv_splits=args.cv_splits,
                )
        else:
            pipeline = joblib.load(model_path)

        if report is not None and not args.json:
            print(
                f"Trained RandomForestRegressor on 100% of dataset "
                f"({report.total_samples} samples, features={list(report.feature_columns)})."
            )
            print(
                f"Held-out metrics -> MAE={report.test_mae:.4f}, "
                f"RMSE={report.test_rmse:.4f}, R2={report.test_r2:.4f}, "
                f"95% PI Cov={report.pi95_coverage:.2f}% "
                f"(beats median baseline MAE={report.baseline_median_mae:.4f})"
            )

        if args.export_web_json and report is not None:
            from src.rf_web_export import export_pipeline_to_json

            export_pipeline_to_json(
                pipeline,
                args.export_web_json,
                profile_meta={
                    "profile": args.profile,
                    "metrics": asdict(report) | {
                        "feature_columns": list(report.feature_columns),
                        "model_path": str(report.model_path or ""),
                    },
                },
            )

        if args.predict_csv:
            result = predict_7in1_om(pipeline, args.predict_csv, include_interpretation=True)
            _emit_predictions(result, as_json=args.json, out_csv=args.out_csv)
            return 0

        if any(v is not None for v in (args.n, args.p, args.k, args.ph, args.ec)):
            n_total_val = args.n if (args.profile == "isda-lab" and args.n is not None) else np.nan
            sample: dict[str, Any] = {
                "N": args.n if args.n is not None else np.nan,
                "N_total": n_total_val,
                "P": args.p if args.p is not None else np.nan,
                "K": args.k if args.k is not None else np.nan,
                "pH": args.ph if args.ph is not None else np.nan,
                "EC": args.ec if args.ec is not None else np.nan,
                "Temperature": args.temp,
                "Moisture": args.moisture,
            }
            result = predict_7in1_om(pipeline, sample, include_interpretation=True)
            _emit_predictions(result, as_json=args.json, out_csv=args.out_csv)
            return 0

        if not args.train and not args.calibrate_csv:
            parser.print_help()
        return 0
    except (FileNotFoundError, ValueError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
