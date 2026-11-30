"""Export fitted scikit-learn Random Forest Pipelines to compact edge JSON bundles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sklearn.pipeline import Pipeline

from src.soil_om_pipeline import DEFAULT_BOUNDS, atomic_write_text


def export_pipeline_to_json(
    fitted_pipeline: Pipeline,
    out_path: Path | str,
    profile_meta: dict[str, Any] | None = None,
    bounds: dict[str, tuple[float, float]] = DEFAULT_BOUNDS,
    precision: int = 5,
) -> Path:
    """Serialize a fitted soil Random Forest Pipeline into a compact browser JSON bundle."""
    col_stage = fitted_pipeline.named_steps["clean_and_impute"]
    num_pipe = col_stage.named_transformers_["soil_numeric"]
    feature_cols = list(col_stage.transformers[0][2])
    imputer = num_pipe.named_steps["imputer"]
    feat_eng = fitted_pipeline.named_steps["feature_engineering"]
    scaler = fitted_pipeline.named_steps["scaler"]
    rf = fitted_pipeline.named_steps["model"]

    engineered_names = list(feat_eng.get_feature_names_out())
    active_bounds = {
        col: [float(bounds[col][0]), float(bounds[col][1])]
        for col in feature_cols
        if col in bounds
    }

    trees = []
    for est in rf.estimators_:
        tree = est.tree_
        trees.append(
            {
                "cl": tree.children_left.tolist(),
                "cr": tree.children_right.tolist(),
                "f": tree.feature.tolist(),
                "th": [float(x) for x in tree.threshold],
                "v": [round(float(x), precision) for x in tree.value[:, 0, 0]],
            }
        )

    bundle = {
        "schema_version": 1,
        "profile": (profile_meta or {}).get("profile", "custom"),
        "label": (profile_meta or {}).get("label", "Soil %OM Random Forest"),
        "description": (profile_meta or {}).get("description", ""),
        "license": (profile_meta or {}).get("license", "MIT"),
        "feature_columns": feature_cols,
        "engineered_features": engineered_names,
        "include_extended": bool(getattr(feat_eng, "include_extended", False)),
        "eps": float(getattr(feat_eng, "eps", 1e-3)),
        "bounds": active_bounds,
        "imputer_medians": [float(x) for x in imputer.statistics_],
        "scaler_center": [float(x) for x in scaler.center_],
        "scaler_scale": [float(x) for x in scaler.scale_],
        "n_estimators": len(trees),
        "metrics": (profile_meta or {}).get("metrics", {}),
        "trees": trees,
    }

    dest = Path(out_path)
    atomic_write_text(dest, json.dumps(bundle, separators=(",", ":")))
    return dest
