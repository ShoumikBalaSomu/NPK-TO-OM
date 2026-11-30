"""Automated Software Quality Management (SQM) tests for the %OM Random Forest Pipeline."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from src.soil_om_pipeline import (
    VAN_BEMMELEN_FACTOR,
    SoilDomainCleaner,
    SoilInteractionEngineer,
    build_soil_om_pipeline,
    derive_om_target,
    predict_7in1_om,
    predict_om_with_uncertainty,
    standardize_column_names,
    train_full_secondary_pipeline,
)


def _sample_training_frame(n_rows: int = 80) -> pd.DataFrame:
    """Deterministic agronomic fixture mirroring Kaggle + 7-in-1 sensor schema."""
    rng = np.random.default_rng(42)
    n = rng.uniform(10, 350, n_rows)
    p = rng.uniform(5, 120, n_rows)
    k = rng.uniform(20, 600, n_rows)
    ph = rng.uniform(5.2, 8.2, n_rows)
    ec = rng.uniform(0.1, 1.5, n_rows)
    temp = rng.uniform(20.0, 32.0, n_rows)
    moist = rng.uniform(25.0, 95.0, n_rows)
    oc = np.clip(0.35 + 0.002 * n + 0.003 * p + 0.35 * ec + rng.normal(0, 0.08, n_rows), 0.1, 4.5)
    return pd.DataFrame(
        {
            "N": n,
            "P": p,
            "K": k,
            "pH": ph,
            "EC": ec,
            "Temperature": temp,
            "Moisture": moist,
            "OC": oc,
        }
    )


def test_column_standardization_and_om_conversion():
    raw = pd.DataFrame({"nitrogen": [20], "ph": [7.1], "ec": [0.3], "oc": [1.0]})
    norm = standardize_column_names(raw)
    assert {"N", "pH", "EC", "OC"}.issubset(norm.columns)
    om = derive_om_target(raw)
    assert pytest.approx(om.iloc[0], rel=1e-4) == VAN_BEMMELEN_FACTOR


def test_domain_cleaner_flags_sensor_glitches():
    # Reproduces the real Phase-I Cumilla 2 pH=0.12 display glitch and negative NPK
    dirty = pd.DataFrame({"N": [-5.0, 25.0], "pH": [0.12, 7.12], "EC": [0.2, 99.0]})
    cleaner = SoilDomainCleaner().fit(dirty)
    cleaned = cleaner.transform(dirty)
    assert np.isnan(cleaned.loc[0, "N"])
    assert np.isnan(cleaned.loc[0, "pH"])
    assert np.isnan(cleaned.loc[1, "EC"])
    assert cleaned.loc[1, "pH"] == pytest.approx(7.12)


def test_interaction_engineer_creates_7in1_features():
    df = _sample_training_frame(5).drop(columns=["OC"])
    eng = SoilInteractionEngineer().fit(df)
    out = eng.transform(df)
    for col in ("NPK_sum", "N_to_P", "N_to_K", "EC_per_pH", "EC_x_Moisture", "Temp_x_Moisture"):
        assert col in out.columns


def test_full_random_forest_pipeline_handles_missing_and_serializes(tmp_path: Path):
    df = _sample_training_frame(80)
    features = ["N", "P", "K", "pH", "EC", "Temperature", "Moisture"]
    X = df[features].copy()
    y = derive_om_target(df).values

    # Inject missing values & sensor glitches into training & inference inputs
    X.loc[0, "pH"] = 0.12  # glitch
    X.loc[1, "EC"] = np.nan

    pipe = build_soil_om_pipeline(features, n_estimators=40, random_state=42)
    assert isinstance(pipe.named_steps["model"], RandomForestRegressor)

    pipe.fit(X, y)
    pred = predict_om_with_uncertainty(pipe, X.iloc[:5])
    assert pred.om_pred.shape == (5,)
    assert np.all(pred.om_pred >= 0.0)
    assert np.all(pred.lower_95 <= pred.upper_95)

    # Verify joblib round-trip
    out_file = tmp_path / "rf_pipe.joblib"
    joblib.dump(pipe, out_file)
    loaded = joblib.load(out_file)
    np.testing.assert_allclose(loaded.predict(X.iloc[:5]), pipe.predict(X.iloc[:5]))


def test_phase1_baseline_csv_exists_and_is_valid():
    csv_path = Path("data/phase1_baseline_npk7in1.csv")
    assert csv_path.exists()
    field_df = pd.read_csv(csv_path)
    assert len(field_df) == 5
    cumilla2 = field_df.loc[field_df["Location"] == "Cumilla 2", "pH"].iloc[0]
    assert cumilla2 == pytest.approx(7.12)


def test_pipeline_supports_absolute_error_and_feature_names_out():
    df = _sample_training_frame(40)
    features = ["N", "P", "K", "pH", "EC"]
    pipe = build_soil_om_pipeline(
        features, n_estimators=20, criterion="absolute_error", random_state=42
    )
    pipe.fit(df[features], derive_om_target(df).values)
    names = pipe.named_steps["feature_engineering"].get_feature_names_out()
    assert list(names) == ["N", "P", "K", "pH", "EC", "NPK_sum", "N_to_P", "N_to_K", "EC_per_pH"]


def test_predict_7in1_om_accepts_aliased_columns_dicts_and_csv(tmp_path: Path):
    df = _sample_training_frame(60)
    pipe = build_soil_om_pipeline(["N", "P", "K", "pH", "EC"], n_estimators=20, random_state=42)
    pipe.fit(df[["N", "P", "K", "pH", "EC"]], derive_om_target(df).values)

    # Single 7-in-1 sensor dict with Temperature, Moisture, Salinity, and raw pH=0.12 glitch
    single = predict_7in1_om(
        pipe,
        {
            "Location": "Cumilla 2 Glitch",
            "temp": 25.3,
            "humidity": 100.0,
            "ec": 0.20,
            "Salinity": 0.191,
            "ph_value": 0.12,
            "nitrogen": 15,
            "phosphorous": 21,
            "potassium": 53,
        },
    )
    assert len(single) == 1
    assert 0.0 <= single["Lower_95%"].iloc[0] <= single["Predicted_%OM"].iloc[0]
    assert single["Predicted_%OM"].iloc[0] <= single["Upper_95%"].iloc[0]

    # Direct Phase-I 7-in-1 CSV prediction
    csv_preds = predict_7in1_om(pipe, Path("data/phase1_baseline_npk7in1.csv"))
    assert len(csv_preds) == 5
    assert {"Predicted_%OM", "Lower_95%", "Upper_95%"}.issubset(csv_preds.columns)

    # Missing sensor field (EC omitted) still predicts cleanly via pipeline median imputer
    partial = predict_7in1_om(pipe, {"N": 20, "P": 30, "K": 60, "pH": 7.2})
    assert np.isfinite(partial["Predicted_%OM"].iloc[0])


def test_train_full_secondary_pipeline_refits_on_all_rows(tmp_path: Path):
    secondary_csv = tmp_path / "secondary.csv"
    _sample_training_frame(30)[["N", "P", "K", "pH", "EC", "OC"]].to_csv(secondary_csv, index=False)
    model_path = tmp_path / "rf_full.joblib"

    full_pipe, report = train_full_secondary_pipeline(
        csv_path=secondary_csv, model_out=model_path, n_iter=1, cv_splits=2, random_state=42
    )
    assert report.total_samples == 30
    assert report.feature_columns == ("N", "P", "K", "pH", "EC")
    assert model_path.exists()
    assert isinstance(full_pipe.named_steps["model"], RandomForestRegressor)
    out = predict_7in1_om(model_path, Path("data/phase1_baseline_npk7in1.csv"))
    assert len(out) == 5


def test_standardize_rejects_colliding_column_aliases():
    colliding = pd.DataFrame({"N": [15], "nitrogen": [20], "P": [21], "K": [53], "pH": [7.1]})
    with pytest.raises(ValueError, match="Duplicate"):
        standardize_column_names(colliding)


def test_predict_7in1_om_rejects_empty_input():
    df = _sample_training_frame(30)
    pipe = build_soil_om_pipeline(["N", "P", "K", "pH", "EC"], n_estimators=10, random_state=42)
    pipe.fit(df[["N", "P", "K", "pH", "EC"]], derive_om_target(df).values)
    empty = pd.DataFrame(columns=["N", "P", "K", "pH", "EC"])
    with pytest.raises(ValueError, match="0 rows"):
        predict_7in1_om(pipe, empty)


def test_domain_cleaner_handles_numpy_array_with_bounds():
    df = pd.DataFrame({"N": [10.0, 20.0], "pH": [7.0, 7.5]})
    cleaner = SoilDomainCleaner().fit(df)
    cleaned = cleaner.transform(np.array([[10.0, 0.12], [-5.0, 7.2]]))
    assert np.isnan(cleaned.iloc[0, 1])
    assert np.isnan(cleaned.iloc[1, 0])
    assert cleaned.iloc[1, 1] == pytest.approx(7.2)


def test_cli_json_and_missing_file_error_handling(tmp_path: Path, capsys):
    from src.soil_om_pipeline import main

    secondary_csv = tmp_path / "secondary.csv"
    _sample_training_frame(30)[["N", "P", "K", "pH", "EC", "OC"]].to_csv(secondary_csv, index=False)
    model_path = tmp_path / "rf_full.joblib"
    out_csv = tmp_path / "preds.csv"

    rc = main(
        [
            "--train",
            "--secondary-csv",
            str(secondary_csv),
            "--model-path",
            str(model_path),
            "--n-iter",
            "1",
            "--cv-splits",
            "2",
            "--predict-csv",
            "data/phase1_baseline_npk7in1.csv",
            "--out-csv",
            str(out_csv),
            "--json",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    import json

    payload = json.loads(captured.out)
    assert len(payload) == 5
    assert "Predicted_%OM" in payload[0]
    assert out_csv.exists()
    manifest_path = model_path.with_suffix(".manifest.json")
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "dataset_sha256" in manifest and "latency_ms_single" in manifest

    rc_err = main(["--model-path", str(model_path), "--predict-csv", str(tmp_path / "nope.csv")])
    assert rc_err == 2


def test_cli_help_renders_without_format_error():
    from src.soil_om_pipeline import _build_cli_parser

    help_text = _build_cli_parser().format_help()
    assert "%OM" in help_text


def test_extended_interactions_and_soil_om_classification():
    from src.soil_om_pipeline import audit_sensor_glitches, classify_soil_om

    df = _sample_training_frame(40)
    cols = ["N", "P", "K", "pH", "EC"]
    pipe = build_soil_om_pipeline(
        cols, n_estimators=15, include_extended=True, random_state=42
    )
    pipe.fit(df[cols], derive_om_target(df).values)
    names = list(pipe.named_steps["feature_engineering"].get_feature_names_out())
    for expected in ("P_to_K", "EC_x_K", "log_P", "log_K", "log_EC"):
        assert expected in names

    assert classify_soil_om(0.85)["grade"] == "Very Low"
    assert classify_soil_om(1.35)["grade"] == "Low"
    assert classify_soil_om(2.40)["grade"] == "Medium"
    assert classify_soil_om(4.10)["grade"] == "High"

    glitches = audit_sensor_glitches({"N": -2, "pH": 0.12, "EC": 0.4})
    assert any("pH" in g for g in glitches)
    assert any("N" in g for g in glitches)


def test_web_export_and_js_engine_match_sklearn_exact(tmp_path: Path):
    import json
    import shutil
    import subprocess

    from src.rf_web_export import export_pipeline_to_json

    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("Node.js not installed")

    df = _sample_training_frame(60)
    cols = ["P", "K", "pH", "EC"]
    pipe = build_soil_om_pipeline(
        cols, n_estimators=25, max_depth=8, include_extended=True, random_state=42
    )
    pipe.fit(df[cols], derive_om_target(df).values)

    bundle_path = tmp_path / "tropical_test.json"
    export_pipeline_to_json(
        pipe,
        bundle_path,
        profile_meta={"profile": "tropical-test", "metrics": {"r2": 0.42}},
    )
    assert bundle_path.exists()

    test_rows = [
        {"Location": "Cumilla", "P": 34, "K": 86, "pH": 7.11, "EC": 0.396},
        {"Location": "Glitch", "P": 21, "K": 53, "pH": 0.12, "EC": None},
    ]
    py_out = predict_7in1_om(pipe, test_rows)

    js_script = (
        "import fs from 'node:fs';\n"
        "import { predictWithForestBundle } from './docs/rf-engine.js';\n"
        f"const bundle = JSON.parse(fs.readFileSync({json.dumps(str(bundle_path))}, 'utf8'));\n"
        f"const rows = {json.dumps(test_rows)};\n"
        "console.log(JSON.stringify(predictWithForestBundle(bundle, rows)));\n"
    )
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", js_script],
        capture_output=True,
        text=True,
        check=True,
    )
    js_out = json.loads(proc.stdout)
    assert len(js_out) == 2
    np.testing.assert_allclose(
        [r["predicted_om"] for r in js_out], py_out["Predicted_%OM"].to_numpy(), atol=1e-3
    )
    np.testing.assert_allclose(
        [r["lower_95"] for r in js_out], py_out["Lower_95%"].to_numpy(), atol=1e-3
    )
    np.testing.assert_allclose(
        [r["upper_95"] for r in js_out], py_out["Upper_95%"].to_numpy(), atol=1e-3
    )
    assert any("pH" in g for g in js_out[1]["glitches"])


def test_cli_calibrate_csv_trains_custom_7in1_model(tmp_path: Path, capsys):
    from src.soil_om_pipeline import main

    local_lab = tmp_path / "local_lab.csv"
    _sample_training_frame(35).to_csv(local_lab, index=False)
    model_path = tmp_path / "calibrated.joblib"

    rc = main(
        [
            "--calibrate-csv",
            str(local_lab),
            "--model-path",
            str(model_path),
            "--n-iter",
            "1",
            "--cv-splits",
            "2",
            "--n",
            "25",
            "--p",
            "34",
            "--k",
            "86",
            "--ph",
            "7.11",
            "--ec",
            "0.396",
            "--temp",
            "24.4",
            "--moisture",
            "100",
            "--json",
        ]
    )
    assert rc == 0
    assert model_path.exists()
    import json

    manifest = json.loads(model_path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert "Temperature" in manifest["feature_columns"]
    assert "Moisture" in manifest["feature_columns"]
