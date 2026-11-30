# Soil Organic Matter (%OM) Prediction from 7-in-1 NPK Sensor Data

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShoumikBalaSomu/NPK-TO-OM/blob/main/soil_om_random_forest_pipeline.ipynb)
[![CI / SQM Quality Gate](https://github.com/ShoumikBalaSomu/NPK-TO-OM/actions/workflows/ci.yml/badge.svg)](https://github.com/ShoumikBalaSomu/NPK-TO-OM/actions/workflows/ci.yml)
[![GitHub Pages](https://img.shields.io/badge/Docs-GitHub%20Pages-1E3A5F.svg)](https://shoumikbalasomu.github.io/NPK-TO-OM/)
[![Model: Random Forest Only](https://img.shields.io/badge/Model-Random%20Forest%20Only-2E7D32.svg)](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Predicts **Soil Organic Matter (`%OM`)** from **7-in-1 WiFi NPK sensor readings** (`N, P, K, pH, EC, Temperature, Moisture`) using strictly **`RandomForestRegressor`** inside a leak-free **`scikit-learn` `Pipeline`**.

Built for our Final Year Design Project (*"Organic Matter Detection and Prediction by Using Compost Fertilizer"*) at the **Department of Computer Science and Engineering, Daffodil International University**.

---

## Live Page & Git Mirrors

| Platform | URL | Role |
| :--- | :--- | :--- |
| **GitHub Pages** | [https://shoumikbalasomu.github.io/NPK-TO-OM/](https://shoumikbalasomu.github.io/NPK-TO-OM/) | Project dashboard & plots |
| **GitHub** | [https://github.com/ShoumikBalaSomu/NPK-TO-OM](https://github.com/ShoumikBalaSomu/NPK-TO-OM) | Primary repo, CI & Pages |
| **GitLab** | [https://gitlab.com/ShoumikBalaSomu/npk-to-om](https://gitlab.com/ShoumikBalaSomu/npk-to-om) | Mirror + `.gitlab-ci.yml` |
| **Bitbucket** | [https://bitbucket.org/shoumikbalasomu/npk-to-om](https://bitbucket.org/shoumikbalasomu/npk-to-om) | Mirror + `bitbucket-pipelines.yml` |
| **SourceForge** | [https://sourceforge.net/projects/npk-to-om/](https://sourceforge.net/projects/npk-to-om/) | Mirror & release archive |

---

## System Mindmap & Pipeline Flow

```mermaid
mindmap
  root((Soil %OM Pipeline))
    Sensor Inputs
      7-in-1 WiFi NPK
      N, P, K, pH, EC
      Temp & Moisture
    Cleaning & Features
      pH 3.0 to 10.5 Bounds
      Median Imputation
      NPK_sum, N/P, N/K, EC/pH
      EC x Moisture, Temp x Moisture
    Random Forest Only
      RobustScaler
      RandomForestRegressor
      5-Fold CV Tuned
    Outputs & Phase-II
      %OM = 1.724 x %OC
      95% Tree Interval
      Compost Field Trials
```

```mermaid
flowchart LR
  A["Sensor Inputs (7-in-1 NPK)"] --> B["Cleaning & Interactions"]
  B --> C["Random Forest Pipeline"]
  C --> D["%OM + 95% Uncertainty"]
  D --> E["Phase-II Compost Trials"]
```

Everything happens inside one `sklearn.pipeline.Pipeline` in [`src/soil_om_pipeline.py`](src/soil_om_pipeline.py) and [`soil_om_random_forest_pipeline.ipynb`](soil_om_random_forest_pipeline.ipynb):
1. **`SchemaStandardizer`** maps 7-in-1 aliases (`nitrogen`, `temp`, `humidity`, `ph_value`, etc.) to canonical names and rejects colliding duplicates.
2. **`SoilDomainCleaner`** turns out-of-range sensor glitches (e.g., Cumilla 2's raw `pH = 0.12` glitch or Kaggle's `pH = 0.90 / 11.15`) into `NaN`.
3. **`SimpleImputer(strategy="median")`** fills missing values from training folds only.
4. **`SoilInteractionEngineer`** adds `NPK_sum`, `N_to_P`, `N_to_K`, `EC_per_pH`, plus `EC_x_Moisture` and `Temp_x_Moisture` when 7-in-1 moisture/temperature telemetry is trained.
5. **`RobustScaler`** scales heavy-tailed soil readings.
6. **`RandomForestRegressor`** (the only ML model used) is tuned on `80/20` CV, **refit on 100% (`880/880`) of the secondary dataset**, and predicts `%OM` with empirical 95% tree-ensemble intervals.

---

## Verified Benchmark Results (Kaggle `dataset1.csv`)

Evaluated end-to-end in [`soil_om_random_forest_pipeline.ipynb`](soil_om_random_forest_pipeline.ipynb) on all **880 records** from [Kaggle Soil Fertility Dataset](https://www.kaggle.com/datasets/rahuljaiswalonkaggle/soil-fertility-dataset) (`%OM = 1.724 × %OC`, 0 NaN targets, 4 out-of-range pH rows flagged inside the pipeline).

5-fold CV selected `RandomForestRegressor(criterion="absolute_error", n_estimators=200, max_depth=8, min_samples_split=10, min_samples_leaf=4, max_features="sqrt")`. Median-splitting (`absolute_error`) prevents the single extreme `OC = 24.0%` (`41.38% OM`) entry from skewing leaf predictions and beats both trivial scalar baselines:

| Model / Reference (`n = 176` Held-Out) | MAE (`%OM`) | RMSE (`%OM`) | R² Score |
| :--- | :---: | :---: | :---: |
| Train-Mean Baseline (`1.0817 %OM`) | `0.3993` | `0.4892` | `-0.0285` |
| Train-Median Baseline (`1.0172 %OM`) | `0.3966` | `0.4826` | `-0.0012` |
| **`RandomForestRegressor` Pipeline** | **`0.3897`** | **`0.4782`** | **`0.0170`** |

- **Mean Bias:** `+0.0167 %OM` · **95% PI Coverage:** `83.52%` · **Single-Sample Latency:** `~45 ms`
- **Provenance:** Both the CLI and notebook write a companion `models/soil_om_rf_pipeline.manifest.json` containing the dataset SHA-256 hash, package versions, and latency benchmark.

*Why is R² modest on Kaggle N/P/K/pH/EC alone?* Across mineral soils in `dataset1.csv`, N/P/K/pH/EC correlate weakly (`|r| <= 0.05`) with lab `%OC`. This sets an honest pre-compost baseline until Phase-II paired laboratory SOC assays are added.

### Target Distribution & Feature Correlations
![Soil Organic Matter Distribution and Correlation Heatmap](docs/assets/om_distribution_corr.png)

### Random Forest Diagnostics & Feature Importance
![Random Forest Predicted vs Actual %OM and Feature Importance](docs/assets/rf_actual_vs_pred.png)

---

## Phase-I Baseline Samples (`data/phase1_baseline_npk7in1.csv`)

Predictions from the `RandomForestRegressor` pipeline refitted on **100% (`880/880`)** of the secondary Kaggle dataset across five no-compost readings captured November 23, 2026 via `ESRC Device - 1` (`iot.websoftbd.net`), with Cumilla 2 verified at `pH = 7.12`:

| Location | Temp (°C) | Moisture (%) | EC | pH | N | P | K | Estimated `%OM` | 95% Interval |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cumilla** | 24.4 | 100 | 0.396 | 7.11 | 25 | 34 | 86 | `1.2118` | `0.5000 – 1.8274` |
| **Garden Soil** | 24.8 | 72 | 0.332 | 7.78 | 22 | 30 | 76 | `1.0778` | `0.3448 – 1.8451` |
| **Uttara Lal** | 25.3 | 41 | 0.200 | 7.60 | 15 | 21 | 53 | `1.2271` | `0.6008 – 1.8535` |
| **Uttara** | 25.5 | 50 | 0.217 | 7.71 | 16 | 22 | 56 | `1.1466` | `0.4209 – 1.8451` |
| **Cumilla 2** | 25.3 | 100 | 0.200 | 7.12 | 15 | 21 | 53 | `1.2033` | `0.3448 – 1.8274` |

![Phase-I Baseline NPK Profiles and Estimated %OM](docs/assets/phase1_baseline_npk.png)

---

## Quickstart & Predict `%OM` from 7-in-1 Sensor Data

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest ruff jupyter nbconvert

# Train Random Forest on 100% of secondary data & predict on any 7-in-1 CSV
python -m src.soil_om_pipeline --train --predict-csv data/phase1_baseline_npk7in1.csv

# Export JSON or atomic CSV predictions for a single 7-in-1 reading
python -m src.soil_om_pipeline --n 25 --p 34 --k 86 --ph 7.11 --ec 0.396 --temp 24.4 --moisture 100 --json

# Quality gate
ruff check src tests
pytest -v
```

Or launch [Google Colab](https://colab.research.google.com/github/ShoumikBalaSomu/NPK-TO-OM/blob/main/soil_om_random_forest_pipeline.ipynb) and enter your 7-in-1 readings directly in **Section 11**.

## Repository Layout

```text
NPK-TO-OM/
├── soil_om_random_forest_pipeline.ipynb   # Single end-to-end notebook (Colab ready)
├── src/soil_om_pipeline.py                # Reusable sklearn Pipeline, manifest & CLI
├── tests/test_pipeline.py                 # Automated Pytest SQM suite
├── data/
│   ├── README.md                          # Kaggle & field baseline guide
│   └── phase1_baseline_npk7in1.csv        # 5 Phase-I baseline sensor readings
├── docs/
│   ├── index.html                         # Accessible, SEO-ready GitHub Pages site
│   ├── robots.txt & sitemap.xml           # Crawlability metadata
│   └── assets/                            # Verified PNG plots from notebook run
├── scripts/push_all_mirrors.sh            # Multi-remote Git helper
├── .github/workflows/                     # CI + GitHub Pages deployment
├── .gitlab-ci.yml                         # GitLab CI
└── bitbucket-pipelines.yml                # Bitbucket Pipelines
```

## Team
- **Shoumik Bala Somu** (`232-15-657`)
- **Abubakkar Siddik** (`232-15-271`)
- Department of CSE, Daffodil International University · [MIT License](LICENSE)
