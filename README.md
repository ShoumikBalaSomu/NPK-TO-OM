# Soil Organic Matter (%OM) Prediction from 7-in-1 NPK Sensor Data

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShoumikBalaSomu/NPK-TO-OM/blob/main/soil_om_random_forest_pipeline.ipynb)
[![CI / SQM Quality Gate](https://github.com/ShoumikBalaSomu/NPK-TO-OM/actions/workflows/ci.yml/badge.svg)](https://github.com/ShoumikBalaSomu/NPK-TO-OM/actions/workflows/ci.yml)
[![GitHub Pages](https://img.shields.io/badge/Web%20App-Live%20Analyzer-1E3A5F.svg)](https://shoumikbalasomu.github.io/NPK-TO-OM/)
[![Model: Random Forest Only](https://img.shields.io/badge/Model-Random%20Forest%20Only-2E7D32.svg)](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An open-source, offline-capable Soil Organic Matter (`%OM`) prediction tool built for 7-in-1 WiFi NPK sensors and laboratory soil assays—using strictly **`RandomForestRegressor`** inside a single leak-free **`scikit-learn` `Pipeline`**.

Developed at the **Department of Computer Science and Engineering, Daffodil International University**.

---

## Use It Live (Zero Setup)

| Interface | URL | What It Does |
| :--- | :--- | :--- |
| **Live Browser Analyzer** | [https://shoumikbalasomu.github.io/NPK-TO-OM/](https://shoumikbalasomu.github.io/NPK-TO-OM/) | Instant single & batch CSV `%OM` predictions offline in English or বাংলা (`rf-engine.js`) |
| **Google Colab Notebook** | [Open in Colab](https://colab.research.google.com/github/ShoumikBalaSomu/NPK-TO-OM/blob/main/soil_om_random_forest_pipeline.ipynb) | End-to-end training, diagnostics, and interactive form (`soil_om_random_forest_pipeline.ipynb`) |
| **GitHub** | [https://github.com/ShoumikBalaSomu/NPK-TO-OM](https://github.com/ShoumikBalaSomu/NPK-TO-OM) | Primary repo, CI & GitHub Pages |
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
      Ratios & Log Interactions
    Random Forest Only
      RobustScaler
      RandomForestRegressor
      5-Fold CV & 100% Refit
    Product Delivery
      Browser Edge App
      CLI JSON & Local Calibrate
      Compost Field Trials
```

```mermaid
flowchart LR
  A["Sensor Inputs (7-in-1 NPK)"] --> B["Cleaning & Interactions"]
  B --> C["Random Forest Pipeline"]
  C --> D["%OM + 95% Uncertainty"]
  D --> E["Phase-II Compost Trials"]
```

Every prediction passes through one `sklearn.pipeline.Pipeline` ([`src/soil_om_pipeline.py`](src/soil_om_pipeline.py))—and exported identically to compact JSON forests ([`docs/rf-engine.js`](docs/rf-engine.js), verified to `<1e-4` parity against `scikit-learn` in `pytest`):
1. **`SchemaStandardizer`** normalizes raw 7-in-1 aliases (`temp`, `humidity`, `nitrogen`, `ph_value`, etc.) and rejects colliding duplicates.
2. **`SoilDomainCleaner`** flags out-of-range glitches (`pH` outside `3.0–10.5`, negative NPK/EC) as `NaN`.
3. **`SimpleImputer(strategy="median")`** imputes missing/flagged entries from training folds only.
4. **`SoilInteractionEngineer`** computes nutrient ratios (`NPK_sum`, `N_to_P`, `P_to_K`, `EC_per_pH`, `EC_x_K`), log scales, and moisture terms.
5. **`RobustScaler`** scales skewed soil readings safely.
6. **`RandomForestRegressor`** (the only ML model used) predicts `%OM` with empirical 95% tree-ensemble intervals and agronomic ratings (`Very Low < 1.0%`, `Low 1.0–1.7%`, `Medium 1.7–3.4%`, `High >= 3.4%`).

---

## Verified Multi-Profile Benchmarks

We keep `Available N (mg/kg)` and `Total N (g/kg)` strictly separated so sensor units never mix:

| Profile | Dataset & License | Samples (`n`) | Held-Out MAE | Median Baseline MAE | RMSE | R² Score | 95% PI Cov |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tropical-sensor`** | [iSDA Africa](https://www.kaggle.com/datasets/agungpambudi/africa-soil-mapping-isdasoil-exploration) (`P, K, pH, EC`, CC BY 4.0) | `2,109` | **`0.4247`** | `0.5634` | `0.5931` | **`0.3884`** | `86.02%` |
| **`isda-lab`** | [iSDA Africa](https://www.kaggle.com/datasets/agungpambudi/africa-soil-mapping-isdasoil-exploration) (`N_total, P, K, pH, EC`, CC BY 4.0) | `49,179` | **`0.2704`** | `1.0487` | `0.4034` | **`0.9410`** | `69.48%` |
| **`available-npk`** | [Kaggle India](https://www.kaggle.com/datasets/rahuljaiswalonkaggle/soil-fertility-dataset) (`N, P, K, pH, EC`) | `880` | **`0.3897`** | `0.3966` | `0.4782` | `0.0170` | `83.52%` |

Every profile is evaluated leak-free on `80/20` splits, beats its constant-median baseline, and is refitted on **100%** of its dataset before export.

![Soil Organic Matter Distributions and Correlation Matrix](docs/assets/om_distribution_corr.png)

![Random Forest Predicted vs Actual Diagnostics](docs/assets/rf_actual_vs_pred.png)

---

## Phase-I Baseline Readings (`data/phase1_baseline_npk7in1.csv`)

Five pre-compost readings captured November 23, 2026 via `ESRC Device - 1` (`iot.websoftbd.net`, Cumilla 2 verified at `pH = 7.12`):

| Location | Temp (°C) | Moisture (%) | EC | pH | N | P | K | Tropical RF `%OM` | 95% Interval | Grade |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cumilla** | 24.4 | 100 | 0.396 | 7.11 | 25 | 34 | 86 | `0.8804` | `0.50–1.62` | Very Low |
| **Garden Soil** | 24.8 | 72 | 0.332 | 7.78 | 22 | 30 | 76 | `0.7990` | `0.49–1.48` | Very Low |
| **Uttara Lal** | 25.3 | 41 | 0.200 | 7.60 | 15 | 21 | 53 | `0.7679` | `0.42–1.59` | Very Low |
| **Uttara** | 25.5 | 50 | 0.217 | 7.71 | 16 | 22 | 56 | `0.7624` | `0.46–1.46` | Very Low |
| **Cumilla 2** | 25.3 | 100 | 0.200 | 7.12 | 15 | 21 | 53 | `0.7679` | `0.42–1.59` | Very Low |

![Phase-I Baseline NPK Profiles and Estimated %OM](docs/assets/phase1_baseline_npk.png)

---

## Quickstart & Local Calibration CLI

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest ruff jupyter nbconvert

# 1. Train tropical-sensor Random Forest (100% refit) & predict any 7-in-1 CSV
python -m src.soil_om_pipeline --train --profile tropical-sensor --predict-csv data/phase1_baseline_npk7in1.csv

# 2. Predict single reading as JSON
python -m src.soil_om_pipeline --profile tropical-sensor --p 34 --k 86 --ph 7.11 --ec 0.396 --json

# 3. Calibrate your own local 7-in-1 + lab %OC/%OM dataset
python -m src.soil_om_pipeline --calibrate-csv my_local_lab_data.csv --predict-csv data/phase1_baseline_npk7in1.csv

# 4. Run full SQM quality gate (Ruff + Pytest + JS-Python parity)
ruff check src tests
pytest -v
```

## Repository Layout

```text
NPK-TO-OM/
├── soil_om_random_forest_pipeline.ipynb   # Single end-to-end notebook (Colab ready)
├── src/
│   ├── soil_om_pipeline.py                # Multi-profile sklearn Pipeline, provenance & CLI
│   └── rf_web_export.py                   # Compact JSON tree exporter for edge browser use
├── tests/test_pipeline.py                 # 16 automated SQM + Node/sklearn parity tests
├── data/
│   ├── README.md                          # Dataset & license guide
│   └── phase1_baseline_npk7in1.csv        # 5 Phase-I baseline sensor readings
├── docs/
│   ├── index.html                         # Offline-capable WCAG 2.2 AA Soil Analyzer web app
│   ├── rf-engine.js & app.js & sw.js      # Browser Random Forest engine & PWA cache
│   ├── model/                             # Exported JSON Random Forest bundles + manifest
│   ├── adr/                               # Architecture Decision Records
│   ├── robots.txt & sitemap.xml           # SEO crawl metadata
│   └── assets/                            # Verified PNG plots from notebook run
└── .github/workflows/                     # CI + GitHub Pages deployment
```

## Team
- **Shoumik Bala Somu** (`232-15-657`)
- **Abubakkar Siddik** (`232-15-271`)
- Department of CSE, Daffodil International University · [MIT License](LICENSE)
