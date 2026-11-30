# Datasets

## 1. Kaggle Training Dataset
This project trains on the public **Soil Fertility Dataset** on Kaggle:
- **Dataset:** [Soil Fertility Dataset (`rahuljaiswalonkaggle/soil-fertility-dataset`)](https://www.kaggle.com/datasets/rahuljaiswalonkaggle/soil-fertility-dataset)
- **File:** `dataset1.csv` (880 samples; includes `N`, `P`, `K`, `pH`, `EC`, `OC`, and micronutrients)
- **Target Derivation:** Soil Organic Matter (`%OM`) is computed from Organic Carbon (`%OC`) using the conventional Van Bemmelen / USDA-ARS conversion factor: `%OM = 1.724 × %OC`.

When running the notebook on Google Colab or locally with internet access, `kagglehub.dataset_download("rahuljaiswalonkaggle/soil-fertility-dataset")` fetches `dataset1.csv` automatically. For offline runs, download `dataset1.csv` from Kaggle and place it at `data/dataset1.csv`.

## 2. iSDA Africa Open Soil Chemistry Dataset (CC BY 4.0)
- **Dataset:** [iSDA Africa Soil Analysis (`agungpambudi/africa-soil-mapping-isdasoil-exploration`)](https://www.kaggle.com/datasets/agungpambudi/africa-soil-mapping-isdasoil-exploration) (`CC BY 4.0`)
- **Usage:** Provides `2,109` complete tropical mineral soil records (`P, K, pH, EC` -> `tropical-sensor`) and `49,179` mineral soil records with laboratory `Total N (g/kg)` (`isda-lab`). Organic Carbon is reported in `g/kg` (`%OM = OC_gkg * 0.1 * 1.724`). Fetched automatically via `kagglehub`.

## 3. Phase-I Field Sensor Baseline (`phase1_baseline_npk7in1.csv`)
Contains the five baseline (no-compost) readings captured on November 23, 2026 via our 7-in-1 WiFi NPK probe (`ESRC Device - 1` on `iot.websoftbd.net`) across Cumilla, Garden Soil, Uttara Lal, Uttara, and Cumilla 2 (with field-verified `pH = 7.12`).
