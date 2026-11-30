# ADR 001: Multi-Profile Random Forest & Edge Browser Inference

- **Status:** Accepted
- **Date:** 2026-11-30

## Context
Our initial baseline trained a `RandomForestRegressor` exclusively on Kaggle's `dataset1.csv` (`880` records, Available `N, P, K, pH, EC`). While unit-compatible with 7-in-1 WiFi NPK probes, Available-NPK alone explains very little `%OM` variance (`R² = 0.0170`). Meanwhile, field users (farmers, students, extension workers) need instant predictions without installing Python or sharing private field CSVs with a backend server.

## Options Considered
1. **Keep single `dataset1.csv` Python/Colab model only:** Low accuracy (`R² = 0.017`) and inaccessible to non-technical field users without Python/Colab.
2. **Mix `Available N (mg/kg)` and `Total N (g/kg)` datasets into one model:** Scientifically invalid—plant-available inorganic N (`~15–25 mg/kg`) and total Kjeldahl N (`~1.5–2.5 g/kg`) measure different chemical pools by 100×.
3. **Multi-profile `RandomForestRegressor` architecture + client-side JSON forest execution:**
   - Keep `available-npk` (`dataset1.csv`, `n = 880`) for South Asia Available-NPK baselines.
   - Add `tropical-sensor` (`iSDA Africa` `CC BY 4.0`, `n = 2,109` complete tropical rows, `P, K, pH, EC`) matching 7-in-1 sensor units directly with strong real-soil signal (`R² ≈ 0.39`).
   - Add `isda-lab` (`iSDA Africa` `CC BY 4.0`, `n = 49,179` mineral soils, `Total N + P, K, pH, EC`) for laboratory assays (`R² ≈ 0.94`).
   - Export fitted `scikit-learn` trees, medians, and `RobustScaler` parameters to compact JSON (`docs/model/*.json`) and run identical deterministic tree traversal in `docs/rf-engine.js` in-browser (verified against `scikit-learn` via automated Node/Python parity tests).

## Consequences
- **Positive:** Preserves strict project rules (`RandomForestRegressor` only, single `scikit-learn` `Pipeline` per profile), avoids unit-mixing errors, achieves genuinely useful accuracy on real open soil datasets, and delivers an offline-capable zero-cost web product on GitHub Pages.
- **Negative / Trade-off:** Adds ~2 MB of static JSON forest bundles to `docs/model/` (lazy-loaded per selected profile, ~160 KB gzipped over CDN). Requires re-running the export script whenever training hyperparameters change.
- **Reversibility:** High—JSON bundles live solely under `docs/model/` and are decoupled from core Python training.
