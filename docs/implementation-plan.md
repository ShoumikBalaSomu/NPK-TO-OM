# Product Implementation Plan (v2.0)

1. **Multi-profile `scikit-learn` Random Forest core (`src/soil_om_pipeline.py`)**
   - Support extended domain interactions (`include_extended=True`: `P_to_K`, `EC_x_K`, `log_P`, `log_K`, `log_EC`), `N_total` bounds, soil health rating (`classify_soil_om`), glitch auditing, `--calibrate-csv`, and profiles (`available-npk`, `tropical-sensor`, `isda-lab`).
   - Verify via `pytest` (TDD red-green) and `ruff check`.

2. **Portable Web Forest Exporter & JS Parity Engine (`src/rf_web_export.py`, `docs/rf-engine.js`)**
   - Serialize fitted `Pipeline` steps (`SoilDomainCleaner` bounds, `SimpleImputer` medians, `SoilInteractionEngineer` flags, `RobustScaler` center/scale, `RandomForestRegressor` tree arrays) into `docs/model/*.json`.
   - Implement matching deterministic JS engine (`docs/rf-engine.js`) and assert `|js_pred - sklearn_pred| < 1e-3` across single and batch inputs via `node` in `pytest`.

3. **Reproducible Notebook & Verified Visuals (`soil_om_random_forest_pipeline.ipynb`, `docs/assets/`)**
   - Evaluate all 3 open-access profiles (`Available-NPK`, `Tropical Sensor iSDA`, `iSDA Lab Total-N`) end-to-end inside the single `.ipynb`, refit on 100% of each dataset, export `docs/model/*.json` and high-res charts to `docs/assets/`.
   - Verify via `jupyter nbconvert --execute --inplace` and confirm strictly 1 `.ipynb`.

4. **Product Web App (`docs/index.html`, `docs/app.js`, `docs/sw.js`, `docs/manifest.webmanifest`)**
   - Build responsive, WCAG 2.2 AA accessible, bilingual (`EN / বাংলা`) Soil `%OM` Analyzer with live 7-in-1 inputs, site presets, glitch detector, soil-health advisory, private client-side CSV batch scoring + download, and offline PWA cache.
   - Verify desktop (`1280×800`) and mobile (`390×844`) layouts + live predictions in the browser subagent.

5. **Docs, CI & Multi-Mirror Deployment**
   - Sync verified numbers across `README.md` and `docs/`, run full SQM gate (`ruff`, `pytest`, asset/secret scan), and push to GitHub, GitLab, Bitbucket, and SourceForge with green GitHub Actions + Pages.
