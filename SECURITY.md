# Security Policy

## Credentials & Secrets
- Never commit Kaggle API credentials (`kaggle.json`), cloud IoT tokens, Git access tokens, or private keys to this repository.
- Use environment variables (`KAGGLE_USERNAME`, `KAGGLE_KEY`) or Colab Secrets instead.

## Model Serialization Safety
- Serialized artifacts (`models/*.joblib`) use Python `pickle` format under the hood. Only load `.joblib` files generated locally by `src/soil_om_pipeline.py` or `soil_om_random_forest_pipeline.ipynb`—never load untrusted `.joblib` files from external sources.
- Verify dataset and model provenance via the companion `models/soil_om_rf_pipeline.manifest.json` (`dataset_sha256` and package versions).
