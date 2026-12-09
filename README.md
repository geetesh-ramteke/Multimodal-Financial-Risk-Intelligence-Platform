# Multimodal Financial Risk Intelligence Platform

An end-to-end financial risk demonstration combining structured machine learning and NLP for fraud detection, credit default prediction, and financial complaint classification. The stack includes scikit-learn/XGBoost/LightGBM, TF-IDF, SHAP, FastAPI, Streamlit, PostgreSQL, and Docker.

> **Important:** This repository is a research/demo project using synthetic data. It is not a production banking system and must not be used to make real lending, fraud-blocking, or customer-impacting decisions without independent validation, security review, legal/privacy review, and operational controls.

## Features

- Fraud risk scoring with behavioural and text-derived features.
- Credit default risk scoring.
- Complaint classification and entity extraction.
- SHAP-based model explanations.
- FastAPI inference service and Streamlit dashboard.
- PostgreSQL prediction audit metadata.

## Quick start (Docker)

Prerequisites: Docker Engine and the Docker Compose plugin.

1. Create your local environment file:

   ```bash
   cp .env.example .env
   ```

2. Edit `.env`. Replace `POSTGRES_PASSWORD` and `API_KEY` with long, unique, random URL-safe values. One way to generate a value is:

   ```bash
   python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```

   Do not commit `.env` or share the API key. The Compose configuration intentionally has no insecure default password or API key.

3. Build and run the one-off training pipeline. This creates synthetic datasets, initializes the local database, and writes model artifacts:

   ```bash
   docker compose --profile train run --build --rm trainer
   ```

4. Start the API and dashboard:

   ```bash
   docker compose up --build
   ```

5. Open the dashboard at [http://localhost:8501](http://localhost:8501). API documentation is at [http://localhost:8000/docs](http://localhost:8000/docs).

The API requires the `X-API-Key` header for metrics, prediction, extraction, and audit-log endpoints. The dashboard reads `API_KEY` from the Compose environment and sends the header automatically. The `/health` and `/ready` endpoints are unauthenticated probes and expose only service/model readiness information.

Compose binds PostgreSQL, API, and dashboard ports to `127.0.0.1` by default. Do not expose these development services directly to the public internet. Use a properly configured reverse proxy, TLS, secret manager, network policy, and stronger identity/access controls for any deployed environment.

To stop services:

```bash
docker compose down
```

To remove the local database volume as well (destructive):

```bash
docker compose down -v
```

## Local Python development

Use Python 3.11. Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python -m src.data.generate_synthetic
pytest -q
```

For direct API execution, configure `API_KEY` and (optionally) `DATABASE_URL` in your environment before starting:

```bash
# PowerShell example; use your own generated secret.
$env:API_KEY = "your-long-random-api-key"
uvicorn src.api.main:app --reload
```

Send `X-API-Key: your-long-random-api-key` with protected API requests. If `API_KEY` is unset, protected endpoints fail closed with HTTP 503 rather than running without authentication.

## Privacy and security notes

- Prediction audit records intentionally store only the names of submitted fields and whether an explanation was generated. Raw complaint text, loan notes, transaction descriptions, extracted entities, and explanation values are not persisted by the prediction logger.
- API request text has explicit size limits; numeric model inputs reject NaN and infinity.
- Keep secrets outside source control. Rotate credentials if they are exposed.
- The current API key is a simple shared-secret gate, not user identity, role-based authorization, per-user quotas, or a complete production authentication system.
- Configure database retention, backups, access controls, encryption at rest/in transit, monitoring, and incident response before handling any real personal or financial data.
- Only load trusted model artifact files. Joblib/pickle artifacts can execute code when deserialized.

## Model training and evaluation

The Docker trainer is an explicit one-off job under the `train` profile. A fresh checkout does not contain generated model artifacts, so running only `docker compose up` will leave model endpoints unready until training has completed. The default training command uses synthetic data and the TF-IDF complaint backend.

Synthetic metrics are useful for exercising the pipeline, not evidence of real-world predictive performance. Evaluate models on representative, independently sourced, appropriately governed data before drawing conclusions.

## Tests

```bash
pytest -q
```

Continuous integration installs the Python requirements, generates synthetic data, and runs the test suite.
