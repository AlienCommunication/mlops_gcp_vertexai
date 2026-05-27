# Used Car Price Prediction — End-to-End MLOps on Google Cloud Vertex AI

> **XGBoost regression** pipeline built with **Kubeflow Pipelines v2 (KFP 2.7.0)** on **Google Cloud Vertex AI**.
> Covers every major MLOps concern: data versioning, experiment tracking, model registry, staged deployment, automated inference triggering, and CI/CD — all wired together without a single stored credential.

---

## Table of Contents

1. [What This Project Does](#1-what-this-project-does)
2. [How Everything Connects — The Wiring Diagram](#2-how-everything-connects--the-wiring-diagram)
3. [Repository Structure](#3-repository-structure)
4. [GCP Resources Reference](#4-gcp-resources-reference)
5. [Execution Order — What to Run First](#5-execution-order--what-to-run-first)
6. [Step 1 — Install Tools & Authenticate](#6-step-1--install-tools--authenticate)
7. [Step 2 — GCP Infrastructure Setup](#7-step-2--gcp-infrastructure-setup)
8. [Step 3 — Workload Identity Federation (No JSON Keys)](#8-step-3--workload-identity-federation-no-json-keys)
9. [Step 4 — GitHub Actions Secrets (All 8 Explained)](#9-step-4--github-actions-secrets-all-8-explained)
10. [Step 5 — Generate & Upload Data to BigQuery](#10-step-5--generate--upload-data-to-bigquery)
11. [Step 6 — Configure config.yaml](#11-step-6--configure-configyaml)
12. [BigQuery Tables — What Each One Does](#12-bigquery-tables--what-each-one-does)
13. [Data Generation — Full Code Explained](#13-data-generation--full-code-explained)
14. [Training Pipeline — All 7 Stages Explained](#14-training-pipeline--all-7-stages-explained)
15. [Training Pipeline Parameters — Every Field](#15-training-pipeline-parameters--every-field)
16. [Inference Pipeline — All 4 Stages Explained](#16-inference-pipeline--all-4-stages-explained)
17. [Inference Pipeline Parameters — Every Field](#17-inference-pipeline-parameters--every-field)
18. [Cloud Function — The Inference Trigger](#18-cloud-function--the-inference-trigger)
19. [CI/CD — GitHub Actions Workflow](#19-cicd--github-actions-workflow)
20. [Running Pipelines Manually](#20-running-pipelines-manually)
21. [Monitoring & Observability](#21-monitoring--observability)
22. [Known Issues & Fixes — Complete Debugging Log](#22-known-issues--fixes--complete-debugging-log)
23. [Training Run History](#23-training-run-history)
24. [Inference Run History](#24-inference-run-history)

---

## 1. What This Project Does

This project trains a machine learning model to predict the price of a used car, and then deploys a fully automated system that:

1. **Trains** an XGBoost model using data from BigQuery, tracks every run in Vertex AI Experiments, and only deploys if RMSE ≤ 4500 AND R² ≥ 0.80
2. **Registers** the model in Vertex AI Model Registry so every version is tracked and auditable
3. **Deploys** the model to two live REST endpoints — a staging endpoint for QA and a production endpoint for real traffic
4. **Watches** BigQuery every 15 minutes using a Cloud Function triggered by Cloud Scheduler — if new rows appear in `car_prices_inference`, it automatically submits a prediction job
5. **Predicts** car prices in batch (≥ 100 rows) or online (< 100 rows) and writes results back to BigQuery
6. **Re-trains** automatically whenever you push changes to `components/`, `pipelines/`, or `config/config.yaml` via GitHub Actions CI/CD

### Technology Stack

| Layer | Technology | Why Used |
|-------|-----------|----------|
| ML Framework | XGBoost 2.0.3 + scikit-learn 1.4.2 | Fast gradient boosting; sklearn Pipeline makes the artifact self-contained |
| Pipeline Orchestration | Kubeflow Pipelines v2 (KFP 2.7.0) | Each stage runs in its own isolated container; built-in caching, retry, lineage |
| Cloud ML Platform | Google Cloud Vertex AI | Managed Pipelines, Experiments, Model Registry, Endpoints — no cluster management |
| Data Warehouse | BigQuery | Source of training data and inference rows; predictions written back here |
| Artifact Store | Google Cloud Storage (GCS) | Stores compiled pipeline YAMLs, model artifacts, preprocessors |
| Inference Trigger | Cloud Functions Gen2 + Cloud Scheduler | Serverless polling every 15 minutes; submits pipeline only when new rows exist |
| CI/CD | GitHub Actions + Workload Identity Federation | No stored credentials; OIDC tokens authenticate directly to GCP |
| Config Management | YAML (`config/config.yaml`) | Single source of truth for all project parameters |

---

## 2. How Everything Connects — The Wiring Diagram

Understanding which component calls which, and why, is the key to the whole system.

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  DEVELOPER MACHINE                                                            │
│                                                                               │
│  1. python data/generate_and_upload_data.py   ──► BigQuery (3 tables)        │
│  2. git push → GitHub (main branch)           ──► Triggers CI/CD             │
└────────────────────────────────┬─────────────────────────────────────────────┘
                                 │ GitHub webhook (on push to main)
                                 ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  GITHUB ACTIONS CI/CD  (.github/workflows/mlops_pipeline.yml)                │
│                                                                               │
│  Job 1: lint-and-validate                                                    │
│    └─ ruff check + import validation (no GCP calls)                          │
│                                                                               │
│  Job 2: compile-and-deploy  (needs Job 1 to pass first)                      │
│    ├─ Authenticate to GCP using Workload Identity Federation (OIDC token)    │
│    │   └─ Reads WIF_PROVIDER + WIF_SERVICE_ACCOUNT secrets                   │
│    ├─ pip install -r requirements.txt                                        │
│    ├─ Compile KFP YAML files ──────────────────────────────────────────────► GCS
│    │   (training_pipeline.yaml, inference_pipeline.yaml)                     │
│    ├─ Submit Training Pipeline ────────────────────────────────────────────► Vertex AI Pipelines
│    │   └─ Uses GCP_PROJECT_ID, GCS_BUCKET secrets                           │
│    └─ Deploy Cloud Function ───────────────────────────────────────────────► Cloud Functions
│        └─ Uses all 8 secrets as Cloud Function env vars                      │
└──────────────────────────────────────────────────────────────────────────────┘
        │ fire-and-forget (CI does not wait for training to finish)
        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  VERTEX AI TRAINING PIPELINE  (~40 min, 7 stages)                            │
│                                                                               │
│  Stage 1: Data Ingestion                                                     │
│    └─ Reads BigQuery car_prices_train + car_prices_test                      │
│    └─ Writes CSVs to GCS, registers Vertex AI Dataset                        │
│                       │                                                       │
│  Stage 2: Preprocessing                                                      │
│    └─ Engineers 3 new features (car_age, mileage_per_year, hp_per_liter)     │
│    └─ Fits ColumnTransformer (StandardScaler + OrdinalEncoder)               │
│    └─ Saves preprocessor.pkl to:                                             │
│         KFP artifact path (run-specific)                                     │
│         gs://.../models/latest/preprocessor.pkl  (fixed, always current)    │
│                       │                                                       │
│  Stage 3: Training                                                           │
│    └─ Trains XGBoost (300 trees, depth=6, lr=0.05)                          │
│    └─ Bundles ColumnTransformer + XGBRegressor into one sklearn Pipeline     │
│    └─ Logs params + metrics to Vertex AI Experiments                         │
│    └─ Saves model.pkl                                                        │
│                       │                                                       │
│  Stage 4: Evaluation  [GATE]                                                 │
│    └─ Computes RMSE, MAE, R², MAPE on test set                               │
│    └─ If RMSE > 4500 OR R² < 0.80 → STOP (model rejected, nothing deployed) │
│    └─ If passes → outputs deploy_decision = "deploy"                         │
│                       │ (only continues if gate passes)                      │
│  Stage 5: Model Registry                                                     │
│    └─ Uploads model.pkl to GCS: gs://.../models/{run-id}/model.pkl          │
│    └─ Registers in Vertex AI Model Registry (creates new VERSION)            │
│    └─ Returns model_resource_name                                            │
│                       │                                                       │
│  Stage 6: Deploy → Staging Endpoint                                          │
│    └─ Creates/reuses endpoint "used-car-staging-endpoint"                    │
│    └─ Undeploys previous model version                                       │
│    └─ Deploys new version (n1-standard-2, 1 replica)                        │
│                       │                                                       │
│  Stage 7: Deploy → Production Endpoint  (if promote_to_production=True)      │
│    └─ Same as Stage 6 but for "used-car-production-endpoint"                 │
│    └─ Waits for Stage 6 to complete first                                    │
└──────────────────────────────────────────────────────────────────────────────┘
                              │
              After training completes (manually):
              Update 3 GitHub secrets with new endpoint/model IDs
                              │
                              ▼ (every 15 minutes, automatically)
┌──────────────────────────────────────────────────────────────────────────────┐
│  CLOUD SCHEDULER                                                              │
│  Schedule: */15 * * * *  (every 15 min, America/New_York)                   │
│  Action: HTTP POST to Cloud Function URL                                     │
└──────────────────────────────┬───────────────────────────────────────────────┘
                               │ HTTP POST
                               ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  CLOUD FUNCTION: bq-inference-trigger                                        │
│  Runtime: Python 3.11, Gen2 (backed by Cloud Run)                           │
│  URL: https://bq-inference-trigger-quliwmfqtq-uc.a.run.app                  │
│                                                                               │
│  1. Query BigQuery:                                                           │
│     SELECT COUNT(*) FROM car_prices_inference                                │
│     LEFT JOIN car_prices_inference_processed USING (row_id)                  │
│     WHERE processed.row_id IS NULL                                           │
│                                                                               │
│  2. If count == 0: return 200 "No new rows"                                  │
│  3. If count > 0: submit Inference Pipeline to Vertex AI                     │
│     └─ Passes compiled YAML GCS URI, endpoint ID, model name, etc.          │
└──────────────────────────────┬───────────────────────────────────────────────┘
                               │ submit PipelineJob
                               ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  VERTEX AI INFERENCE PIPELINE  (~7 min)                                      │
│                                                                               │
│  Stage 1: Check New BQ Data                                                  │
│    └─ Same LEFT JOIN query, returns row_count + inference_mode               │
│    └─ inference_mode = "online" if row_count < 100, else "batch"             │
│                       │                                                       │
│  Stage 2: Preprocess                                                         │
│    └─ Downloads preprocessor.pkl from GCS to read column names              │
│    └─ Engineers same 3 features (car_age, mileage_per_year, hp_per_liter)   │
│    └─ Does NOT apply transform() — raw features passed to full Pipeline      │
│                       │                                                       │
│  Stage 3a (online, < 100 rows):                                              │
│    └─ Calls Vertex AI Endpoint /predict in batches of 50                    │
│    └─ Endpoint runs full sklearn Pipeline internally                         │
│                       │                                                       │
│  Stage 3b (batch, ≥ 100 rows):                                              │
│    └─ Loads model.pkl directly from GCS into the KFP container              │
│    └─ Calls pipeline.predict(feature_df) locally (no container service)     │
│    └─ Why local? sklearn-cpu.1-3 serving container is incompatible with     │
│       XGBoost 2.0.3 Pipeline objects for batch jobs                          │
│                       │                                                       │
│  Stage 4: Store Predictions                                                  │
│    └─ Writes to BigQuery car_predictions (row_id, predicted_price, ts)      │
│    └─ Writes to BigQuery car_prices_inference_processed (deduplication)     │
└──────────────────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  BIGQUERY  (used_car_mlops dataset)                                          │
│  car_predictions table — predictions accumulate here                         │
│  Query results via BQ console or bq CLI                                      │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Why Each Part Exists

| Component | Why It's There |
|-----------|----------------|
| **KFP Pipeline (not just a Python script)** | Each stage runs in its own isolated Docker container on Vertex AI — no shared state, no dependency conflicts. Built-in retry, caching (skip unchanged stages), and lineage tracking |
| **Vertex AI Experiments** | Every training run logs its hyperparameters and metrics. You can compare runs side-by-side and see which config produced the best RMSE |
| **Vertex AI Model Registry** | Stores every model version with its GCS artifact URI, metrics, and labels. The inference pipeline looks up the model here to find where `model.pkl` lives in GCS |
| **Two endpoints (staging + production)** | Staging lets you test the new model version with shadow traffic before it goes live. CI/CD always deploys to both by default |
| **Cloud Function + Cloud Scheduler** | Separates the trigger (polling for new data) from the pipeline (doing the work). The function is lightweight and cheap to run every 15 minutes; it only submits a heavy Vertex AI job when there's actual data to process |
| **`car_prices_inference_processed` table** | Deduplication guard. Without it, every 15-minute poll would re-score the same rows and write duplicate predictions |
| **Fixed preprocessor path (`models/latest/preprocessor.pkl`)** | The KFP artifact path for the preprocessor contains a run-specific hash that changes every training run. The Cloud Function needs a stable, predictable path to give to the inference pipeline |
| **sklearn Pipeline (preprocessor + model bundled together)** | The model artifact is self-contained — you don't need to separately apply the preprocessor before calling `.predict()`. This prevents the "double preprocessing" bug |
| **Workload Identity Federation (no JSON keys)** | GitHub Actions never stores a GCP service account key. Instead it gets a short-lived OIDC token and exchanges it for a GCP access token. This eliminates the key rotation and secret leakage risks |

---

## 3. Repository Structure

```
mlops_gcp_vertexai/
│
├── .github/
│   └── workflows/
│       └── mlops_pipeline.yml       # CI/CD: lint → compile → train → deploy function
│
├── config/
│   └── config.yaml                  # Single source of truth — all project config
│
├── data/
│   ├── generate_and_upload_data.py  # Creates all BigQuery tables (run once)
│   ├── train_data.csv               # Local copy of training data (auto-generated)
│   ├── test_data.csv                # Local copy of test data (auto-generated)
│   └── inference_data.csv           # Local copy of inference data (auto-generated)
│
├── components/                      # KFP v2 @component functions — one per pipeline stage
│   ├── data_ingestion.py            # Stage 1: BQ → GCS CSV + register Vertex Dataset
│   ├── data_preprocessing.py        # Stage 2: feature engineering + fit ColumnTransformer
│   ├── model_training.py            # Stage 3: XGBoost train + Experiments logging
│   ├── model_evaluation.py          # Stage 4: test-set metrics + RMSE/R² gate
│   ├── model_registry.py            # Stage 5: upload versioned model to Vertex AI
│   └── model_serving.py             # Stage 6+7: deploy to staging/production endpoint
│
├── pipelines/
│   ├── training_pipeline.py         # Wires the 7 training stages into a KFP @pipeline DAG
│   └── inference_pipeline.py        # Wires the 4 inference stages into a KFP @pipeline DAG
│
├── triggers/
│   └── bq_trigger_function/
│       ├── main.py                  # Cloud Function entry point
│       └── requirements.txt         # Function's Python dependencies
│
├── scripts/
│   ├── compile_pipelines.py         # Compiles KFP YAMLs, optionally uploads to GCS
│   ├── run_training_pipeline.py     # Manually submits the training pipeline
│   └── setup_gcp_resources.sh       # One-time GCP infrastructure provisioning
│
├── compiled_pipelines/              # Auto-generated by compile_pipelines.py (commit these)
│   ├── training_pipeline.yaml       # Compiled training DAG — submitted to Vertex AI
│   └── inference_pipeline.yaml      # Compiled inference DAG — used by Cloud Function
│
└── requirements.txt                 # Local dev + CI/CD Python dependencies
```

### How the Files Are Connected

```
config/config.yaml
    └─ read by scripts/run_training_pipeline.py (hyperparams, machine types, etc.)
    └─ determines default values for all pipeline parameters

components/*.py
    └─ imported by pipelines/training_pipeline.py
    └─ imported by pipelines/inference_pipeline.py
    └─ each component is self-contained: it declares its own pip packages
       so it doesn't need the project requirements.txt at runtime

pipelines/training_pipeline.py
    └─ compiled to compiled_pipelines/training_pipeline.yaml by compile_pipelines.py
    └─ submitted to Vertex AI by run_training_pipeline.py (local) or CI/CD (GitHub Actions)

pipelines/inference_pipeline.py
    └─ compiled to compiled_pipelines/inference_pipeline.yaml
    └─ uploaded to GCS by compile_pipelines.py
    └─ Cloud Function's COMPILED_INFERENCE_YAML_GCS env var points to the GCS copy
    └─ submitted to Vertex AI by the Cloud Function when new BQ rows appear

triggers/bq_trigger_function/main.py
    └─ deployed as a Cloud Function (Gen2 / Cloud Run backed)
    └─ called by Cloud Scheduler every 15 minutes
    └─ submits inference_pipeline.yaml from GCS to Vertex AI

.github/workflows/mlops_pipeline.yml
    └─ calls compile_pipelines.py
    └─ calls run_training_pipeline.py
    └─ calls gcloud functions deploy for triggers/bq_trigger_function/
```

---

## 4. GCP Resources Reference

### Project

| Resource | Value |
|----------|-------|
| Project ID | `classdemo-425210` |
| Project Number | `624988724335` |
| Region | `us-central1` |
| Service Account | `vertex-mlops-sa@classdemo-425210.iam.gserviceaccount.com` |

### Google Cloud Storage

| Path | Purpose |
|------|---------|
| `gs://classdemo-425210-mlops-artifacts/` | Root bucket for everything |
| `.../pipeline_root/` | Vertex AI Pipelines writes component outputs here |
| `.../compiled_pipelines/training_pipeline.yaml` | Compiled training DAG |
| `.../compiled_pipelines/inference_pipeline.yaml` | Compiled inference DAG (Cloud Function reads this) |
| `.../models/{run-id}/model.pkl` | Versioned model artifact per training run |
| `.../models/latest/preprocessor.pkl` | Fixed path — always the most recent preprocessor |
| `.../data/train/car_prices_train.csv` | Copy of training data (uploaded by Stage 1) |
| `.../data/test/car_prices_test.csv` | Copy of test data (uploaded by Stage 1) |

### BigQuery

| Table | Rows | Has `price`? | Purpose |
|-------|------|-------------|---------|
| `car_prices_train` | 8,000 | ✅ | Training data — read by Stage 1 |
| `car_prices_test` | 2,000 | ✅ | Evaluation data — read by Stage 1 |
| `car_prices_inference` | 500+ | ❌ | New rows to score — polled by Cloud Function |
| `car_predictions` | grows | N/A | Prediction results written by Stage 4 of inference pipeline |
| `car_prices_inference_processed` | grows | N/A | Tracks which `row_id`s have been scored (prevents duplicate predictions) |

### Vertex AI Endpoints

| Name | Endpoint ID | Machine | Purpose |
|------|-------------|---------|---------|
| `used-car-staging-endpoint` | `3434883671021060096` | n1-standard-2 | QA / shadow traffic |
| `used-car-production-endpoint` | `4301826599289880576` | n1-standard-2 | Live inference |

> **CPU quota:** Project quota is 8 vCPUs for custom serving. n1-standard-2 = 2 vCPUs.
> Staging (2) + Production (2) = 4 vCPUs total, well within quota.
> Do NOT use n1-standard-4 — that would be 4+4=8 vCPUs, which hits the quota limit.

### Vertex AI Model Registry

| Model Name | Resource ID | Version | Container |
|-----------|-------------|---------|-----------|
| `used-car-price-xgb` | `699817710602682368` | 4 (latest) | `sklearn-cpu.1-3:latest` |

### Cloud Function

| Property | Value |
|----------|-------|
| Name | `bq-inference-trigger` |
| Runtime | Python 3.11, Gen2 (Cloud Run backed) |
| URL | `https://bq-inference-trigger-quliwmfqtq-uc.a.run.app` |
| Trigger | Cloud Scheduler HTTP POST every 15 min |
| Timeout | 540 s |
| Memory | 512 Mi |

---

## 5. Execution Order — What to Run First

If you're setting this up from scratch, follow this exact order:

```
Step 1: Install gcloud CLI + authenticate locally
Step 2: Run setup_gcp_resources.sh  (creates bucket, SA, IAM, APIs, BQ dataset)
Step 3: Configure Workload Identity Federation  (WIF — allows GitHub Actions to auth)
Step 4: Add GitHub Secrets  (WIF_PROVIDER, WIF_SERVICE_ACCOUNT, GCP_PROJECT_ID, GCP_REGION, GCS_BUCKET)
Step 5: Generate & upload data  (python data/generate_and_upload_data.py)
Step 6: Verify config.yaml matches your project
Step 7: git push → GitHub  (triggers CI/CD: compile + train + deploy function)
Step 8: Wait ~40 min for training to complete
Step 9: Get endpoint ID + model resource name from Vertex AI Console
Step 10: Add 3 more GitHub Secrets  (PRODUCTION_ENDPOINT_ID, MODEL_RESOURCE_NAME, PREPROCESSOR_GCS_PATH)
Step 11: Trigger another push (or re-run CI/CD) → Cloud Function is redeployed with correct env vars
Step 12: Wait for Cloud Scheduler (max 15 min) → Inference pipeline runs automatically
         OR manually: curl -X POST "https://bq-inference-trigger-quliwmfqtq-uc.a.run.app"
```

> **Why this order matters:**
> - Steps 1–4 must be done before any GCP calls work
> - Step 5 must be done before the training pipeline can read data
> - Steps 7–9 produce the endpoint/model IDs that Steps 10–11 need
> - The Cloud Function is deployed in Step 7 but won't actually submit inference jobs until Step 11 adds the endpoint/model env vars

---

## 6. Step 1 — Install Tools & Authenticate

**Run this once on your local machine before anything else.**

```bash
# Install gcloud CLI (macOS)
brew install --cask google-cloud-sdk

# Install gcloud CLI (Linux / WSL)
curl https://sdk.cloud.google.com | bash
exec -l $SHELL

# Authenticate your Google account
gcloud auth login

# Set application default credentials (used by Python SDK locally)
gcloud auth application-default login

# Set your project
gcloud config set project classdemo-425210

# Verify
gcloud config list
```

**Install Python dependencies locally:**
```bash
cd mlops_gcp_vertexai
pip install -r requirements.txt
```

---

## 7. Step 2 — GCP Infrastructure Setup

**Run once. Creates the GCS bucket, service account, IAM bindings, enables APIs, and creates the BigQuery dataset.**

```bash
export PROJECT_ID=classdemo-425210
export REGION=us-central1
bash scripts/setup_gcp_resources.sh
```

### What the script does (in order)

```
1. Enable APIs:
   - aiplatform.googleapis.com       (Vertex AI)
   - bigquery.googleapis.com          (BigQuery)
   - cloudfunctions.googleapis.com    (Cloud Functions)
   - cloudscheduler.googleapis.com    (Cloud Scheduler)
   - cloudbuild.googleapis.com        (Cloud Build — used by Gen2 functions)
   - artifactregistry.googleapis.com  (Container registry for function images)
   - run.googleapis.com               (Cloud Run — Gen2 function backend)
   - storage.googleapis.com           (GCS)
   - iam.googleapis.com               (IAM)

2. Create GCS bucket: gs://classdemo-425210-mlops-artifacts

3. Create service account: vertex-mlops-sa@classdemo-425210.iam.gserviceaccount.com
   This is the "robot account" that runs ALL GCP operations — pipelines, endpoints,
   function invocations. It never needs a JSON key because WIF handles auth.

4. Grant IAM roles to the service account:
```

| IAM Role | Why Needed |
|----------|-----------|
| `roles/aiplatform.admin` | Submit/manage Vertex AI pipeline jobs |
| `roles/aiplatform.user` | Deploy models to endpoints |
| `roles/bigquery.admin` | Create tables, run queries |
| `roles/bigquery.dataEditor` | INSERT rows into prediction tables |
| `roles/bigquery.jobUser` | Execute BigQuery jobs (queries) |
| `roles/storage.admin` | Create/manage the GCS bucket |
| `roles/storage.objectAdmin` | Read/write files in the bucket |
| `roles/cloudfunctions.developer` | Deploy Cloud Functions |
| `roles/cloudfunctions.invoker` | Call Cloud Function HTTP endpoint |
| `roles/run.admin` | Deploy/manage Cloud Run services (Gen2 function backend) |
| `roles/run.developer` | Update Cloud Run service config |
| `roles/artifactregistry.reader` | Pull container images for serving |
| `roles/artifactregistry.writer` | Push container images (Gen2 function builds) |
| `roles/iam.serviceAccountUser` | Attach this SA to pipeline jobs and functions |
| `roles/logging.logWriter` | Write pipeline and function logs to Cloud Logging |
| `roles/monitoring.metricWriter` | Write metrics to Cloud Monitoring |

```bash
# 5. Create the Vertex AI Experiment (tracks all training runs)
PROJECT_ID=classdemo-425210 REGION=us-central1 python3 - <<'PYEOF'
import os, google.cloud.aiplatform as aip
aip.init(project=os.environ["PROJECT_ID"], location=os.environ["REGION"])
try:
    aip.Experiment.create(
        experiment_name="used-car-price-prediction",
        description="XGBoost regression for used car price prediction",
    )
    print("Experiment created")
except Exception as e:
    if "already exists" in str(e).lower():
        print("Experiment already exists — OK")
    else:
        raise
PYEOF

# 6. Create BigQuery dataset
bq mk --dataset --location=US classdemo-425210:used_car_mlops
```

---

## 8. Step 3 — Workload Identity Federation (No JSON Keys)

Workload Identity Federation (WIF) lets GitHub Actions authenticate to GCP **without ever storing a service account JSON key**. Instead, GitHub provides an OIDC token (a short-lived signed JWT) that GCP accepts in exchange for a temporary access token.

**Why this matters:** JSON service account keys are static credentials that can be leaked, rotated incorrectly, or forgotten in repos. WIF tokens expire in minutes and are tied to the exact GitHub repo.

### 3a. Create the Identity Pool

```bash
gcloud iam workload-identity-pools create "github-actions-pool" \
  --project="classdemo-425210" \
  --location="global" \
  --display-name="GitHub Actions Pool"
```

This creates a "pool" — a namespace for external identity providers. Think of it as a trust boundary: only identities from providers registered in this pool can exchange tokens.

### 3b. Create the OIDC Provider

```bash
gcloud iam workload-identity-pools providers create-oidc "github-actions-provider" \
  --project="classdemo-425210" \
  --location="global" \
  --workload-identity-pool="github-actions-pool" \
  --display-name="GitHub OIDC Provider" \
  --attribute-mapping="google.subject=assertion.sub,attribute.actor=assertion.actor,attribute.repository=assertion.repository" \
  --attribute-condition="attribute.repository == 'AlienCommunication/mlops_gcp_vertexai'" \
  --issuer-uri="https://token.actions.githubusercontent.com"
```

**What each flag does:**

| Flag | Purpose |
|------|---------|
| `--attribute-mapping` | Maps GitHub JWT claims to GCP principal attributes. `assertion.repository` becomes `attribute.repository`, which we use in the condition below |
| `--attribute-condition` | **Security gate** — only tokens from your specific GitHub repo are accepted. Without this, ANY GitHub repo could authenticate to your GCP project |
| `--issuer-uri` | The OIDC issuer URL — tells GCP to verify tokens were signed by GitHub's token service |

### 3c. Bind the Service Account to the GitHub Repo

```bash
gcloud iam service-accounts add-iam-policy-binding \
  "vertex-mlops-sa@classdemo-425210.iam.gserviceaccount.com" \
  --project="classdemo-425210" \
  --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/projects/624988724335/locations/global/workloadIdentityPools/github-actions-pool/attribute.repository/AlienCommunication/mlops_gcp_vertexai"
```

This says: "Any GitHub Actions workflow from `AlienCommunication/mlops_gcp_vertexai` may impersonate `vertex-mlops-sa`."

### 3d. Get the Provider Resource Name (for the GitHub secret)

```bash
gcloud iam workload-identity-pools providers describe "github-actions-provider" \
  --project="classdemo-425210" \
  --location="global" \
  --workload-identity-pool="github-actions-pool" \
  --format="value(name)"
# Output:
# projects/624988724335/locations/global/workloadIdentityPools/github-actions-pool/providers/github-actions-provider
```

Copy this output — it becomes the `WIF_PROVIDER` GitHub secret.

---

## 9. Step 4 — GitHub Actions Secrets (All 8 Explained)

Go to: **GitHub → Your repo → Settings → Secrets and variables → Actions → New repository secret**

### Secrets to Add BEFORE the First Push (5 required)

These 5 must exist before you push to main, otherwise CI/CD will fail immediately.

---

#### `WIF_PROVIDER`
```
projects/624988724335/locations/global/workloadIdentityPools/github-actions-pool/providers/github-actions-provider
```
**What it is:** The full resource path of the Workload Identity Pool provider you created in Step 3.

**Why needed:** Used by `google-github-actions/auth@v2` action in CI/CD. This tells GitHub Actions which GCP identity pool to contact when requesting an OIDC token exchange. Without it, the auth action doesn't know where to send the token.

**How it's used in the workflow:**
```yaml
- uses: google-github-actions/auth@v2
  with:
    workload_identity_provider: ${{ secrets.WIF_PROVIDER }}
    service_account:            ${{ secrets.WIF_SERVICE_ACCOUNT }}
```

---

#### `WIF_SERVICE_ACCOUNT`
```
vertex-mlops-sa@classdemo-425210.iam.gserviceaccount.com
```
**What it is:** The email address of the GCP service account that GitHub Actions will impersonate.

**Why needed:** After WIF authenticates the GitHub identity, it impersonates this specific service account. All GCP API calls in CI/CD run with this SA's permissions. Without it, there's no service account to impersonate — authentication succeeds but no GCP operations can be performed.

---

#### `GCP_PROJECT_ID`
```
classdemo-425210
```
**What it is:** Your Google Cloud project ID (not the project number).

**Why needed:** Almost every GCP API call requires a project ID. The workflow passes it to:
- `run_training_pipeline.py` as `--project`
- `gcloud functions deploy` as `--project`
- The Cloud Function as the `PROJECT_ID` env var
- Every Vertex AI pipeline parameter

---

#### `GCP_REGION`
```
us-central1
```
**What it is:** The GCP region where all Vertex AI resources are created.

**Why needed:** Vertex AI resources are regional. The training pipeline, inference pipeline, endpoints, model registry, and Cloud Function must all be in the same region to communicate with each other efficiently and avoid cross-region network charges. All Vertex AI operations require you to specify a region.

---

#### `GCS_BUCKET`
```
gs://classdemo-425210-mlops-artifacts
```
**What it is:** The GCS bucket URI (with `gs://` prefix) used for everything.

**Why needed:** This bucket stores:
1. Compiled pipeline YAMLs (uploaded during CI/CD)
2. Pipeline artifacts (model files, preprocessors, CSVs)
3. Pipeline root (Vertex AI Pipelines writes component I/O here)

The bucket URI is passed as `staging_bucket` to every pipeline component. Components need it to read and write files to each other.

---

### Secrets to Add AFTER the First Successful Training Run (3 required)

After training completes, go to Vertex AI Console → Endpoints and Model Registry to get the IDs below.

---

#### `PRODUCTION_ENDPOINT_ID`
```
4301826599289880576
```
**What it is:** The numeric ID of the `used-car-production-endpoint` Vertex AI endpoint.

**Why needed:** The Cloud Function passes this to the inference pipeline as `endpoint_id`. The online prediction path (Stage 3a) uses it to call the endpoint's `/predict` REST API. It's also used by the Cloud Function to verify the endpoint is configured before submitting jobs.

**Where to find it:** Vertex AI Console → Endpoints → click `used-car-production-endpoint` → the ID is in the URL and shown in the UI.

**How it flows:**
```
GitHub Secret → CI/CD env var → gcloud functions deploy --set-env-vars → 
Cloud Function env var PRODUCTION_ENDPOINT_ID → inference pipeline parameter endpoint_id → 
online_prediction_op calls aip.Endpoint(endpoint_id).predict()
```

---

#### `MODEL_RESOURCE_NAME`
```
projects/624988724335/locations/us-central1/models/699817710602682368
```
**What it is:** The full Vertex AI resource name of the registered model.

**Why needed:** The batch prediction stage of the inference pipeline uses this to look up where `model.pkl` is stored in GCS. Specifically:
```python
model_obj = aip.Model(model_resource_name)
artifact_uri = model_obj.uri   # gs://.../models/{run-id}
gcs_pkl = artifact_uri + "/model.pkl"
```
It's also written to the `car_predictions` table as `model_version` so you know which model version produced each prediction.

**Where to find it:** Vertex AI Console → Model Registry → click your model → the resource name is in the URL:
`https://console.cloud.google.com/vertex-ai/models/[MODEL_ID]?project=...`

**How it flows:**
```
GitHub Secret → CI/CD → Cloud Function env var MODEL_RESOURCE_NAME → 
inference pipeline parameter model_resource_name → batch_prediction_op loads model.pkl from GCS
```

---

#### `PREPROCESSOR_GCS_PATH`
```
gs://classdemo-425210-mlops-artifacts/models/latest/preprocessor.pkl
```
**What it is:** The fixed GCS path to the most recently fitted scikit-learn ColumnTransformer.

**Why needed:** The preprocessing stage of the inference pipeline downloads this file to read the exact column names and order used during training. Without the preprocessor metadata, the component wouldn't know which feature order the model expects.

**Why this path is fixed:** Every training run saves the preprocessor to a run-specific path (e.g., `models/run-gh-abc123/`) AND to this fixed path. This means the Cloud Function always passes the same env var regardless of which training run produced it — you only need to update this secret if you move the bucket.

**How it flows:**
```
GitHub Secret → Cloud Function env var PREPROCESSOR_GCS_PATH → 
inference pipeline parameter preprocessor_gcs_path → 
preprocess_inference_op downloads preprocessor.pkl → reads column names
```

---

### Summary: Why All 8 Secrets Are Required Together

```
Authentication (2):
  WIF_PROVIDER            ─── tells auth action WHICH pool/provider to use
  WIF_SERVICE_ACCOUNT     ─── tells auth action WHICH SA to impersonate

Pipeline Execution (2):
  GCP_PROJECT_ID          ─── every GCP API call needs a project
  GCS_BUCKET              ─── all artifacts (YAMLs, models) stored here

Inference Configuration (3, added after training):
  PRODUCTION_ENDPOINT_ID  ─── which endpoint to call for online predictions
  MODEL_RESOURCE_NAME     ─── where to find model.pkl in GCS
  PREPROCESSOR_GCS_PATH   ─── where to find preprocessor.pkl in GCS

Region (1):
  GCP_REGION              ─── all Vertex AI resources must be in the same region
```

---

## 10. Step 5 — Generate & Upload Data to BigQuery

**Run once after Step 2 (bucket + BQ dataset must exist first).**

```bash
pip install -r requirements.txt
python data/generate_and_upload_data.py --project classdemo-425210
```

This creates all 5 BigQuery tables. The `--local-only` flag skips BQ upload and saves CSVs only.

### What the Data Generator Does

The script creates **synthetic** used car data with a deterministic pricing formula plus Gaussian noise. It generates reproducible data (seed=42) so results are consistent.

#### Price Formula

```python
base_price = (
    5_000                       # base value
    + (year - 2000) * 800       # newer year → higher price
    + engine_size * 2_000       # bigger engine → more expensive
    + horsepower * 30           # more power → more expensive
    - mileage * 0.06            # more miles → lower price
    - accident_count * 1_500    # each accident reduces value by $1,500
    - (num_owners - 1) * 600    # each additional owner reduces value by $600
)

price = base_price
    * brand_premium_multiplier  # BMW=1.8×, Mercedes=2.0×, Kia=0.72×
    * fuel_type_multiplier      # electric=1.25×, diesel=1.1×
    * transmission_multiplier   # automatic=1.05×, manual=0.95×
    * condition_multiplier      # excellent=1.2×, poor=0.5×
    + random_noise(mean=0, std=1500)

price = clip(price, 500, 120_000)  # realistic bounds
```

#### Brand Multipliers

| Brand | Multiplier | Reasoning |
|-------|-----------|-----------|
| Mercedes | 2.0× | Luxury premium |
| BMW | 1.8× | Luxury premium |
| Audi | 1.75× | Luxury premium |
| Toyota | 1.0× | Baseline |
| Honda | 0.95× | Slightly below Toyota |
| Nissan | 0.88× | Economy |
| Ford | 0.85× | Economy |
| Chevrolet | 0.80× | Economy |
| Hyundai | 0.75× | Budget |
| Kia | 0.72× | Budget |

---

## 11. Step 6 — Configure config.yaml

`config/config.yaml` is the single file you edit to change project settings. Scripts and pipelines read from it.

```yaml
project:
  id: "classdemo-425210"         # Your GCP project ID
  number: "624988724335"         # Numeric project number (used in resource paths)
  region: "us-central1"          # All Vertex AI resources created here
  service_account: "vertex-mlops-sa@classdemo-425210.iam.gserviceaccount.com"
  # ↑ SA passed to every pipeline_job.submit() call — must have all IAM roles

storage:
  pipeline_root: "gs://classdemo-425210-mlops-artifacts/pipeline_root"
  # ↑ Vertex AI Pipelines stores component I/O (CSVs, PKLs, JSON metadata) here
  compiled_pipelines: "gs://classdemo-425210-mlops-artifacts/compiled_pipelines"
  # ↑ Where compiled YAML files are stored for the Cloud Function to reference
  model_artifacts: "gs://classdemo-425210-mlops-artifacts/models"
  # ↑ Parent directory for all model.pkl files (each run gets a subdirectory)

bigquery:
  dataset: "used_car_mlops"
  train_table: "car_prices_train"          # 8,000 rows with price label
  test_table: "car_prices_test"            # 2,000 rows with price label
  inference_table: "car_prices_inference"  # New rows to score (no price column)
  predictions_table: "car_predictions"     # Inference results written here
  inference_processed_table: "car_prices_inference_processed"  # Dedup tracking

vertex_ai:
  experiment_name: "used-car-price-prediction"
  # ↑ All training runs are logged under this experiment in Vertex AI Experiments
  model_name: "used-car-price-xgb"
  # ↑ Model Registry display name — new training runs add versions to this model
  serving_container_image: "us-docker.pkg.dev/vertex-ai/prediction/sklearn-cpu.1-3:latest"
  # ↑ Pre-built Google container for sklearn 1.3 models — used for online endpoints
  #   WARNING: This container is INCOMPATIBLE with batch prediction for XGBoost 2.0.3
  #   See "Known Issues" §22 for explanation

training:
  machine_type: "n1-standard-8"   # VM for the training component (8 vCPUs, 30 GB RAM)
  n_estimators: 300                # Number of boosting trees
  max_depth: 6                     # Max depth per tree (controls overfitting)
  learning_rate: 0.05              # Shrinkage — lower = slower learning, better generalisation
  subsample: 0.8                   # Sample 80% of rows per tree (reduces overfitting)
  colsample_bytree: 0.8            # Sample 80% of columns per tree
  min_child_weight: 3              # Min sum of instance weights per leaf
  rmse_threshold: 4500.0           # Gate: reject model if RMSE exceeds this on test set
  r2_threshold: 0.80               # Gate: reject model if R² is below this on test set

serving:
  machine_type: "n1-standard-2"   # VM for each endpoint replica (2 vCPUs, 7.5 GB RAM)
  # IMPORTANT: n1-standard-2 because project quota is 8 vCPUs for custom serving.
  # staging (1 replica × 2 vCPUs) + production (1 replica × 2 vCPUs) = 4 vCPUs total
  # If you use n1-standard-4 (4 vCPUs each), you'll hit quota on the production deploy.
  min_replicas_staging: 1
  max_replicas_staging: 1
  min_replicas_production: 1
  max_replicas_production: 2

batch_prediction:
  batch_threshold: 100             # Rows: < 100 → online prediction, ≥ 100 → batch
  machine_type: "n1-standard-4"   # Kept in config but not used (batch runs locally now)
  starting_replica_count: 2        # Kept for pipeline signature compatibility
  max_replica_count: 10            # Kept for pipeline signature compatibility

trigger:
  schedule: "*/15 * * * *"        # Every 15 minutes (cron syntax)
  time_zone: "America/New_York"   # Timezone for Cloud Scheduler
```

---

## 12. BigQuery Tables — What Each One Does

### Table 1: `car_prices_train` (8,000 rows)

```sql
SELECT * FROM `classdemo-425210.used_car_mlops.car_prices_train` LIMIT 3;
```

| year | mileage | engine_size | horsepower | fuel_type | transmission | brand | condition | accident_count | num_owners | price |
|------|---------|-------------|------------|-----------|-------------|-------|-----------|---------------|------------|-------|
| 2018 | 45000 | 2.0 | 150 | gasoline | automatic | Toyota | good | 0 | 1 | 22540.50 |

**Role:** Source of truth for model training. Stage 1 reads this entire table into memory and writes it as a CSV artifact that flows through the pipeline.

**Schema:** 10 input features + `price` (target). No `row_id` — rows are identified by their position.

---

### Table 2: `car_prices_test` (2,000 rows)

Same schema as `car_prices_train`. **Never used for training** — Stage 4 (evaluation) reads this to compute held-out metrics. The evaluation gate compares RMSE on this data against `rmse_threshold`.

---

### Table 3: `car_prices_inference` (500+ rows, no `price`)

```sql
SELECT * FROM `classdemo-425210.used_car_mlops.car_prices_inference` LIMIT 3;
```

| row_id | year | mileage | ... | condition |
|--------|------|---------|-----|-----------|
| inf_00000 | 2019 | 45000 | ... | good |

**Role:** Queue of rows waiting to be scored. The Cloud Function polls this table by LEFT JOINing against `car_prices_inference_processed` to find rows that haven't been scored yet.

**Key difference from train/test:** Has `row_id` (e.g., `inf_00000`) and does NOT have a `price` column. `row_id` is used as the foreign key between this table and the predictions/processed tables.

**How to add more rows for testing:**
```sql
INSERT INTO `classdemo-425210.used_car_mlops.car_prices_inference`
  (row_id, year, mileage, engine_size, horsepower, fuel_type,
   transmission, brand, condition, accident_count, num_owners)
VALUES
  (CONCAT('inf_', FORMAT('%05d', (SELECT COUNT(*)+1 FROM `classdemo-425210.used_car_mlops.car_prices_inference`))),
   2021, 30000, 2.5, 200, 'gasoline', 'automatic', 'BMW', 'excellent', 0, 1);
```

---

### Table 4: `car_predictions` (grows over time)

```sql
SELECT * FROM `classdemo-425210.used_car_mlops.car_predictions` LIMIT 3;
```

| row_id | predicted_price | model_version | pipeline_run_id | prediction_ts |
|--------|----------------|--------------|----------------|--------------|
| inf_00000 | 20723.73 | 699817710602682368 | inf-20260527-095206-0f93a8 | 2026-05-27 09:57:30 UTC |

**Role:** Destination for all predictions. Stage 4 of the inference pipeline appends rows here.

| Column | Type | Meaning |
|--------|------|---------|
| `row_id` | STRING | Foreign key back to `car_prices_inference` |
| `predicted_price` | FLOAT64 | Predicted USD price from the model |
| `model_version` | STRING | Vertex AI model resource ID (which model version made this prediction) |
| `pipeline_run_id` | STRING | Which inference pipeline run produced this |
| `prediction_ts` | TIMESTAMP | When the prediction was written |

---

### Table 5: `car_prices_inference_processed` (grows over time)

```sql
SELECT * FROM `classdemo-425210.used_car_mlops.car_prices_inference_processed` LIMIT 3;
```

| row_id | processed_ts |
|--------|-------------|
| inf_00000 | 2026-05-27 09:57:30 UTC |

**Role:** Deduplication guard. After each inference run, Stage 4 writes every scored `row_id` here. The Cloud Function's query LEFT JOINs `car_prices_inference` against this table — rows whose `row_id` appears here are excluded from the next run.

**Why this exists:** Without it, every 15-minute poll would re-score the same 500 rows and write duplicate predictions to `car_predictions`. Once a `row_id` is in this table, it is never scored again.

**To reset and re-score all rows:**
```bash
bq query --use_legacy_sql=false --project_id=classdemo-425210 \
  "DELETE FROM \`classdemo-425210.used_car_mlops.car_prices_inference_processed\` WHERE TRUE"
```

---

### Table Relationships

```
car_prices_inference                     car_prices_inference_processed
┌──────────┬──────┬──────┬─────┐         ┌──────────┬──────────────┐
│ row_id   │ year │ ...  │ ... │         │ row_id   │ processed_ts │
├──────────┼──────┼──────┼─────┤         ├──────────┼──────────────┤
│ inf_00000│ 2019 │ ...  │ ... │◄──────► │ inf_00000│ 2026-05-27.. │
│ inf_00001│ 2020 │ ...  │ ... │  LEFT   │ inf_00001│ 2026-05-27.. │
│ inf_00002│ 2018 │ ...  │ ... │  JOIN   │          │ (not yet)    │
└──────────┴──────┴──────┴─────┘         └──────────┴──────────────┘
                                          ↑
                                          rows here = already scored
                                          rows NOT here = need scoring

car_predictions
┌──────────┬─────────────────┬───────────────────┬────────────────────┐
│ row_id   │ predicted_price │ model_version     │ pipeline_run_id    │
├──────────┼─────────────────┼───────────────────┼────────────────────┤
│ inf_00000│ 20723.73        │ 699817710602682368 │ inf-20260527-0952..│
└──────────┴─────────────────┴───────────────────┴────────────────────┘
```

---

## 13. Data Generation — Full Code Explained

The data generator lives at `data/generate_and_upload_data.py`. Here is the complete code with annotations:

```python
"""
Generate synthetic used-car price data (10 features) and upload to BigQuery.

Tables created:
  used_car_mlops.car_prices_train      — 8,000 rows  (with price label)
  used_car_mlops.car_prices_test       — 2,000 rows  (with price label)
  used_car_mlops.car_prices_inference  — 500 rows    (no price column, has row_id)

Also creates (empty, with schema):
  used_car_mlops.car_predictions               — where inference results go
  used_car_mlops.car_prices_inference_processed — deduplication tracking

Run once before executing any pipeline:
    python data/generate_and_upload_data.py --project <PROJECT_ID>
"""

import argparse
import os
import numpy as np
import pandas as pd
from google.cloud import bigquery

SEED = 42
np.random.seed(SEED)   # Reproducible data across runs

# ── Feature value pools ────────────────────────────────────────────────────────
BRANDS        = ["Toyota", "Honda", "Ford", "BMW", "Mercedes",
                 "Chevrolet", "Hyundai", "Kia", "Nissan", "Audi"]
FUEL_TYPES    = ["gasoline", "diesel", "hybrid", "electric"]
TRANSMISSIONS = ["automatic", "manual", "cvt"]
CONDITIONS    = ["excellent", "good", "fair", "poor"]

# ── Price adjustment multipliers per category ──────────────────────────────────
# These multipliers make the data realistic: a Mercedes in excellent condition
# is worth ~2.4× more than the base price vs a Kia in poor condition (0.72×0.5=0.36×)
BRAND_PREMIUM = {
    "Toyota": 1.0, "Honda": 0.95, "Ford": 0.85, "BMW": 1.8,
    "Mercedes": 2.0, "Chevrolet": 0.80, "Hyundai": 0.75,
    "Kia": 0.72, "Nissan": 0.88, "Audi": 1.75,
}
FUEL_MULT = {"gasoline": 1.0, "diesel": 1.1, "hybrid": 1.15, "electric": 1.25}
TRANS_MULT = {"automatic": 1.05, "manual": 0.95, "cvt": 1.0}
COND_MULT  = {"excellent": 1.2, "good": 1.0, "fair": 0.75, "poor": 0.50}


def _generate_records(n: int) -> pd.DataFrame:
    # ── Raw feature generation ─────────────────────────────────────────────────
    year           = np.random.randint(2000, 2024, n)
    mileage        = np.random.uniform(500, 200_000, n).round(0)
    engine_size    = np.random.choice([1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], n)
    horsepower     = np.random.randint(80, 500, n)
    # Probabilities reflect real-world fleet mix
    fuel_type      = np.random.choice(FUEL_TYPES, n, p=[0.55, 0.20, 0.15, 0.10])
    transmission   = np.random.choice(TRANSMISSIONS, n, p=[0.65, 0.20, 0.15])
    brand          = np.random.choice(BRANDS, n)
    condition      = np.random.choice(CONDITIONS, n, p=[0.30, 0.40, 0.20, 0.10])
    accident_count = np.random.choice([0,1,2,3,4,5], n, p=[0.50,0.25,0.12,0.07,0.04,0.02])
    num_owners     = np.random.choice([1,2,3,4,5],   n, p=[0.40,0.30,0.18,0.08,0.04])

    # ── Deterministic price formula ────────────────────────────────────────────
    base_price = (
        5_000
        + (year - 2000) * 800    # each newer year adds $800
        + engine_size * 2_000    # each litre of engine adds $2,000
        + horsepower * 30        # each HP adds $30
        - mileage * 0.06         # each mile reduces by $0.06
        - accident_count * 1_500 # each accident reduces by $1,500
        - (num_owners - 1) * 600 # each additional owner reduces by $600
    )

    # Apply multiplicative brand/fuel/transmission/condition modifiers
    price = (
        base_price
        * np.array([BRAND_PREMIUM[b] for b in brand])
        * np.array([FUEL_MULT[f]     for f in fuel_type])
        * np.array([TRANS_MULT[t]    for t in transmission])
        * np.array([COND_MULT[c]     for c in condition])
        + np.random.normal(0, 1_500, n)   # ±$1,500 Gaussian noise
    )

    # Clip to realistic bounds — no $200 car, no $200,000 car in this dataset
    price = np.clip(price, 500, 120_000).round(2)

    return pd.DataFrame({
        "year":           year.astype(int),
        "mileage":        mileage.astype(int),
        "engine_size":    engine_size,
        "horsepower":     horsepower.astype(int),
        "fuel_type":      fuel_type,
        "transmission":   transmission,
        "brand":          brand,
        "condition":      condition,
        "accident_count": accident_count.astype(int),
        "num_owners":     num_owners.astype(int),
        "price":          price,
    })


def generate_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    full = _generate_records(10_000)
    full = full.sample(frac=1, random_state=SEED).reset_index(drop=True)

    train = full.iloc[:8_000].copy()   # 80% for training
    test  = full.iloc[8_000:].copy()   # 20% for evaluation

    # Inference rows: no price column, add unique row_id for tracking
    inference = _generate_records(500).drop(columns=["price"])
    inference.insert(0, "row_id", [f"inf_{i:05d}" for i in range(len(inference))])

    return train, test, inference
```

### Running with options

```bash
# Full run — generates data + uploads to BigQuery
python data/generate_and_upload_data.py --project classdemo-425210

# Generate locally only (no GCP required — good for local testing)
python data/generate_and_upload_data.py --project classdemo-425210 --local-only

# Use a different BigQuery dataset
python data/generate_and_upload_data.py --project classdemo-425210 --dataset my_dataset

# Specify BQ location (default is US)
python data/generate_and_upload_data.py --project classdemo-425210 --location EU
```

---

## 14. Training Pipeline — All 7 Stages Explained

The training pipeline is defined in `pipelines/training_pipeline.py` and compiled to `compiled_pipelines/training_pipeline.yaml`. Each stage runs in an **isolated Docker container** on Vertex AI. Stages communicate by passing file paths as KFP `Dataset`, `Model`, and `Metrics` artifacts stored in GCS.

```
Total time: ~40–45 minutes end-to-end
Each stage spins up a fresh VM, installs packages, runs, then terminates.
```

### Stage 1: Data Ingestion (`data_ingestion_op`)

**File:** `components/data_ingestion.py`
**Container:** `python:3.10-slim`
**Duration:** ~3 min
**CPU/RAM:** 2 vCPU / 8 GB

**What it does:**
1. Connects to BigQuery and runs `SELECT * FROM car_prices_train` and `SELECT * FROM car_prices_test`
2. Writes both DataFrames as CSV files to the KFP artifact output paths (GCS)
3. Also uploads named copies to `gs://.../data/train/` and `gs://.../data/test/` for the Vertex AI Dataset reference
4. Registers a `TabularDataset` in Vertex AI Datasets panel (non-fatal — pipeline continues if this fails)

**Why it exists:** Separates data access from model logic. Caching means if the BQ tables haven't changed, this stage is skipped on re-runs.

**Outputs:**
- `train_data` → GCS path to `car_prices_train.csv`
- `test_data` → GCS path to `car_prices_test.csv`
- `vertex_dataset_resource_name` → JSON with GCS URIs and Vertex AI Dataset ID

---

### Stage 2: Data Preprocessing (`data_preprocessing_op`)

**File:** `components/data_preprocessing.py`
**Container:** `python:3.10-slim`
**Duration:** ~2 min
**CPU/RAM:** 4 vCPU / 16 GB

**What it does:**
1. Reads `train_data.csv` and `test_data.csv` from Stage 1
2. Engineers 3 new features:
   - `car_age = 2024 - year` (age is more predictive than the raw year)
   - `mileage_per_year = mileage / car_age` (usage rate — a 3-year-old car with 90k miles is different from a 15-year-old car with the same mileage)
   - `hp_per_liter = horsepower / engine_size` (power density — captures if an engine is efficiently powerful)
3. Builds a `ColumnTransformer`:
   - **Numeric pipeline:** `SimpleImputer(median)` → `StandardScaler()` applied to 9 numeric features
   - **Categorical pipeline:** `SimpleImputer(most_frequent)` → `OrdinalEncoder(handle_unknown)` applied to 4 categorical features
4. **Fits the transformer on train only** (to prevent data leakage), transforms both train and test
5. Saves the fitted transformer as `preprocessor.pkl` to **two locations**:
   - Run-specific KFP artifact path (for this pipeline run's lineage)
   - Fixed path `gs://.../models/latest/preprocessor.pkl` (so inference always finds the latest one)
6. Logs statistics to Vertex AI Experiments

**Why StandardScaler for numerics?** XGBoost doesn't require scaling — trees are scale-invariant. But saving a fitted scaler means the inference pipeline can confirm it's using the same feature order and that the sklearn Pipeline works end-to-end.

**Why OrdinalEncoder (not OneHotEncoder)?** XGBoost handles ordinal-encoded categories efficiently. OneHotEncoder would create many sparse columns and is more common with linear models.

**Outputs:**
- `preprocessed_train` → CSV with scaled features + price
- `preprocessed_test` → CSV with scaled features + price
- `preprocessor_artifact` → `.pkl` containing the fitted ColumnTransformer + metadata dict

---

### Stage 3: Model Training (`model_training_op`)

**File:** `components/model_training.py`
**Container:** `python:3.10-slim`
**Duration:** ~5 min
**CPU/RAM:** 8 vCPU / 32 GB

**What it does:**
1. Reads preprocessed training data from Stage 2
2. Starts a Vertex AI Experiment run (with UUID suffix to prevent collision on retries)
3. Logs hyperparameters: `n_estimators, max_depth, learning_rate, subsample, colsample_bytree, min_child_weight`
4. Splits training data 90/10 for early stopping evaluation
5. Trains `XGBRegressor` with `eval_set` for early stopping monitoring
6. Computes training metrics: RMSE, MAE, R²
7. **Bundles preprocessor + trained XGBRegressor into a single sklearn `Pipeline`**:
   ```python
   full_pipeline = Pipeline([
       ("preprocessor", preprocessor),   # the fitted ColumnTransformer from Stage 2
       ("model", xgb_model),             # the trained XGBRegressor
   ])
   ```
8. Saves `full_pipeline` as `model.pkl` — this is the production artifact
9. Saves feature importances as JSON

**Why bundle into a Pipeline?** The serving container and inference code call `pipeline.predict(raw_features)`. The Pipeline applies preprocessing internally, so callers never need to know about the ColumnTransformer. This prevents the "double preprocessing" bug.

**Outputs:**
- `trained_model` → `model.pkl` containing the full sklearn Pipeline
- `training_metrics` → RMSE, MAE, R², training time
- `feature_importance` → JSON ranking features by XGBoost importance score

---

### Stage 4: Model Evaluation (`model_evaluation_op`)

**File:** `components/model_evaluation.py`
**Container:** `python:3.10-slim`
**Duration:** ~2 min
**CPU/RAM:** default

**What it does:**
1. Loads `model.pkl` (the full Pipeline) from Stage 3
2. Reads preprocessed test data from Stage 2
3. Predicts on the test set (uses `pipeline.named_steps["model"].predict()` directly since test data is already preprocessed)
4. Computes:
   - **RMSE** (Root Mean Squared Error) — penalises large errors heavily
   - **MAE** (Mean Absolute Error) — average dollar error
   - **R²** (Coefficient of Determination) — 1.0 is perfect, 0.0 = constant prediction
   - **MAPE** (Mean Absolute Percentage Error) — percentage error
   - **within_2k_pct** — % of predictions within $2,000 of actual price
5. **Deployment gate:**
   ```
   if RMSE <= 4500 AND R² >= 0.80:
       deploy_decision = "deploy"
   else:
       deploy_decision = "reject"
   ```
   If rejected, the pipeline ends here — no model is registered or deployed
6. Logs all metrics to Vertex AI Experiments

**Why these thresholds?** RMSE ≤ $4,500 means the average error is less than ~18% on a ~$25k average car. R² ≥ 0.80 means the model explains at least 80% of price variance. Below these, the model is not useful enough to deploy.

**Outputs:**
- `deploy_decision` → string: `"deploy"` or `"reject"` (controls pipeline branching)
- `test_rmse` → float (passed to Model Registry for labeling)
- `test_r2` → float (passed to Model Registry for labeling)
- `evaluation_metrics` → all computed metrics

---

### Stage 5: Model Registry (`model_registry_op`)

**Only runs if Stage 4 outputs `deploy_decision == "deploy"`.**

**File:** `components/model_registry.py`
**Container:** `python:3.10-slim`
**Duration:** ~3 min
**CPU/RAM:** default

**What it does:**
1. Copies `model.pkl` from the KFP artifact path to a permanent GCS path: `gs://.../models/{run-id}/model.pkl`
2. Checks if a model named `used-car-price-xgb` already exists in the Vertex AI Model Registry
   - **If yes:** Uploads as a new **version** of the existing model (version 2, 3, 4, …)
   - **If no:** Creates the model fresh (version 1)
3. Tags the model with labels: `experiment`, `pipeline_run`, `framework=xgboost`, `task=regression`
4. Sets the model description to include RMSE and R² for quick identification in the console
5. Writes model info JSON: resource name, version ID, GCS artifact URI

**Why version the model?** Every training run that passes the gate creates a new version. This gives you a full audit trail — you can roll back to any previous version by looking up its artifact URI in the registry.

**Outputs:**
- `model_resource_name` → full resource name (`projects/.../models/{id}`)
- `model_version_id` → numeric version within the model

---

### Stage 6: Deploy to Staging (`model_serving_op`, environment="staging")

**File:** `components/model_serving.py`
**Container:** `python:3.10-slim`
**Duration:** ~12 min (endpoint deployment is synchronous)
**CPU/RAM:** default

**What it does:**
1. Looks up endpoint `used-car-staging-endpoint` by display name
   - If it doesn't exist → creates it
   - If it exists → undeployes the current model version
2. Deploys the new model version with:
   - `machine_type = n1-standard-2`
   - `min_replica_count = 1`
   - `traffic_percentage = 100`
   - `sync = True` (waits until the endpoint reports healthy before continuing)

**Why sync=True?** Ensures the endpoint is actually ready before Stage 7 starts. If async, Stage 7 might try to deploy to production while staging is still initialising.

**Why 12 minutes?** Vertex AI needs to: provision a VM, pull the serving container image, load the model pickle, start the HTTP server, run health checks, and switch traffic. This is all managed by Google — no Kubernetes config needed.

---

### Stage 7: Deploy to Production (`model_serving_op`, environment="production")

**Only runs if `promote_to_production == True`.**

**File:** `components/model_serving.py`
**Container:** `python:3.10-slim`
**Duration:** ~12 min
**CPU/RAM:** default

Identical to Stage 6 but targets `used-car-production-endpoint`. This stage runs **after** Stage 6 completes (`serving_prod.after(serving_staging)`).

**Production vs Staging:**
- Production endpoint receives the inference pipeline's online predictions
- Staging endpoint is available for manual testing, shadow traffic, A/B experiments
- Both are always in sync (same model version) after each successful training run

---

## 15. Training Pipeline Parameters — Every Field

These parameters are passed when submitting the pipeline. The `run_training_pipeline.py` script reads most of them from `config/config.yaml`.

| Parameter | Type | Default | Source | Purpose |
|-----------|------|---------|--------|---------|
| `project_id` | str | — | required | GCP project ID for all API calls |
| `region` | str | `us-central1` | config | Vertex AI region — all resources must match |
| `staging_bucket` | str | — | required | GCS bucket URI for all artifacts |
| `bq_dataset` | str | `used_car_mlops` | config | BigQuery dataset name |
| `bq_train_table` | str | `car_prices_train` | config | Table with 8,000 training rows |
| `bq_test_table` | str | `car_prices_test` | config | Table with 2,000 test rows |
| `vertex_dataset_name` | str | `used-car-prices-dataset` | config | Display name for Vertex AI Dataset |
| `experiment_name` | str | `used-car-price-prediction` | config | Vertex AI Experiment to log runs to |
| `model_name` | str | `used-car-price-xgb` | config | Model Registry display name |
| `serving_container_image` | str | `sklearn-cpu.1-3:latest` | config | Pre-built serving container for endpoints |
| `pipeline_run_id` | str | auto | CI/CD | Unique run identifier (e.g. `gh-abc123-20260527`) — used in Experiment run names and artifact paths |
| `n_estimators` | int | `300` | config | Number of boosting trees. Higher = potentially more accurate but slower and more likely to overfit |
| `max_depth` | int | `6` | config | Max depth per tree. Higher = more complex patterns but more overfitting risk |
| `learning_rate` | float | `0.05` | config | Shrinkage factor. Lower = slower learning, needs more trees, better generalisation |
| `subsample` | float | `0.8` | config | Fraction of training rows used per tree. < 1.0 reduces overfitting |
| `colsample_bytree` | float | `0.8` | config | Fraction of features used per tree. < 1.0 reduces overfitting |
| `min_child_weight` | int | `3` | config | Minimum sum of instance weights in a leaf. Higher = more conservative trees |
| `rmse_threshold` | float | `4500.0` | config | If test RMSE exceeds this, pipeline stops after Stage 4. Prevents deploying a bad model |
| `r2_threshold` | float | `0.80` | config | If test R² is below this, pipeline stops. Ensures the model has meaningful explanatory power |
| `serving_machine_type` | str | `n1-standard-2` | config | VM type for endpoint replicas. 2 vCPUs, 7.5 GB RAM |
| `staging_min_replicas` | int | `1` | config | Min active VMs behind staging endpoint (1 = cold-start possible) |
| `staging_max_replicas` | int | `1` | config | Max VMs behind staging (fixed at 1 for dev) |
| `prod_min_replicas` | int | `1` | config | Min active VMs behind production endpoint |
| `prod_max_replicas` | int | `2` | config | Max VMs — auto-scales up to this under load |
| `promote_to_production` | bool | `True` | CI flag | Set to `False` to deploy to staging only (for manual review before production) |

---

## 16. Inference Pipeline — All 4 Stages Explained

The inference pipeline is defined in `pipelines/inference_pipeline.py` and compiled to `compiled_pipelines/inference_pipeline.yaml`. It is submitted by the Cloud Function whenever new rows appear in BigQuery.

```
Total time: ~7 minutes (batch mode with 500 rows)
```

### Stage 1: Check New BQ Data (`check_new_data_op`)

**Container:** `python:3.10-slim`
**Duration:** ~30 sec

**What it does:**
```sql
SELECT inf.*
FROM car_prices_inference inf
LEFT JOIN car_prices_inference_processed proc USING (row_id)
WHERE proc.row_id IS NULL
ORDER BY inf.row_id
```
Fetches all unprocessed rows (rows in `car_prices_inference` that have no matching entry in `car_prices_inference_processed`). Returns `row_count` and `inference_mode`:
- `inference_mode = "online"` if `row_count < batch_threshold` (default 100)
- `inference_mode = "batch"` if `row_count >= batch_threshold`

If `row_count == 0`, the pipeline exits cleanly (the Cloud Function already checked this, but the pipeline checks again for safety).

**Outputs:** `row_count` (int), `inference_mode` (str), `new_data` (CSV of unprocessed rows)

---

### Stage 2: Preprocess (`preprocess_inference_op`)

**Container:** `python:3.10-slim`
**Duration:** ~1 min

**What it does:**
1. Downloads `preprocessor.pkl` from `PREPROCESSOR_GCS_PATH` to read the column order and metadata
2. Engineers the same 3 features as the training pipeline:
   ```python
   df["car_age"]          = 2024 - df["year"]
   df["mileage_per_year"] = df["mileage"] / df["car_age"].replace(0, 1)
   df["hp_per_liter"]     = df["horsepower"] / df["engine_size"]
   ```
3. Selects columns in the exact order the model was trained on: `NUMERIC_FEATURES + CATEGORICAL_FEATURES`
4. **Does NOT call `preprocessor.transform()`** — the full sklearn Pipeline handles scaling/encoding internally when `.predict()` is called

**Critical note — why NOT transform here?** The saved model is a `sklearn.pipeline.Pipeline(preprocessor + model)`. When you call `pipeline.predict(X)`, it:
1. Applies the ColumnTransformer (StandardScaler + OrdinalEncoder) to X → scaled features
2. Passes scaled features to XGBRegressor

If you transformed here too, the pipeline would scale already-scaled data — producing garbage predictions. The preprocessing component only does feature engineering (arithmetic on raw columns), not scaling.

**Outputs:** `preprocessed_inference` (CSV with raw+engineered features, row_id preserved)

---

### Stage 3a: Online Prediction (`online_prediction_op`)

**Only runs if `inference_mode == "online"` (< 100 rows)**

**Container:** `python:3.10-slim`
**Duration:** ~1 min

**What it does:**
1. Reads the preprocessed CSV
2. Calls the Vertex AI production endpoint in batches of 50 rows:
   ```python
   endpoint = aip.Endpoint(endpoint_name=endpoint_id)
   response = endpoint.predict(instances=batch.values.tolist())
   ```
3. The endpoint runs the full sklearn Pipeline internally (preprocessing + XGBoost)
4. Collects all predictions

**Why batch size 50?** Vertex AI online prediction has a payload size limit. 50 rows of ~13 features is safely within limits.

---

### Stage 3b: Batch Prediction (`batch_prediction_op`)

**Only runs if `inference_mode == "batch"` (≥ 100 rows)**

**Container:** `python:3.10-slim`
**Duration:** ~3 min
**Packages:** `scikit-learn==1.4.2, xgboost==2.0.3, joblib==1.4.2, google-cloud-storage, pandas`

**What it does:**
1. Uses `aip.Model(model_resource_name).uri` to get the GCS path of the model artifact
2. Downloads `model.pkl` directly from GCS:
   ```python
   pipeline = joblib.load(io.BytesIO(
       storage.Client().bucket(bucket).blob(blob_path).download_as_bytes()
   ))
   ```
3. Calls `pipeline.predict(feature_df)` locally inside the KFP container
4. **Passes a pandas DataFrame, not a numpy array** — the ColumnTransformer inside the Pipeline was fitted with column names and needs a DataFrame to resolve them

**Why local scoring instead of Vertex AI Batch Prediction service?** The `sklearn-cpu.1-3` pre-built serving container is incompatible with a pickled sklearn `Pipeline` containing XGBoost 2.0.3. It raises `'numpy.ndarray' object has no attribute 'predict'` on every prediction request. Running prediction locally with matching library versions (`sklearn==1.4.2`, `xgboost==2.0.3`) is reliable and ~5× faster (no VM spin-up wait).

**Outputs:** `predictions` (CSV: row_id, predicted_price), `prediction_metrics`

---

### Stage 4: Store Predictions (`store_predictions_op`)

**Container:** `python:3.10-slim`
**Duration:** ~1 min

**What it does:**
1. Reads the predictions CSV from Stage 3a or 3b
2. Adds metadata columns:
   ```python
   pred_df["model_version"]   = model_resource_name.split("/models/")[-1]
   pred_df["pipeline_run_id"] = pipeline_run_id
   pred_df["prediction_ts"]   = pd.Timestamp.utcnow()  # pandas Timestamp, not ISO string
   ```
3. Appends to `car_predictions` table in BigQuery (`WRITE_APPEND`)
4. Appends to `car_prices_inference_processed` table (marks rows as done)

**Why `pd.Timestamp.utcnow()` and not `datetime.now().isoformat()`?** PyArrow (used internally by the BigQuery Python client to convert DataFrames to Parquet for upload) cannot automatically cast a plain Python string like `"2026-05-27T09:57:30+00:00"` to a BigQuery `TIMESTAMP` column. It expects a pandas-native timestamp. `pd.Timestamp.utcnow()` returns a proper `pandas.Timestamp` object that pyarrow handles natively.

---

## 17. Inference Pipeline Parameters — Every Field

| Parameter | Source | Purpose |
|-----------|--------|---------|
| `project_id` | Cloud Function env | GCP project for all API calls |
| `region` | Cloud Function env | Vertex AI region |
| `staging_bucket` | Cloud Function env | GCS bucket for pipeline artifacts |
| `bq_dataset` | Cloud Function env | BigQuery dataset (`used_car_mlops`) |
| `inference_table` | Cloud Function env | Table with unscored rows (`car_prices_inference`) |
| `processed_table` | Cloud Function env | Dedup tracking table (`car_prices_inference_processed`) |
| `predictions_table` | Cloud Function env | Destination for predictions (`car_predictions`) |
| `model_resource_name` | `MODEL_RESOURCE_NAME` secret | Used to look up `model.pkl` GCS path via `model.uri` |
| `endpoint_id` | `PRODUCTION_ENDPOINT_ID` secret | Which Vertex AI endpoint to call for online prediction |
| `preprocessor_gcs_path` | `PREPROCESSOR_GCS_PATH` secret | GCS path to `preprocessor.pkl` — needed for column name metadata |
| `batch_threshold` | Cloud Function env | Row count above which batch mode is used (default 100) |
| `batch_machine_type` | config | Kept for pipeline signature compatibility (unused — batch runs locally) |
| `batch_starting_replicas` | config | Kept for pipeline signature compatibility (unused) |
| `batch_max_replicas` | config | Kept for pipeline signature compatibility (unused) |
| `pipeline_run_id` | Cloud Function (generated) | Unique ID written to `car_predictions.pipeline_run_id` column |

---

## 18. Cloud Function — The Inference Trigger

**File:** `triggers/bq_trigger_function/main.py`
**Deployed as:** Cloud Functions Gen2 (Cloud Run backed), Python 3.11

The Cloud Function is the glue between Cloud Scheduler and Vertex AI Pipelines. It's a lightweight HTTP handler (~100 lines) that does one thing: check BigQuery and submit a pipeline if there's work to do.

### How It's Triggered

```
Cloud Scheduler
  └─ Fires every 15 minutes: */15 * * * * (America/New_York)
  └─ HTTP POST to https://bq-inference-trigger-quliwmfqtq-uc.a.run.app
       └─ Function checks BigQuery
       └─ If new rows: submit Vertex AI PipelineJob
       └─ If no rows: return 200 "No new rows"
```

### Environment Variables (set during `gcloud functions deploy`)

| Variable | Value | Set From |
|----------|-------|---------|
| `PROJECT_ID` | `classdemo-425210` | `GCP_PROJECT_ID` secret |
| `REGION` | `us-central1` | `GCP_REGION` secret |
| `STAGING_BUCKET` | `gs://classdemo-425210-mlops-artifacts` | `GCS_BUCKET` secret |
| `BQ_DATASET` | `used_car_mlops` | hardcoded in workflow |
| `COMPILED_INFERENCE_YAML_GCS` | `gs://.../compiled_pipelines/inference_pipeline.yaml` | derived from `GCS_BUCKET` |
| `PRODUCTION_ENDPOINT_ID` | `4301826599289880576` | `PRODUCTION_ENDPOINT_ID` secret |
| `MODEL_RESOURCE_NAME` | `projects/.../models/699817710602682368` | `MODEL_RESOURCE_NAME` secret |
| `PREPROCESSOR_GCS_PATH` | `gs://.../models/latest/preprocessor.pkl` | `PREPROCESSOR_GCS_PATH` secret |
| `BATCH_THRESHOLD` | `100` | hardcoded in workflow |

### Key Implementation Notes

1. **Why `template_path` accepts a GCS URI directly:** `aip.PipelineJob(template_path="gs://...")` downloads and parses the YAML internally. No local download step needed — but `PyYAML` must be in `requirements.txt` even for GCS paths (the SDK uses it internally).

2. **Why `service_account` must be explicit:**
   ```python
   pipeline_job.submit(service_account=f"vertex-mlops-sa@{PROJECT_ID}.iam.gserviceaccount.com")
   ```
   Without this, Vertex AI defaults to the Compute Engine default SA (`{project_number}-compute@developer.gserviceaccount.com`), which has no GCS or BigQuery permissions — every pipeline job would fail with 403.

3. **Safety check before submitting:** The function returns HTTP 412 if `MODEL_RESOURCE_NAME` or `PRODUCTION_ENDPOINT_ID` are empty strings, preventing the pipeline from starting without proper configuration.

### Function Requirements

```
functions-framework==3.8.1     # HTTP trigger framework (wraps the function)
google-cloud-aiplatform==1.60.0 # submit PipelineJob, look up Model
google-cloud-bigquery==3.25.0   # check for unprocessed rows
google-cloud-storage==2.17.0    # (available if needed for GCS ops)
PyYAML>=6.0                     # REQUIRED: aip.PipelineJob parses YAML internally
```

---

## 19. CI/CD — GitHub Actions Workflow

**File:** `.github/workflows/mlops_pipeline.yml`

### When It Runs

| Trigger | Condition | What Runs |
|---------|-----------|-----------|
| `push` to `main` | Changed files in `components/**`, `pipelines/**`, or `config/config.yaml` | Both jobs |
| `workflow_dispatch` | Manual trigger from GitHub UI | Both jobs; UI inputs control `run_training` and `promote_to_production` |

**Why path filtering?** The workflow only runs when ML-relevant files change. Pushing a README update or a `.gitignore` change does not re-train the model.

### Job 1: `lint-and-validate`

Runs fast (< 2 min) on every push to catch errors before any GCP calls.

```yaml
- name: Ruff lint
  run: ruff check components/ pipelines/ scripts/ --select=E,W,F --ignore=E501
```
Checks for syntax errors, undefined variables, unused imports. `--ignore=E501` skips line length checks (ML code often has long strings).

```yaml
- name: Validate pipeline imports (dry-run compile check)
  run: |
    python - <<'EOF'
    from pipelines.training_pipeline  import training_pipeline
    from pipelines.inference_pipeline import inference_pipeline
    print("Pipeline imports OK")
    EOF
```
Imports the pipeline functions (which import all components) to verify no syntax or import errors exist without actually running them.

### Job 2: `compile-and-deploy` (needs Job 1)

**Step 1: Authenticate to GCP**
```yaml
- uses: google-github-actions/auth@v2
  with:
    workload_identity_provider: ${{ secrets.WIF_PROVIDER }}
    service_account:            ${{ secrets.WIF_SERVICE_ACCOUNT }}
```
Exchanges GitHub's OIDC JWT for a GCP access token using Workload Identity Federation. No JSON keys stored anywhere.

**Step 2: Compile both pipelines and upload to GCS**
```bash
python scripts/compile_pipelines.py \
  --upload \
  --gcs-prefix "${{ secrets.GCS_BUCKET }}/compiled_pipelines"
```
Compiles `training_pipeline.yaml` and `inference_pipeline.yaml` and uploads both to GCS. The Cloud Function references the inference YAML in GCS.

**Step 3: Submit Training Pipeline (fire-and-forget)**
```bash
python scripts/run_training_pipeline.py \
  --project  "${PROJECT_ID}" \
  --bucket   "${GCS_BUCKET}" \
  --region   "${{ env.GCP_REGION }}" \
  --run-id   "${{ steps.run_id.outputs.run_id }}"
```
Submits the pipeline job to Vertex AI and returns immediately. CI/CD does not wait for the ~40-minute training to complete. You monitor progress in the Vertex AI Console.

**Run ID format:** `gh-{short-sha}-{timestamp}` (e.g., `gh-47ff85b2-20260527064207`). This makes it easy to trace a Vertex AI run back to the exact git commit that triggered it.

**Step 4: Deploy/update the Cloud Function**
```bash
gcloud functions deploy "bq-inference-trigger" \
  --gen2 \
  --runtime=python311 \
  --region="${REGION}" \
  --source="triggers/bq_trigger_function" \
  --entry-point=trigger_inference_pipeline \
  --trigger-http \
  --allow-unauthenticated \
  --service-account="${SA_EMAIL}" \
  --timeout=540s \
  --memory=512Mi \
  --set-env-vars="PROJECT_ID=...,PRODUCTION_ENDPOINT_ID=...,MODEL_RESOURCE_NAME=...,..."
```
Deploys (or updates) the Cloud Function with the latest code and all environment variables from secrets. If `PRODUCTION_ENDPOINT_ID` or `MODEL_RESOURCE_NAME` secrets are not yet set (first push before training), the function deploys with empty values and returns 412 on invocation until they're configured.

---

## 20. Running Pipelines Manually

### Trigger Training Manually

```bash
cd mlops_gcp_vertexai

python scripts/run_training_pipeline.py \
  --project classdemo-425210 \
  --bucket  gs://classdemo-425210-mlops-artifacts \
  --region  us-central1

# Options:
#   --run-id my-experiment-01     Custom run ID
#   --no-promote                  Deploy to staging only, skip production
#   --compiled-yaml path/to.yaml  Use a specific compiled YAML (default: compiled_pipelines/training_pipeline.yaml)
```

### Compile Pipelines Manually

```bash
# Compile only (no upload)
python scripts/compile_pipelines.py

# Compile and upload to GCS
python scripts/compile_pipelines.py \
  --upload \
  --gcs-prefix "gs://classdemo-425210-mlops-artifacts/compiled_pipelines"
```

### Trigger Inference Manually

```bash
# Option A: Call the Cloud Function (same as Cloud Scheduler)
curl -s -X POST "https://bq-inference-trigger-quliwmfqtq-uc.a.run.app"

# Option B: Submit inference pipeline directly
python - <<'EOF'
import google.cloud.aiplatform as aip
aip.init(project="classdemo-425210", location="us-central1",
         staging_bucket="gs://classdemo-425210-mlops-artifacts")
job = aip.PipelineJob(
    display_name="manual-inference-test",
    template_path="gs://classdemo-425210-mlops-artifacts/compiled_pipelines/inference_pipeline.yaml",
    pipeline_root="gs://classdemo-425210-mlops-artifacts/pipeline_root/inference",
    parameter_values={
        "project_id":            "classdemo-425210",
        "region":                "us-central1",
        "staging_bucket":        "gs://classdemo-425210-mlops-artifacts",
        "endpoint_id":           "4301826599289880576",
        "model_resource_name":   "projects/624988724335/locations/us-central1/models/699817710602682368",
        "preprocessor_gcs_path": "gs://classdemo-425210-mlops-artifacts/models/latest/preprocessor.pkl",
        "bq_dataset":            "used_car_mlops",
        "inference_table":       "car_prices_inference",
        "predictions_table":     "car_predictions",
        "processed_table":       "car_prices_inference_processed",
        "batch_threshold":       100,
        "pipeline_run_id":       "manual-test-001",
    },
    enable_caching=False,
)
job.submit(service_account="vertex-mlops-sa@classdemo-425210.iam.gserviceaccount.com")
print("Submitted:", job.resource_name)
EOF
```

### Insert Test Rows for Inference

```bash
# Add 2 rows — triggers online mode (< 100 rows)
bq query --use_legacy_sql=false --project=classdemo-425210 "
INSERT INTO \`classdemo-425210.used_car_mlops.car_prices_inference\`
  (row_id, year, mileage, engine_size, horsepower, fuel_type,
   transmission, brand, condition, accident_count, num_owners)
VALUES
  ('test_001', 2019, 45000, 2.0, 150, 'gasoline', 'automatic', 'Toyota', 'good', 0, 1),
  ('test_002', 2020, 30000, 1.5, 130, 'hybrid',   'cvt',       'Honda',  'excellent', 0, 1)
"
```

```python
# Insert 150 rows in Python — triggers batch mode (≥ 100 rows)
from google.cloud import bigquery
import random

client = bigquery.Client(project="classdemo-425210")
brands = ["Toyota","Honda","Ford","BMW","Mercedes","Audi","Nissan","Hyundai"]
fuels  = ["gasoline","diesel","hybrid","electric"]
trans  = ["automatic","manual","cvt"]
conds  = ["excellent","good","fair","poor"]

rows = [{
    "row_id":         f"batch_{i:05d}",
    "year":           random.randint(2010, 2023),
    "mileage":        random.randint(5000, 200000),
    "engine_size":    round(random.uniform(1.0, 5.0), 1),
    "horsepower":     random.randint(100, 400),
    "fuel_type":      random.choice(fuels),
    "transmission":   random.choice(trans),
    "brand":          random.choice(brands),
    "condition":      random.choice(conds),
    "accident_count": random.randint(0, 3),
    "num_owners":     random.randint(1, 4),
} for i in range(150)]

errors = client.insert_rows_json("classdemo-425210.used_car_mlops.car_prices_inference", rows)
print("Errors:", errors if errors else "None — 150 rows inserted, batch pipeline will trigger within 15 min")
```

### Query Predictions

```bash
# Summary stats
bq query --use_legacy_sql=false --project=classdemo-425210 "
SELECT
  COUNT(*)                        AS total_predictions,
  ROUND(AVG(predicted_price), 2)  AS avg_price,
  ROUND(MIN(predicted_price), 2)  AS min_price,
  ROUND(MAX(predicted_price), 2)  AS max_price,
  COUNT(CASE WHEN predicted_price IS NULL THEN 1 END) AS null_count
FROM \`classdemo-425210.used_car_mlops.car_predictions\`
"

# Latest 10 predictions
bq query --use_legacy_sql=false --project=classdemo-425210 "
SELECT row_id, ROUND(predicted_price, 2) AS price, model_version, pipeline_run_id, prediction_ts
FROM \`classdemo-425210.used_car_mlops.car_predictions\`
ORDER BY prediction_ts DESC
LIMIT 10
"

# Check pending (unscored) rows
bq query --use_legacy_sql=false --project=classdemo-425210 "
SELECT COUNT(*) AS pending_rows
FROM \`classdemo-425210.used_car_mlops.car_prices_inference\` i
WHERE NOT EXISTS (
  SELECT 1 FROM \`classdemo-425210.used_car_mlops.car_prices_inference_processed\` p
  WHERE p.row_id = i.row_id
)
"
```

### Update Cloud Function After Training (without a git push)

After a new training run produces a different endpoint ID or model resource name:
```bash
gcloud functions deploy bq-inference-trigger --gen2 \
  --region=us-central1 \
  --project=classdemo-425210 \
  --update-env-vars="PRODUCTION_ENDPOINT_ID=<new_id>,MODEL_RESOURCE_NAME=<new_model_resource_name>"
```

---

## 21. Monitoring & Observability

### Vertex AI Console Links

| What to View | URL |
|-------------|-----|
| All pipeline runs (training + inference) | https://console.cloud.google.com/vertex-ai/pipelines/runs?project=classdemo-425210 |
| Training experiments (RMSE, R² per run) | https://console.cloud.google.com/vertex-ai/experiments?project=classdemo-425210 |
| Model versions | https://console.cloud.google.com/vertex-ai/models?project=classdemo-425210 |
| Endpoints (staging + production) | https://console.cloud.google.com/vertex-ai/endpoints?project=classdemo-425210 |
| Artifact lineage graph | https://console.cloud.google.com/vertex-ai/metadata?project=classdemo-425210 |

### Cloud Function Logs

```bash
# Last 50 function invocations
gcloud functions logs read bq-inference-trigger \
  --region=us-central1 \
  --project=classdemo-425210 \
  --limit=50

# Filter for errors only
gcloud functions logs read bq-inference-trigger \
  --region=us-central1 \
  --project=classdemo-425210 \
  --filter="severity=ERROR"
```

### Pipeline Component Logs

```bash
# Get logs for a specific pipeline run component
gcloud logging read \
  'resource.type="ml_job" AND resource.labels.job_id="<job_id_from_error>"' \
  --project=classdemo-425210 \
  --limit=50 \
  --format="json" | python3 -c "
import sys, json
for e in json.load(sys.stdin):
    msg = e.get('textPayload') or (e.get('jsonPayload') or {}).get('message','')
    if msg.strip(): print(msg)
"
```

---

## 22. Known Issues & Fixes — Complete Debugging Log

All issues encountered during this project, with exact root causes and fixes applied.

### Infrastructure Setup

| # | Issue | Root Cause | Fix |
|---|-------|-----------|-----|
| 1 | `setup_gcp_resources.sh` fails at Python heredoc (line 103) with syntax error | Unquoted `<<PYEOF` — bash interprets Python `str(e)` parentheses as shell subcommand syntax | Use `<<'PYEOF'` (quoted heredoc) to prevent bash interpolation; pass variables via `os.environ` |
| 2 | `WIF provider creation: INVALID_ARGUMENT: attribute condition must reference provider's claims` | GCP security policy now requires `--attribute-condition` on all new OIDC providers to prevent any GitHub repo from authenticating | Add `--attribute-condition="attribute.repository == 'AlienCommunication/mlops_gcp_vertexai'"` |

---

### Pipeline Compilation

| # | Issue | Root Cause | Fix |
|---|-------|-----------|-----|
| 3 | `AttributeError: 'GraphComponent' object has no attribute '__name__'` in `compile_pipelines.py` | KFP v2 `@pipeline` decorator wraps functions into a `GraphComponent` object, not a plain Python function — `__name__` doesn't exist | Use `getattr(pipeline_func, "name", None) or getattr(pipeline_func, "__name__", filename)` |
| 4 | `ImportError: cannot import name 'compile_pipelines' from 'scripts.compile_pipelines'` in `run_training_pipeline.py` | When run as `python scripts/run_training_pipeline.py`, `scripts/` is already on `sys.path` so the module name is just `compile_pipelines` | Change to `from compile_pipelines import compile_pipelines` |

---

### Training Pipeline — Stage 1 (Data Ingestion)

| # | Issue | Root Cause | Fix |
|---|-------|-----------|-----|
| 5 | Component exits with code 1 after ~10 min, no traceback | `google-cloud-storage` imported inside component but not in `packages_to_install` | Add `"google-cloud-storage==2.17.0"` to `data_ingestion_op` packages |
| 6 | `TabularDataset.list()` returns empty when the dataset exists | Filter used `displayName` (camelCase) — the Python SDK filter param uses snake_case | Change filter to `'display_name="{vertex_dataset_name}"'` |
| 7 | Unhandled exception in Dataset registration crashes the component | `TabularDataset.create/list` exceptions propagated — blocked the rest of the pipeline | Wrap dataset registration in `try/except` with a warning; it's a metadata-only step, not mission-critical |

---

### Training Pipeline — Stage 3 (Model Training)

| # | Issue | Root Cause | Fix |
|---|-------|-----------|-----|
| 8 | `AlreadyExists: 409 Context with name ... already exists` on experiment run | Vertex AI retried the component after a transient error; the second attempt tried to create the same experiment context name | Append `uuid.uuid4().hex[:6]` to `experiment_run_name` inside the component: `f"{experiment_run_name}-{uuid.uuid4().hex[:6]}"` |

---

### Training Pipeline — Stage 4 (Model Evaluation)

| # | Issue | Root Cause | Fix |
|---|-------|-----------|-----|
| 9 | Same `AlreadyExists 409` as Stage 3 | Identical retry collision pattern | Unique suffix: `f"{experiment_run_name}-eval-{uuid.uuid4().hex[:6]}"` |

---

### Training Pipeline — Stage 5 (Model Registry)

| # | Issue | Root Cause | Fix |
|---|-------|-----------|-----|
| 10 | `ValueError: No experiment set for this run` | `aip.init()` called without `experiment=experiment_name`; `start_run()` had no context | Add `experiment=experiment_name` to `aip.init()` call |
| 11 | Same `AlreadyExists 409` as Stage 3 | Same pattern | UUID suffix: `f"{experiment_run_name}-reg-{uuid.uuid4().hex[:6]}"` |
| 12 | `serving_container_health_route="/health"` causes endpoint deploy to hang then fail | Pre-built sklearn container listens on `/ping` for health checks; overriding it points health checks at a non-existent path | Remove `serving_container_health_route` and `serving_container_predict_route` from `Model.upload()` — pre-built containers have these baked in |

---

### Training Pipeline — Stage 6+7 (Model Serving)

| # | Issue | Root Cause | Fix |
|---|-------|-----------|-----|
| 13 | Component exits with opaque "exit code 1" | No traceback surfaced in component logs | Added `import traceback; traceback.print_exc()` inside `except Exception` block |
| 14 | `Endpoint.list()` filter returned no results when endpoint existed | Filter used `displayName` (camelCase) | Fixed to `display_name` (snake_case) — same bug class as #6 |
| 15 | `urllib3` version conflict causes SDK HTTP failures | `kfp 2.11.0` requires `urllib3<2.0.0` but pip resolves to 2.x by default | Pin `"urllib3<2.0.0"` in `model_serving_op` packages |

---

### Quota Errors

| # | Issue | Root Cause | Fix |
|---|-------|-----------|-----|
| 16 | `429 CustomModelServingCPUsPerProjectPerRegion` quota exceeded | `n1-standard-4` = 4 vCPUs; staging (1 replica) + production (2 replicas) = 12 vCPUs > project quota of 8 | Changed to `n1-standard-2` (2 vCPUs): staging (2) + production (2) = 4 vCPUs total |

---

### CI/CD Permissions

| # | Issue | Root Cause | Fix |
|---|-------|-----------|-----|
| 17 | `403 storage.buckets.get` on GCS bucket | SA had `roles/storage.objectAdmin` (object-level only) but not bucket-level metadata | Add `roles/storage.admin` to the SA |
| 18 | `403 cloudfunctions.functions.get` — cannot deploy function | SA had `roles/cloudfunctions.invoker` (call-only) but not deploy permissions | Add `roles/cloudfunctions.developer` |
| 19 | `403 run.services.setIamPolicy` — `--allow-unauthenticated` fails | Gen2 Cloud Functions run on Cloud Run; `roles/run.developer` doesn't include IAM policy writes | Add `roles/run.admin` |
| 20 | Gen2 function build fails pushing container image | SA missing Artifact Registry write access | Add `roles/artifactregistry.writer` |

---

### Cloud Function (Inference Trigger)

| # | Issue | Root Cause | Fix |
|---|-------|-----------|-----|
| 21 | `500 ImportError: No module named 'yaml'` — function crashes on every call | `requirements.txt` missing `PyYAML`. `aip.PipelineJob(template_path="gs://...")` parses the YAML internally — PyYAML is required even for GCS URIs | Add `PyYAML>=6.0` to `triggers/bq_trigger_function/requirements.txt` |
| 22 | Inference pipeline fails with `403 storage.objects.get` immediately | `pipeline_job.submit()` called without `service_account=` → Vertex AI used default Compute Engine SA which has no GCS permissions | Add `service_account="vertex-mlops-sa@{PROJECT_ID}.iam.gserviceaccount.com"` to `submit()` |
| 23 | Unnecessary GCS download of pipeline YAML inside function | Original code downloaded YAML to a temp file then passed the local path | Removed temp download; pass GCS URI directly as `template_path` — the SDK handles it |

---

### Inference Pipeline — Components

| # | Issue | Root Cause | Fix |
|---|-------|-----------|-----|
| 24 | `ArrowTypeError: object of type <class 'str'> cannot be converted to int` — TIMESTAMP column fails | `datetime.now(timezone.utc).isoformat()` returns a plain Python string; PyArrow (used by the BQ client) cannot auto-cast ISO strings to TIMESTAMP | Replace with `pd.Timestamp.utcnow()` — pandas-native timestamps are converted by PyArrow natively |
| 25 | All 500 batch predictions produce `NULL` in BigQuery | **Double preprocessing:** `preprocess_inference_op` called `preprocessor.transform()` → already-scaled features → full sklearn Pipeline applied ColumnTransformer again → garbage inputs → garbage outputs OR 500 errors all padded with None | Remove `preprocessor.transform()` from the preprocessing component. Component only does feature engineering (arithmetic). The full Pipeline handles ColumnTransformer when `.predict()` is called |
| 26 | Batch output files all skipped — all predictions NULL | Output file filter was `blob.name.endswith(".jsonl")` — Vertex AI names batch output files `prediction.results-NNNNN-of-NNNNN` (no `.jsonl` extension) | Changed filter to `"errors_stats" in blob.name` to skip only error stat files; read all others |
| 27 | `'numpy.ndarray' object has no attribute 'predict'` on every batch prediction request | `sklearn-cpu.1-3` pre-built serving container is fundamentally incompatible with a pickled sklearn `Pipeline(ColumnTransformer + XGBoost 2.0.3)` | Replaced Vertex AI Batch Prediction service with local scoring inside the KFP component: load `model.pkl` from GCS using `aip.Model.uri`, call `pipeline.predict()` with matching sklearn 1.4.2 + xgboost 2.0.3 |
| 28 | `AttributeError: 'Model' object has no attribute 'artifact_uri'` in `batch_prediction_op` | Vertex AI Python SDK v1.60.0 exposes the model artifact GCS path via `model.uri`, not `model.artifact_uri` (even though the underlying gRPC proto field is named `artifact_uri`) | Change `model_obj.artifact_uri` → `model_obj.uri` |
| 29 | `ValueError: Specifying the columns using strings is only supported for dataframes` | `pipeline.predict(feature_df.values)` passes a numpy array. The `ColumnTransformer` inside the Pipeline was fitted with string column names and cannot index a numpy array by name | Change to `pipeline.predict(feature_df)` — pass the full pandas DataFrame so ColumnTransformer resolves column names correctly |

---

### Demo Project / Data Persistence

| # | Issue | Root Cause | Fix |
|---|-------|-----------|-----|
| 30 | Vertex AI models and endpoints deleted after ~3 days | `classdemo-425210` is a demo/class project with automatic resource cleanup policies | Add GitHub secrets immediately after each successful training run. Preprocessor is copied to a fixed `gs://.../models/latest/preprocessor.pkl` path so it survives across training runs |

---

## 23. Training Run History

| # | Run ID | Pipeline Job | Date | Result | Notes |
|---|--------|-------------|------|--------|-------|
| 1 | `20260524-095311-e5379c` | `used-car-training-pipeline-20260524095312` | 2026-05-24 | ❌ | SA not passed to `PipelineJob.submit()` — 403 immediately |
| 2 | `20260524-125817-1ee138` | `used-car-training-pipeline-20260524125819` | 2026-05-24 | ❌ | data-ingestion-op: missing storage pkg, wrong display_name filter, no try/except |
| 3 | `20260524-131727-63ceba` | `used-car-training-pipeline-20260524131727` | 2026-05-24 | ❌ | model_training_op + eval_op: `AlreadyExists 409` on experiment context (no UUID suffix) |
| 4 | `20260524-133629-e45246` | `used-car-training-pipeline-20260524133631` | 2026-05-24 | ❌ | model_registry_op: `aip.init()` missing `experiment=` parameter |
| 5 | `20260524-142639-4d5b6c` | `used-car-training-pipeline-20260524142640` | 2026-05-24 | ❌ | model_serving_op: serving_container_health_route overridden to `/health` → endpoint health check failed silently |
| 6 | `20260524-145746-7d0eaf` | `used-car-training-pipeline-20260524145747` | 2026-05-24 | ✅ **21 min 41 s** | First full success. Resources auto-deleted after ~3 days |
| 7 | `20260527-103323-fb479a` | `used-car-training-pipeline-20260527103324` | 2026-05-27 | ✅ **41 min 55 s** | Re-run after resource cleanup; fixed-path preprocessor upload added |
| CI | `gh-47ff85b2-20260527064208` | `used-car-training-pipeline-20260527064208` | 2026-05-27 | ✅ | First CI/CD-triggered run; Cloud Function also deployed successfully |

### Latest Live Resources (from CI run)

| Resource | ID / Path |
|----------|-----------|
| Production Endpoint | `4301826599289880576` |
| Staging Endpoint | `3434883671021060096` |
| Model Resource | `projects/624988724335/locations/us-central1/models/699817710602682368` |
| Model Artifact | `gs://classdemo-425210-mlops-artifacts/models/run-gh-47ff85b2-20260527064207/` |
| Preprocessor | `gs://classdemo-425210-mlops-artifacts/models/latest/preprocessor.pkl` |
| Cloud Function URL | `https://bq-inference-trigger-quliwmfqtq-uc.a.run.app` |

> ⚠️ **Demo project warning:** Resources (models + endpoints) may be auto-deleted after ~3 days.
> If endpoints return 404, re-run the training pipeline and update the 3 GitHub secrets.

---

## 24. Inference Run History

| # | Run ID | Pipeline Job | Date | Result | Root Cause / Notes |
|---|--------|-------------|------|--------|--------------------|
| 1 | `inf-20260527-070843-f8944e` | `used-car-inference-pipeline-20260527070845` | 2026-05-27 | ❌ | `pipeline_job.submit()` missing `service_account=` → 403 from default Compute SA |
| 2 | `inf-20260527-072300` | `used-car-inference-pipeline-20260527072300` | 2026-05-27 | ❌ | `store_predictions_op` crashed — `datetime.isoformat()` string rejected by pyarrow for TIMESTAMP column |
| 3 | `inf-20260527-074858-748a05` | `used-car-inference-pipeline-20260527074858` | 2026-05-27 | ❌ | Store succeeded but 500 NULL predictions — sklearn-cpu.1-3 container incompatible with XGBoost 2.0.3 Pipeline |
| 4 | `inf-20260527-090749-4ebc31` | `used-car-inference-pipeline-20260527090750` | 2026-05-27 | ❌ | Switched to local scoring but `aip.Model.artifact_uri` doesn't exist — correct property is `model.uri` |
| 5 | `inf-20260527-092334-669c03` | `used-car-inference-pipeline-20260527092335` | 2026-05-27 | ❌ | `model.uri` fixed but `pipeline.predict(feature_df.values)` stripped column names — ColumnTransformer requires DataFrame |
| 6 | `inf-20260527-095206-0f93a8` | `used-car-inference-pipeline-20260527095206` | 2026-05-27 | ✅ **~7 min** | **First successful end-to-end run.** 500 rows scored, avg $24,788, written to `car_predictions` |

### Inference Run #6 Results

| Metric | Value |
|--------|-------|
| Rows scored | 500 |
| Null predictions | 0 |
| Average predicted price | $24,787.96 |
| Min predicted price | −$2,388.64 (2 rows — unconstrained regression edge case) |
| Max predicted price | $91,276.94 |
| Pipeline duration | ~7 minutes |
| Model version | `699817710602682368` |
| Destination table | `classdemo-425210.used_car_mlops.car_predictions` |

> **Note on 2 negative predictions:** XGBoost regression has no floor constraint. For extreme outlier feature combinations (e.g., very old car, very high mileage, many accidents), the model can predict negative prices. In production, add a post-processing floor: `predicted_price = max(0, predicted_price)`.
