# Used Car Price Prediction — End-to-End MLOps on Vertex AI (Agent Platform)

> XGBoost regression pipeline built with **Kubeflow Pipelines (KFP) v2** on **Google Cloud Vertex AI**.
> Every feature of the Agent Platform is wired up: Pipelines, Experiments, Model Registry, Endpoints, Metadata, Datasets, and Batch Inference.

---

## Setup Progress Tracker

| Step | Description | Status |
|------|-------------|--------|
| 1 | Install gcloud CLI + auth login | ✅ Done |
| 2 | Run setup_gcp_resources.sh (APIs, SA, IAM, bucket, BQ dataset, Experiment) | ✅ Done |
| 3 | Workload Identity Federation (pool + provider + SA binding) | ✅ Done |
| 4 | Add 5 GitHub Actions secrets | ✅ Done |
| 5 | Update config.yaml with real project values | ✅ Done |
| 6 | Generate + upload data to BigQuery (5 tables) | ✅ Done |
| 7 | First manual training pipeline run | ✅ Done (7th attempt — `used-car-training-pipeline-20260527103324`, 9/9 steps, 41m55s) |
| 7a | Add 3 remaining GitHub secrets (endpoint, model, preprocessor) | 🔄 Add manually at github.com/AlienCommunication/mlops_gcp_vertexai/settings/secrets/actions |
| 8 | Push to GitHub → CI/CD runs end to end | ⏳ Pending |
| 9 | Deploy inference trigger (Cloud Function + Cloud Scheduler) | ⏳ Pending |

### GitHub Secrets — Complete List
| Secret | Value | Added |
|--------|-------|-------|
| `GCP_PROJECT_ID` | `classdemo-425210` | ✅ |
| `GCP_REGION` | `us-central1` | ✅ |
| `GCP_STAGING_BUCKET` | `gs://classdemo-425210-mlops-artifacts` | ✅ |
| `WIF_PROVIDER` | `projects/624988724335/locations/global/workloadIdentityPools/github-actions-pool/providers/github-actions-provider` | ✅ |
| `WIF_SERVICE_ACCOUNT` | `vertex-mlops-sa@classdemo-425210.iam.gserviceaccount.com` | ✅ |
| `PRODUCTION_ENDPOINT_ID` | `4301826599289880576` | 🔄 Add now |
| `MODEL_RESOURCE_NAME` | `projects/624988724335/locations/us-central1/models/699817710602682368` | 🔄 Add now |
| `PREPROCESSOR_GCS_PATH` | `gs://classdemo-425210-mlops-artifacts/models/latest/preprocessor.pkl` | 🔄 Add now |

### Training Run History
| Attempt | Run ID | Pipeline Job | Submitted | Outcome |
|---------|--------|-------------|-----------|---------|
| 1st | `20260524-095311-e5379c` | `used-car-training-pipeline-20260524095312` | 2026-05-24 09:53 UTC | ❌ Failed (SA not passed to job) |
| 2nd | `20260524-125817-1ee138` | `used-car-training-pipeline-20260524125819` | 2026-05-24 12:58 UTC | ❌ Failed (AlreadyExists 409 in model_training_op) |
| 3rd | `20260524-131727-63ceba` | `used-car-training-pipeline-20260524131727` | 2026-05-24 13:17 UTC | ❌ Failed (model_registry_op: "No experiment set") |
| 4th | `20260524-133629-e45246` | `used-car-training-pipeline-20260524133631` | 2026-05-24 13:36 UTC | ❌ Failed (model_serving_op: exit code 1 — metadata ECONNREFUSED + wrong health route) |
| 5th | `20260524-142639-4d5b6c` | `used-car-training-pipeline-20260524142640` | 2026-05-24 14:26 UTC | ❌ Failed (`429 CustomModelServingCPUsPerProjectPerRegion quota=8`; staging=4 CPUs + prod=8 CPUs > 8 total) |
| 6th | `20260524-145746-7d0eaf` | `used-car-training-pipeline-20260524145747` | 2026-05-24 14:57 UTC | ✅ SUCCESS — 9/9 steps, 21 min 41 sec — resources auto-deleted by demo project after 3 days |
| 7th | `20260527-103323-fb479a` | `used-car-training-pipeline-20260527103324` | 2026-05-27 10:33 UTC | ✅ **SUCCESS — 9/9 steps, 41 min 55 sec** |

**Successful run console:**
https://console.cloud.google.com/vertex-ai/locations/us-central1/pipelines/runs/used-car-training-pipeline-20260524145747?project=624988724335

### Known Issues & Fixes Applied
| Issue | Fix |
|-------|-----|
| `setup_gcp_resources.sh` step 5 fails — bash interprets Python `()` in unquoted heredoc | Use `<<'PYEOF'` (quoted heredoc) + pass vars via `os.environ` |
| `--attribute-condition` required by GCP for WIF OIDC provider | Added `--attribute-condition="attribute.repository == 'AlienCommunication/mlops_gcp_vertexai'"` |
| `GraphComponent has no attribute '__name__'` in compile_pipelines.py | Use `getattr(pipeline_func, "name", ...)` instead of `pipeline_func.__name__` |
| `from scripts.compile_pipelines import` fails when run as script | Changed to `from compile_pipelines import` (scripts/ already in sys.path) |
| `PIPELINE_STATE_FAILED` immediately (0/9 steps) — SA not passed to job | Added `pipeline_job.submit(service_account=cfg["project"]["service_account"])` |
| `data-ingestion-op` exit code 1 after 10 min — 3 bugs in component | (1) Added `google-cloud-storage==2.17.0` to packages_to_install; (2) Fixed TabularDataset filter from `displayName` to `display_name`; (3) Wrapped Dataset registration in try/except (non-fatal) |
| `model_training_op` / `model_evaluation_op` crash with `AlreadyExists 409` | Vertex AI retried the component and tried to re-create the same metadata context. Fix: append `uuid.uuid4().hex[:6]` to `experiment_run_name` inside each component so every invocation creates a unique context |
| `model_registry_op` crashes with `ValueError: No experiment set for this run` | `aip.init()` was missing `experiment=experiment_name`. Fix: added `experiment=experiment_name` to `aip.init()` in model_registry_op + added UUID suffix to `start_run` call |
| `model_serving_op` had same missing `experiment=` + `experiment_run_name` was not even in the signature | Removed the `start_run` block from serving (endpoint info already returned as named tuple); removed `experiment_run_name` parameter from component signature and pipeline DAG calls |
| `model_serving_op` exits code 1 — pre-built sklearn container uses `/ping` for health, not `/health` | Removed `serving_container_health_route` and `serving_container_predict_route` from `aip.Model.upload()` in model_registry — pre-built containers have routes baked in and overriding them breaks health checks during deploy |
| `model_serving_op` had opaque exit code 1 with no traceback in logs | Added `import traceback` + `traceback.print_exc()` inside try/except around `endpoint.deploy()`; also pinned `urllib3<2.0.0` to avoid SDK HTTP conflicts |
| `Endpoint.list()` filter used `displayName` (camelCase) | Fixed to `display_name` (snake_case) — same bug as TabularDataset.list() |
| `429 CustomModelServingCPUsPerProjectPerRegion` quota exceeded | Project quota is 8 CPUs total for serving. n1-standard-4 × 1 staging + n1-standard-4 × 2 prod = 12 CPUs > 8. Fixed: changed to n1-standard-2 with prod min_replicas=1 (staging=2 + prod=2 = 4 CPUs total) |
| Demo project auto-deletes Vertex AI resources (models, endpoints) after ~3 days | Add GitHub secrets IMMEDIATELY after a successful pipeline run. Preprocessor now also saved to fixed path `gs://.../models/latest/preprocessor.pkl` so it survives run-to-run |

---

## Architecture

```
GitHub Push
    │
    ▼
GitHub Actions CI/CD
    ├── Lint & validate
    ├── Compile KFP pipelines → YAML → GCS
    ├── Submit Training Pipeline to Vertex AI
    └── Deploy Cloud Function (inference trigger)

Training Pipeline (KFP v2)
    ┌──────────────────────────────────────────────────────────┐
    │ 1. Data Ingestion    BigQuery → GCS, register Vertex Dataset
    │ 2. Preprocessing     ColumnTransformer fit + feature eng.
    │ 3. Training          XGBoost, logs → Vertex AI Experiments
    │ 4. Evaluation        Test metrics, RMSE/R² gate
    │    └── [Gate: RMSE ≤ 4500 AND R² ≥ 0.80]
    │ 5. Model Registry    Upload versioned model (visible in Agent Platform)
    │ 6. Staging Deploy    Vertex AI Endpoint (staging)
    │ 7. Prod Deploy       Vertex AI Endpoint (production)
    └──────────────────────────────────────────────────────────┘

Cloud Scheduler (every 15 min)
    │
    ▼
Cloud Function (bq-inference-trigger)
    │   polls BigQuery for unprocessed rows
    │
    ▼
Inference Pipeline (KFP v2)
    ┌──────────────────────────────────────────────────────────┐
    │ 1. Check BQ         Count unprocessed inference rows
    │    ├── rows < 100   → Online prediction (Vertex Endpoint)
    │    └── rows ≥ 100   → Batch Prediction Job (Agent Platform → Batch Inference)
    │ 2. Preprocess       Apply fitted ColumnTransformer from GCS
    │ 3a. Online Pred.    Vertex AI Endpoint (mini-batches of 50)
    │ 3b. Batch Pred.     Vertex AI Batch Prediction Job
    │ 4. Store Results    Write predictions → BigQuery car_predictions
    └──────────────────────────────────────────────────────────┘
```

---

## Data Schema — Used Car Price Prediction

| Column | Type | Description |
|--------|------|-------------|
| `year` | INT | Manufacturing year (2000–2023) |
| `mileage` | INT | Miles driven |
| `engine_size` | FLOAT | Engine displacement (liters) |
| `horsepower` | INT | Engine horsepower |
| `fuel_type` | STRING | gasoline / diesel / hybrid / electric |
| `transmission` | STRING | automatic / manual / cvt |
| `brand` | STRING | Toyota / Honda / Ford / BMW / Mercedes / … |
| `condition` | STRING | excellent / good / fair / poor |
| `accident_count` | INT | Number of prior accidents |
| `num_owners` | INT | Number of previous owners |
| `price` | FLOAT | **Target** — used car price in USD |

**Engineered features** (added during preprocessing):
- `car_age` = 2024 − year
- `mileage_per_year` = mileage ÷ car_age
- `hp_per_liter` = horsepower ÷ engine_size

---

## Agent Platform Feature Mapping

| Agent Platform Section | What you'll see |
|------------------------|-----------------|
| **Pipelines** | Every training + inference pipeline run with DAG view |
| **Experiments** | Each training run logged with params + RMSE/R²/MAE metrics |
| **Model Registry** | `used-car-price-xgb` with versioned model artifacts |
| **Endpoints** | `used-car-staging-endpoint` + `used-car-production-endpoint` |
| **Datasets** | `used-car-prices-dataset` (Tabular, backed by GCS CSV) |
| **Batch Inference** | Batch prediction jobs (when inference rows ≥ 100) |
| **Metadata** | Artifact lineage: dataset → preprocessor → model → endpoint |

---

## Repository Structure

```
.
├── .github/workflows/
│   └── mlops_pipeline.yml          # CI/CD: compile + submit + deploy trigger
├── config/
│   └── config.yaml                 # All project configuration (edit this first)
├── data/
│   └── generate_and_upload_data.py # Generate synthetic data + upload to BigQuery
├── components/
│   ├── data_ingestion.py           # KFP component: BQ → GCS + Vertex Dataset
│   ├── data_preprocessing.py       # KFP component: feature engineering + fit
│   ├── model_training.py           # KFP component: XGBoost + Experiments logging
│   ├── model_evaluation.py         # KFP component: test metrics + deployment gate
│   ├── model_registry.py           # KFP component: upload to Model Registry
│   └── model_serving.py            # KFP component: deploy to staging/prod endpoint
├── pipelines/
│   ├── training_pipeline.py        # Full training pipeline DAG
│   └── inference_pipeline.py       # Inference pipeline DAG (online + batch)
├── triggers/
│   ├── bq_trigger_function/
│   │   ├── main.py                 # Cloud Function: polls BQ, triggers inference
│   │   └── requirements.txt
│   └── deploy_trigger.sh           # Script to deploy function + scheduler
├── scripts/
│   ├── compile_pipelines.py        # Compile KFP YAML + upload to GCS
│   ├── run_training_pipeline.py    # Manually submit training pipeline
│   └── setup_gcp_resources.sh      # One-time GCP setup
├── compiled_pipelines/             # Auto-generated YAML (gitignored)
└── requirements.txt
```

---

## Step-by-Step Setup

> **Project reference**
> | Field | Value |
> |-------|-------|
> | GCP Project ID | `classdemo-425210` |
> | GCP Project Number | `624988724335` |
> | Region | `us-central1` |
> | Service Account | `vertex-mlops-sa@classdemo-425210.iam.gserviceaccount.com` |
> | GCS Bucket | `gs://classdemo-425210-mlops-artifacts` |
> | GitHub Repo | `AlienCommunication/mlops_gcp_vertexai` |

---

### Step 1 — Prerequisites (one-time, on your Mac terminal)

```bash
# Install gcloud CLI if not already installed
brew install --cask google-cloud-sdk

# Authenticate
gcloud auth login
gcloud config set project classdemo-425210
```

---

### Step 2 — Run the GCP setup script

This enables APIs, creates the GCS bucket, service account, and IAM roles.

```bash
cd "/Users/amit/Desktop/Code 1_pers/PersonalProjects/MlOps/gcp/may-git-mlops/mlops_gcp_vertexai"

export PROJECT_ID=classdemo-425210
export REGION=us-central1
bash scripts/setup_gcp_resources.sh
```

> **Note:** If step 5 of the script (Vertex AI Experiment creation) fails with a Python syntax error,
> run it manually:
> ```bash
> pip install google-cloud-aiplatform
> PROJECT_ID=classdemo-425210 REGION=us-central1 python3 - <<'PYEOF'
> import os, google.cloud.aiplatform as aip
> project = os.environ["PROJECT_ID"]
> region  = os.environ["REGION"]
> aip.init(project=project, location=region)
> try:
>     exp = aip.Experiment.create(
>         experiment_name="used-car-price-prediction",
>         description="XGBoost regression for used car price prediction",
>         project=project, location=region,
>     )
>     print("Experiment created:", exp.resource_name)
> except Exception as exc:
>     if "already exists" in str(exc).lower():
>         print("Experiment already exists — skipping.")
>     else:
>         raise
> PYEOF
> ```
> Then create the BigQuery dataset manually if it also failed:
> ```bash
> bq mk --dataset --location=US classdemo-425210:used_car_mlops
> ```

IAM roles granted to `vertex-mlops-sa`:

| IAM Role | Purpose |
|----------|---------|
| `roles/aiplatform.user` | Submit pipelines, deploy models, create endpoints |
| `roles/bigquery.dataEditor` | Read/write BigQuery tables |
| `roles/bigquery.jobUser` | Run BQ queries |
| `roles/storage.objectAdmin` | Read/write GCS artifacts |
| `roles/iam.serviceAccountUser` | Attach SA to pipeline jobs |
| `roles/cloudfunctions.invoker` | Trigger Cloud Function |
| `roles/logging.logWriter` | Write pipeline logs |
| `roles/monitoring.metricWriter` | Write custom metrics |
| `roles/artifactregistry.reader` | Pull base container images |

---

### Step 3 — Set up Workload Identity Federation (GitHub Actions auth)

WIF lets GitHub Actions authenticate to GCP **without storing any JSON key** — tokens are short-lived and automatically rotated.

**3a. Create the Identity Pool**
```bash
gcloud iam workload-identity-pools create "github-actions-pool" \
  --project="classdemo-425210" \
  --location="global" \
  --display-name="GitHub Actions Pool"
```

**3b. Create the OIDC Provider**
> The `--attribute-condition` flag is required by GCP — it locks this provider to your repo only.
```bash
gcloud iam workload-identity-pools providers create-oidc "github-provider" \
  --project="classdemo-425210" \
  --location="global" \
  --workload-identity-pool="github-actions-pool" \
  --display-name="GitHub OIDC Provider" \
  --attribute-mapping="google.subject=assertion.sub,attribute.actor=assertion.actor,attribute.repository=assertion.repository" \
  --attribute-condition="attribute.repository == 'AlienCommunication/mlops_gcp_vertexai'" \
  --issuer-uri="https://token.actions.githubusercontent.com"
```

**3c. Bind the service account to the GitHub repo**
```bash
gcloud iam service-accounts add-iam-policy-binding \
  "vertex-mlops-sa@classdemo-425210.iam.gserviceaccount.com" \
  --project="classdemo-425210" \
  --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/projects/624988724335/locations/global/workloadIdentityPools/github-actions-pool/attribute.repository/AlienCommunication/mlops_gcp_vertexai"
```

**3d. Get the WIF provider resource name**
```bash
gcloud iam workload-identity-pools providers describe "github-provider" \
  --project="classdemo-425210" \
  --location="global" \
  --workload-identity-pool="github-actions-pool" \
  --format="value(name)"
```

Expected output (use this as `WIF_PROVIDER` secret):
```
projects/624988724335/locations/global/workloadIdentityPools/github-actions-pool/providers/github-provider
```

---

### Step 4 — Add GitHub Actions Secrets

Go to: **GitHub → AlienCommunication/mlops_gcp_vertexai → Settings → Secrets and variables → Actions → New repository secret**

Add these **5 secrets now** (before first push):

| Secret Name | Value |
|-------------|-------|
| `WIF_PROVIDER` | `projects/624988724335/locations/global/workloadIdentityPools/github-actions-pool/providers/github-provider` |
| `WIF_SERVICE_ACCOUNT` | `vertex-mlops-sa@classdemo-425210.iam.gserviceaccount.com` |
| `GCP_PROJECT_ID` | `classdemo-425210` |
| `GCP_REGION` | `us-central1` |
| `GCS_BUCKET` | `gs://classdemo-425210-mlops-artifacts` |

Add these **3 secrets after the first successful training run**:

| Secret Name | Where to get the value |
|-------------|------------------------|
| `PRODUCTION_ENDPOINT_ID` | Vertex AI Console → Endpoints → `used-car-production-endpoint` → resource name |
| `MODEL_RESOURCE_NAME` | Vertex AI Console → Model Registry → `used-car-price-xgb` → resource name |
| `PREPROCESSOR_GCS_PATH` | `gs://classdemo-425210-mlops-artifacts/models/<run-id>/preprocessor.pkl` |

---

### Step 5 — Update config.yaml

Open [`config/config.yaml`](config/config.yaml) and replace the placeholder:

```yaml
project:
  id: "classdemo-425210"
```

All other values in the file are already set correctly for this project.

---

### Step 6 — Generate and Upload Data to BigQuery

```bash
pip install -r requirements.txt
python data/generate_and_upload_data.py --project classdemo-425210
```

This creates 5 BigQuery tables under `used_car_mlops`:

| Table | Rows | Description |
|-------|------|-------------|
| `car_prices_train` | 8,000 | Training data (has `price` column) |
| `car_prices_test` | 2,000 | Test data (has `price` column) |
| `car_prices_inference` | 500 | New rows to predict (no `price`) |
| `car_predictions` | 0 | Pipeline writes predictions here |
| `car_prices_inference_processed` | 0 | Tracks already-processed rows |

And saves local CSVs: `data/train_data.csv`, `data/test_data.csv`, `data/inference_data.csv`

---

### Step 7 — First Manual Training Run

```bash
python scripts/run_training_pipeline.py \
  --project classdemo-425210 \
  --bucket  gs://classdemo-425210-mlops-artifacts \
  --region  us-central1
```

> **First run completed** — `used-car-training-pipeline-20260524095312`
> Monitor: https://console.cloud.google.com/vertex-ai/locations/us-central1/pipelines/runs/used-car-training-pipeline-20260524095312?project=624988724335

While it runs, check these Agent Platform panels:

| Panel | What appears |
|-------|-------------|
| Pipelines | `used-car-training-pipeline-20260524095312` with live DAG |
| Experiments | `used-car-price-prediction` → metrics (RMSE, R², MAE) |
| Datasets | `used-car-prices-dataset` after stage 1 |
| Model Registry | `used-car-price-xgb` version 1 after stage 5 |
| Endpoints | `used-car-staging-endpoint` + `used-car-production-endpoint` after stages 6 & 7 |

**After it completes — grab these 3 values and add as GitHub secrets:**

| GitHub Secret | Where to find it in console |
|---------------|----------------------------|
| `PRODUCTION_ENDPOINT_ID` | Agent Platform → Endpoints → `used-car-production-endpoint` → copy full resource name |
| `MODEL_RESOURCE_NAME` | Agent Platform → Model Registry → `used-car-price-xgb` → copy full resource name |
| `PREPROCESSOR_GCS_PATH` | `gs://classdemo-425210-mlops-artifacts/models/run-20260524-095311-e5379c/preprocessor.pkl` |

---

### Step 7a — Add 3 Remaining GitHub Secrets

After the training pipeline finishes, go to:
**GitHub → AlienCommunication/mlops_gcp_vertexai → Settings → Secrets and variables → Actions**

Add:

| Secret | Value (from console after training run) |
|--------|-----------------------------------------|
| `PRODUCTION_ENDPOINT_ID` | Full resource name from Endpoints panel |
| `MODEL_RESOURCE_NAME` | Full resource name from Model Registry panel |
| `PREPROCESSOR_GCS_PATH` | `gs://classdemo-425210-mlops-artifacts/models/run-20260524-095311-e5379c/preprocessor.pkl` |

---

### Step 8 — Push to GitHub → CI/CD Runs Automatically

```bash
cd "/Users/amit/Desktop/Code 1_pers/PersonalProjects/MlOps/gcp/may-git-mlops/mlops_gcp_vertexai"
git init
git remote add origin https://github.com/AlienCommunication/mlops_gcp_vertexai.git
git add .
git commit -m "initial mlops setup"
git push origin main
```

GitHub Actions (`.github/workflows/mlops_pipeline.yml`) will:
1. Lint the code with Ruff
2. Compile both pipelines to YAML and upload to GCS
3. Submit a new training pipeline job to Vertex AI
4. Deploy the Cloud Function + Cloud Scheduler inference trigger

---

### Step 9 — Deploy Inference Trigger (after Step 8 CI/CD succeeds)

The Cloud Function + Cloud Scheduler are deployed automatically by CI/CD.
To deploy manually instead:

```bash
export PROJECT_ID=classdemo-425210
export REGION=us-central1
export STAGING_BUCKET=gs://classdemo-425210-mlops-artifacts
export PRODUCTION_ENDPOINT_ID=<from console after training run>
export MODEL_RESOURCE_NAME=<from console after training run>
export PREPROCESSOR_GCS_PATH=gs://classdemo-425210-mlops-artifacts/models/run-20260524-095311-e5379c/preprocessor.pkl

bash triggers/deploy_trigger.sh
```

This creates:
- Cloud Function `bq-inference-trigger` (polls BigQuery every 15 min)
- Cloud Scheduler job firing `*/15 * * * *`

---

## How Versioning Works

Each training pipeline run creates a **new Model Version** in the Model Registry under the same `used-car-price-xgb` model name. The newest version is set as the default. You can compare versions in **Agent Platform → Model Registry → used-car-price-xgb → Versions**.

---

## Online vs. Batch Inference

| Mode | Triggered when | Vertex AI feature used |
|------|---------------|------------------------|
| **Online** | < 100 new rows | Endpoint (`/predict`) |
| **Batch** | ≥ 100 new rows | Batch Prediction Job (JSONL in GCS) |

Both modes store results in `BigQuery: used_car_mlops.car_predictions`.

Batch jobs appear in **Agent Platform → Batch Inference** with timing, status, and replica metrics.

---

## Staging vs. Production Environments

| Endpoint | Replicas | Traffic |
|----------|----------|---------|
| `used-car-staging-endpoint` | 1–2 | Shadow / QA |
| `used-car-production-endpoint` | 2–5 | Live inference |

The inference pipeline always calls the **production** endpoint. To run shadow evaluation against staging, change the `endpoint_id` parameter when submitting the inference pipeline.

---

## Manually Triggering the Inference Pipeline

```bash
# Simulate a Cloud Scheduler trigger
curl -X POST "$(gcloud functions describe bq-inference-trigger \
  --region=us-central1 --project=classdemo-425210 --format='value(url)')"

# Or submit the pipeline directly
python - <<'EOF'
import google.cloud.aiplatform as aip
aip.init(project="classdemo-425210", location="us-central1")
job = aip.PipelineJob(
    display_name="manual-inference-test",
    template_path="gs://classdemo-425210-mlops-artifacts/compiled_pipelines/inference_pipeline.yaml",
    pipeline_root="gs://classdemo-425210-mlops-artifacts/pipeline_root/inference",
    parameter_values={
        "project_id": "classdemo-425210",
        "model_resource_name": "projects/624988724335/locations/us-central1/models/...",
        "endpoint_id": "projects/624988724335/locations/us-central1/endpoints/...",
        "preprocessor_gcs_path": "gs://classdemo-425210-mlops-artifacts/models/<run-id>/preprocessor.pkl",
        "pipeline_run_id": "manual-001",
    },
    enable_caching=False,
)
job.submit()
EOF
```

---

## Updating Inference Trigger After a New Training Run

After each training run, the production endpoint and model version change. Update the GitHub secrets and redeploy the trigger:

```bash
# Update secrets via GitHub CLI
gh secret set PRODUCTION_ENDPOINT_ID --body "projects/624988724335/locations/us-central1/endpoints/<id>"
gh secret set MODEL_RESOURCE_NAME    --body "projects/624988724335/locations/us-central1/models/<id>"
gh secret set PREPROCESSOR_GCS_PATH --body "gs://classdemo-425210-mlops-artifacts/models/<run-id>/preprocessor.pkl"

# Then push any change to main to trigger CI/CD and redeploy the function
git commit --allow-empty -m "chore: refresh inference trigger"
git push origin main
```

Or update the Cloud Function env vars directly without a CI/CD push:
```bash
gcloud functions deploy bq-inference-trigger --gen2 \
  --region=us-central1 \
  --project=classdemo-425210 \
  --update-env-vars="PRODUCTION_ENDPOINT_ID=<new_endpoint>,MODEL_RESOURCE_NAME=<new_model>,PREPROCESSOR_GCS_PATH=<new_preprocessor_path>"
```
