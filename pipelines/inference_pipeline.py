"""
Vertex AI Inference Pipeline  —  Used Car Price Prediction
==========================================================
Triggered whenever new rows arrive in BigQuery `car_prices_inference` table
(via Cloud Function + Cloud Scheduler polling).

Two modes based on row count:
  < batch_threshold rows  → Online prediction via Vertex AI Endpoint
  >= batch_threshold rows → Vertex AI Batch Prediction Job

Stages:
  1. check_new_data       — Poll BQ for unprocessed inference rows
  2. preprocess_inference — Apply the same ColumnTransformer (fetched from GCS)
  3. run_inference         — Online OR batch prediction
  4. store_predictions     — Write results back to BQ `car_predictions`
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from kfp import dsl
from kfp.dsl import pipeline, component, Output, Input, Dataset, Metrics
from typing import NamedTuple


# ── Component: Check for new inference data ────────────────────────────────────
@component(
    base_image="python:3.10-slim",
    packages_to_install=[
        "google-cloud-bigquery[pandas]==3.25.0",
        "pandas==2.2.2",
        "db-dtypes==1.3.0",
        "pyarrow==15.0.2",
    ],
)
def check_new_data_op(
    project_id: str,
    bq_dataset: str,
    inference_table: str,
    processed_table: str,
    batch_threshold: int,
    new_data: Output[Dataset],
    data_check: Output[Metrics],
) -> NamedTuple("DataCheckOutputs", [("row_count", int), ("inference_mode", str)]):
    """Query BQ for rows not yet in the processed-tracking table."""
    from google.cloud import bigquery
    from collections import namedtuple

    client = bigquery.Client(project=project_id)

    query = f"""
        SELECT inf.*
        FROM `{project_id}.{bq_dataset}.{inference_table}` inf
        LEFT JOIN `{project_id}.{bq_dataset}.{processed_table}` proc
          USING (row_id)
        WHERE proc.row_id IS NULL
        ORDER BY inf.row_id
    """
    print(f"=== Checking for new inference rows ===\n{query}")

    df = client.query(query).to_dataframe()
    row_count = len(df)
    print(f"Found {row_count} unprocessed rows")

    df.to_csv(new_data.path + ".csv", index=False)

    inference_mode = "batch" if row_count >= batch_threshold else "online"
    print(f"Inference mode: {inference_mode} (threshold={batch_threshold})")

    data_check.log_metric("new_row_count", row_count)
    data_check.log_metric("batch_threshold", batch_threshold)
    data_check.log_metric("inference_mode_is_batch", int(inference_mode == "batch"))

    DataCheckOutputs = namedtuple("DataCheckOutputs", ["row_count", "inference_mode"])
    return DataCheckOutputs(row_count=row_count, inference_mode=inference_mode)


# ── Component: Preprocess inference data ──────────────────────────────────────
@component(
    base_image="python:3.10-slim",
    packages_to_install=[
        "scikit-learn==1.4.2",
        "pandas==2.2.2",
        "numpy==1.26.4",
        "joblib==1.4.2",
        "google-cloud-storage==2.17.0",
    ],
)
def preprocess_inference_op(
    project_id: str,
    staging_bucket: str,
    preprocessor_gcs_path: str,           # e.g. gs://bucket/models/run-xxx/preprocessor.pkl
    new_data: Input[Dataset],
    preprocessed_inference: Output[Dataset],
) -> None:
    """Fetch the fitted preprocessor from GCS and transform inference rows."""
    import io
    import joblib
    import pandas as pd
    from google.cloud import storage

    print("=== Preprocessing inference data ===")
    df = pd.read_csv(new_data.path + ".csv")
    print(f"Input rows: {len(df)}")

    # Download preprocessor from GCS
    bucket_name = preprocessor_gcs_path.replace("gs://", "").split("/")[0]
    blob_path   = "/".join(preprocessor_gcs_path.replace("gs://", "").split("/")[1:])
    client = storage.Client(project=project_id)
    blob = client.bucket(bucket_name).blob(blob_path)
    data = joblib.load(io.BytesIO(blob.download_as_bytes()))
    preprocessor = data["preprocessor"]
    meta         = data["meta"]

    NUMERIC_FEATURES     = meta["numeric_features"]
    CATEGORICAL_FEATURES = meta["categorical_features"]
    feature_names        = meta["feature_names"]

    # Feature engineering (same as training)
    df["car_age"]         = 2024 - df["year"]
    df["mileage_per_year"] = df["mileage"] / (df["car_age"].replace(0, 1))
    df["hp_per_liter"]    = df["horsepower"] / df["engine_size"]

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    X_transformed = preprocessor.transform(X)

    out_df = pd.DataFrame(X_transformed, columns=feature_names)
    # Keep row_id for joining predictions back
    if "row_id" in df.columns:
        out_df.insert(0, "row_id", df["row_id"].values)

    out_df.to_csv(preprocessed_inference.path + ".csv", index=False)
    print(f"Preprocessed rows saved: {len(out_df)}")


# ── Component: Online prediction via Vertex AI Endpoint ───────────────────────
@component(
    base_image="python:3.10-slim",
    packages_to_install=[
        "google-cloud-aiplatform==1.60.0",
        "pandas==2.2.2",
        "numpy==1.26.4",
    ],
)
def online_prediction_op(
    project_id: str,
    region: str,
    endpoint_id: str,
    preprocessed_inference: Input[Dataset],
    predictions: Output[Dataset],
    prediction_metrics: Output[Metrics],
) -> None:
    """Send rows to the Vertex AI online endpoint in mini-batches."""
    import pandas as pd
    import google.cloud.aiplatform as aip

    aip.init(project=project_id, location=region)

    df = pd.read_csv(preprocessed_inference.path + ".csv")
    row_ids = df["row_id"].tolist() if "row_id" in df.columns else [str(i) for i in range(len(df))]
    feature_df = df.drop(columns=["row_id"], errors="ignore")

    endpoint = aip.Endpoint(endpoint_name=endpoint_id)

    BATCH_SIZE = 50   # Vertex AI online prediction limit per request
    all_preds = []
    for start in range(0, len(feature_df), BATCH_SIZE):
        batch = feature_df.iloc[start:start + BATCH_SIZE]
        instances = batch.values.tolist()
        response = endpoint.predict(instances=instances)
        all_preds.extend(response.predictions)

    pred_df = pd.DataFrame({"row_id": row_ids, "predicted_price": all_preds})
    pred_df["predicted_price"] = pred_df["predicted_price"].round(2)
    pred_df.to_csv(predictions.path + ".csv", index=False)

    prediction_metrics.log_metric("rows_predicted", len(pred_df))
    prediction_metrics.log_metric("mean_predicted_price", float(pd.Series(all_preds).mean()))
    print(f"Online predictions complete: {len(pred_df)} rows")


# ── Component: Batch prediction via Vertex AI Batch Prediction Job ─────────────
@component(
    base_image="python:3.10-slim",
    packages_to_install=[
        "google-cloud-aiplatform==1.60.0",
        "google-cloud-storage==2.17.0",
        "pandas==2.2.2",
        "numpy==1.26.4",
    ],
)
def batch_prediction_op(
    project_id: str,
    region: str,
    staging_bucket: str,
    model_resource_name: str,
    batch_machine_type: str,
    batch_starting_replicas: int,
    batch_max_replicas: int,
    preprocessed_inference: Input[Dataset],
    predictions: Output[Dataset],
    prediction_metrics: Output[Metrics],
) -> None:
    """Submit a Vertex AI Batch Prediction Job and collect results."""
    import json
    import time
    import pandas as pd
    from google.cloud import storage
    import google.cloud.aiplatform as aip

    aip.init(project=project_id, location=region, staging_bucket=staging_bucket)

    df = pd.read_csv(preprocessed_inference.path + ".csv")
    row_ids = df["row_id"].tolist() if "row_id" in df.columns else []
    feature_df = df.drop(columns=["row_id"], errors="ignore")

    # Write JSONL input for batch job
    bucket_name = staging_bucket.replace("gs://", "").split("/")[0]
    run_id = str(int(time.time()))
    gcs_input_path  = f"batch_input/{run_id}/input.jsonl"
    gcs_output_path = f"gs://{bucket_name}/batch_output/{run_id}/"

    client = storage.Client(project=project_id)
    bucket = client.bucket(bucket_name)

    jsonl_data = "\n".join(
        json.dumps({"instances": [row.tolist()]})
        for _, row in feature_df.iterrows()
    )
    bucket.blob(gcs_input_path).upload_from_string(jsonl_data, content_type="application/json")
    gcs_input_uri = f"gs://{bucket_name}/{gcs_input_path}"
    print(f"Batch input uploaded → {gcs_input_uri}")

    # Submit Batch Prediction Job (visible in Agent Platform → Batch Inference)
    model = aip.Model(model_resource_name)
    batch_job = model.batch_predict(
        job_display_name=f"used-car-batch-{run_id}",
        gcs_source=[gcs_input_uri],
        gcs_destination_prefix=gcs_output_path,
        instances_format="jsonl",
        predictions_format="jsonl",
        machine_type=batch_machine_type,
        starting_replica_count=batch_starting_replicas,
        max_replica_count=batch_max_replicas,
        sync=True,   # Wait for completion inside the KFP component
    )

    # Parse output JSONL files
    prefix = f"batch_output/{run_id}/"
    output_blobs = list(client.bucket(bucket_name).list_blobs(prefix=prefix))
    all_preds = []
    for blob in output_blobs:
        if not blob.name.endswith(".jsonl"):
            continue
        for line in blob.download_as_text().strip().split("\n"):
            record = json.loads(line)
            all_preds.append(record.get("prediction", record.get("predictions", [None])[0]))

    if len(all_preds) != len(row_ids):
        print(f"WARNING: {len(all_preds)} predictions for {len(row_ids)} rows — padding with NaN")
        all_preds += [None] * (len(row_ids) - len(all_preds))

    pred_df = pd.DataFrame({"row_id": row_ids, "predicted_price": all_preds})
    pred_df["predicted_price"] = pd.to_numeric(pred_df["predicted_price"], errors="coerce").round(2)
    pred_df.to_csv(predictions.path + ".csv", index=False)

    prediction_metrics.log_metric("rows_predicted", len(pred_df))
    prediction_metrics.log_metric("batch_job_name", batch_job.display_name)
    print(f"Batch predictions complete: {len(pred_df)} rows")


# ── Component: Store predictions in BigQuery ───────────────────────────────────
@component(
    base_image="python:3.10-slim",
    packages_to_install=[
        "google-cloud-bigquery[pandas]==3.25.0",
        "pandas==2.2.2",
        "pyarrow==15.0.2",
        "db-dtypes==1.3.0",
    ],
)
def store_predictions_op(
    project_id: str,
    bq_dataset: str,
    predictions_table: str,
    processed_table: str,
    model_resource_name: str,
    pipeline_run_id: str,
    predictions: Input[Dataset],
    store_metrics: Output[Metrics],
) -> None:
    """Write predictions to BQ and mark source rows as processed."""
    import pandas as pd
    from datetime import datetime, timezone
    from google.cloud import bigquery

    client = bigquery.Client(project=project_id)
    pred_df = pd.read_csv(predictions.path + ".csv")

    now_ts = datetime.now(timezone.utc).isoformat()
    pred_df["model_version"]   = model_resource_name.split("/models/")[-1]
    pred_df["pipeline_run_id"] = pipeline_run_id
    pred_df["prediction_ts"]   = now_ts

    # Append predictions
    table_ref = f"{project_id}.{bq_dataset}.{predictions_table}"
    job_config = bigquery.LoadJobConfig(
        write_disposition="WRITE_APPEND",
        schema=[
            bigquery.SchemaField("row_id",          "STRING"),
            bigquery.SchemaField("predicted_price",  "FLOAT64"),
            bigquery.SchemaField("model_version",    "STRING"),
            bigquery.SchemaField("pipeline_run_id",  "STRING"),
            bigquery.SchemaField("prediction_ts",    "TIMESTAMP"),
        ],
    )
    job = client.load_table_from_dataframe(pred_df[["row_id","predicted_price","model_version","pipeline_run_id","prediction_ts"]], table_ref, job_config=job_config)
    job.result()
    print(f"Wrote {len(pred_df)} predictions → {table_ref}")

    # Mark rows as processed (prevents re-processing on next run)
    processed_ref = f"{project_id}.{bq_dataset}.{processed_table}"
    proc_df = pd.DataFrame({
        "row_id":       pred_df["row_id"],
        "processed_ts": now_ts,
    })
    proc_job_config = bigquery.LoadJobConfig(
        write_disposition="WRITE_APPEND",
        schema=[
            bigquery.SchemaField("row_id",        "STRING"),
            bigquery.SchemaField("processed_ts",  "TIMESTAMP"),
        ],
    )
    proc_job = client.load_table_from_dataframe(proc_df, processed_ref, job_config=proc_job_config)
    proc_job.result()
    print(f"Marked {len(proc_df)} rows as processed → {processed_ref}")

    store_metrics.log_metric("predictions_stored", len(pred_df))
    store_metrics.log_metric("prediction_table", table_ref)


# ── Pipeline definition ────────────────────────────────────────────────────────
@pipeline(
    name="used-car-inference-pipeline",
    description=(
        "Inference pipeline for used car price prediction. "
        "Triggered by new rows in BigQuery. "
        "Routes to online or batch prediction based on row count."
    ),
)
def inference_pipeline(
    project_id: str,
    region: str = "us-central1",
    staging_bucket: str = "gs://<YOUR_PROJECT>-mlops-artifacts",
    # BigQuery
    bq_dataset: str = "used_car_mlops",
    inference_table: str = "car_prices_inference",
    processed_table: str = "car_prices_inference_processed",
    predictions_table: str = "car_predictions",
    # Model & serving
    model_resource_name: str = "",       # Vertex AI model resource name
    endpoint_id: str = "",               # Production endpoint resource name
    preprocessor_gcs_path: str = "",     # GCS path to fitted preprocessor.pkl
    # Batch prediction config
    batch_threshold: int = 100,
    batch_machine_type: str = "n1-standard-4",
    batch_starting_replicas: int = 2,
    batch_max_replicas: int = 10,
    # Run ID
    pipeline_run_id: str = "manual",
) -> None:

    # ── 1. Check for new data ──────────────────────────────────────────────────
    check = check_new_data_op(
        project_id=project_id,
        bq_dataset=bq_dataset,
        inference_table=inference_table,
        processed_table=processed_table,
        batch_threshold=batch_threshold,
    )
    check.set_display_name("1 · Check New BQ Data")

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    with dsl.If(check.outputs["row_count"] > 0, name="Has new rows"):

        preprocess = preprocess_inference_op(
            project_id=project_id,
            staging_bucket=staging_bucket,
            preprocessor_gcs_path=preprocessor_gcs_path,
            new_data=check.outputs["new_data"],
        )
        preprocess.set_display_name("2 · Preprocess Inference Data")

        # ── 3a. Online prediction ───────────────────────────────────────────
        with dsl.If(check.outputs["inference_mode"] == "online", name="Online prediction"):
            online_pred = online_prediction_op(
                project_id=project_id,
                region=region,
                endpoint_id=endpoint_id,
                preprocessed_inference=preprocess.outputs["preprocessed_inference"],
            )
            online_pred.set_display_name("3a · Online Endpoint Prediction")

            store_online = store_predictions_op(
                project_id=project_id,
                bq_dataset=bq_dataset,
                predictions_table=predictions_table,
                processed_table=processed_table,
                model_resource_name=model_resource_name,
                pipeline_run_id=pipeline_run_id,
                predictions=online_pred.outputs["predictions"],
            )
            store_online.set_display_name("4a · Store Online Predictions → BQ")

        # ── 3b. Batch prediction ────────────────────────────────────────────
        with dsl.If(check.outputs["inference_mode"] == "batch", name="Batch prediction"):
            batch_pred = batch_prediction_op(
                project_id=project_id,
                region=region,
                staging_bucket=staging_bucket,
                model_resource_name=model_resource_name,
                batch_machine_type=batch_machine_type,
                batch_starting_replicas=batch_starting_replicas,
                batch_max_replicas=batch_max_replicas,
                preprocessed_inference=preprocess.outputs["preprocessed_inference"],
            )
            batch_pred.set_display_name("3b · Batch Prediction Job (Vertex AI Batch Inference)")

            store_batch = store_predictions_op(
                project_id=project_id,
                bq_dataset=bq_dataset,
                predictions_table=predictions_table,
                processed_table=processed_table,
                model_resource_name=model_resource_name,
                pipeline_run_id=pipeline_run_id,
                predictions=batch_pred.outputs["predictions"],
            )
            store_batch.set_display_name("4b · Store Batch Predictions → BQ")


def build_inference_pipeline():
    return inference_pipeline
