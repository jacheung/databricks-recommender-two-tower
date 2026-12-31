# Databricks notebook source
# MAGIC %md
# MAGIC # Spike S4 · Query AI Search from inside a serving endpoint
# MAGIC
# MAGIC Question (PLAN.md, Verify early): with the index declared as a model resource, does the endpoint get
# MAGIC credentials to query it? Builds a direct-access index of random vectors for 1,000 products, logs a pyfunc
# MAGIC that declares the index as a resource, serves it, sends one product's own vector and expects 10 ids back with
# MAGIC that product first. The serving endpoint, model and experiment are deleted at the end; the AI Search endpoint
# MAGIC and index are left for the caller to keep or delete.

# COMMAND ----------

import json
import os
import re
import time
from datetime import timedelta

import mlflow
import numpy as np
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput
from databricks.vector_search.client import VectorSearchClient
from mlflow.models import ModelSignature
from mlflow.models.resources import DatabricksVectorSearchIndex
from mlflow.types.schema import Array, ColSpec, DataType, Schema

dbutils.widgets.text("catalog", "")
dbutils.widgets.text("schema", "")
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
if not all(re.fullmatch(r"[\w-]+", name) for name in (catalog, schema)):
    raise ValueError("Supply a catalog and schema using letters, digits, underscores or hyphens.")

D, K, N_ITEMS = 64, 10, 1000
VS_ENDPOINT = "two-tower-vs-issue4"
INDEX = f"{catalog}.{schema}.spike_items_issue4"
MODEL = f"{catalog}.{schema}.spike_ai_search_issue4"
SERVING_ENDPOINT = "two-tower-spike-issue4"

w = WorkspaceClient()
vsc = VectorSearchClient(disable_notice=True)

# COMMAND ----------

# MAGIC %md
# MAGIC ## AI Search endpoint and a direct-access index of random unit vectors

# COMMAND ----------

if VS_ENDPOINT not in [e["name"] for e in vsc.list_endpoints().get("endpoints", [])]:
    vsc.create_endpoint_and_wait(name=VS_ENDPOINT, endpoint_type="STANDARD")

if INDEX not in [i["name"] for i in vsc.list_indexes(VS_ENDPOINT).get("vector_indexes", [])]:
    vsc.create_direct_access_index(
        endpoint_name=VS_ENDPOINT,
        index_name=INDEX,
        primary_key="product_id",
        embedding_dimension=D,
        embedding_vector_column="embedding",
        schema={"product_id": "string", "embedding": "array<float>"},
    )
index = vsc.get_index(endpoint_name=VS_ENDPOINT, index_name=INDEX)
index.wait_until_ready()

product_ids = [
    r.product_id
    for r in spark.table(f"`{catalog}`.`{schema}`.products")
    .select("product_id")
    .orderBy("product_id")
    .limit(N_ITEMS)
    .collect()
]
vectors = np.random.default_rng(0).standard_normal((len(product_ids), D)).astype(np.float32)
vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
for start in range(0, len(product_ids), 500):
    index.upsert(
        [
            {"product_id": pid, "embedding": vec.tolist()}
            for pid, vec in zip(product_ids[start : start + 500], vectors[start : start + 500])
        ]
    )
for _ in range(60):
    if index.describe().get("status", {}).get("indexed_row_count", 0) >= len(product_ids):
        break
    time.sleep(10)
print(index.describe()["status"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Log the pyfunc with the index as a resource, register it, serve it

# COMMAND ----------

user = w.current_user.me().user_name
experiment = f"/Users/{user}/two-tower-spike-issue4"
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(experiment)

planted = 0
query_vector = vectors[planted].astype(float).tolist()
with mlflow.start_run():
    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=os.path.join(os.getcwd(), "s4_ai_search_model.py"),
        model_config={"vs_endpoint": VS_ENDPOINT, "index": INDEX, "k": K},
        resources=[DatabricksVectorSearchIndex(index_name=INDEX)],
        signature=ModelSignature(
            inputs=Schema([ColSpec(Array(DataType.double), "query_vector")]),
            outputs=Schema([ColSpec(Array(DataType.string), "product_ids")]),
        ),
        pip_requirements=["mlflow==3.13.0", "databricks-vectorsearch==0.82", "pandas==2.3.3"],
        registered_model_name=MODEL,
    )
version = info.registered_model_version

request = {"dataframe_records": [{"query_vector": query_vector}]}
try:
    w.serving_endpoints.create_and_wait(
        name=SERVING_ENDPOINT,
        config=EndpointCoreConfigInput(
            name=SERVING_ENDPOINT,
            served_entities=[
                ServedEntityInput(
                    entity_name=MODEL, entity_version=str(version), workload_size="Small", scale_to_zero_enabled=False
                )
            ],
        ),
        timeout=timedelta(minutes=45),
    )
    started = time.perf_counter()
    response = w.serving_endpoints.query(SERVING_ENDPOINT, dataframe_records=request["dataframe_records"])
    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    predictions = response.as_dict()["predictions"]
finally:
    # Only delete what exists, so a failed create keeps its own error.
    if SERVING_ENDPOINT in [e.name for e in w.serving_endpoints.list()]:
        w.serving_endpoints.delete(SERVING_ENDPOINT)
    mlflow.MlflowClient().delete_registered_model(MODEL)
    mlflow.delete_experiment(mlflow.get_experiment_by_name(experiment).experiment_id)

# COMMAND ----------

top = predictions[0]["product_ids"]
print(json.dumps(predictions, indent=1))
assert len(top) == K, top
assert top[0] == product_ids[planted], (top[0], product_ids[planted])

dbutils.notebook.exit(
    json.dumps(
        {
            "request": {
                "dataframe_records": [{"query_vector": f"<{D} floats: product {product_ids[planted]}'s vector>"}]
            },
            "response": {"predictions": predictions},
            "planted_product_id": product_ids[planted],
            "top1_is_planted": top[0] == product_ids[planted],
            "n_returned": len(top),
            "first_query_latency_ms_from_job": latency_ms,
            "model_version": version,
        }
    )
)
