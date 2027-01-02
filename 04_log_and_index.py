# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Log the towers, score the items, build the AI Search index
# MAGIC
# MAGIC Tracer bullet, from the checkpoint `03_train_towers` logged. The job runs this notebook twice, once per tower:
# MAGIC
# MAGIC | Step | Call | Output |
# MAGIC |---|---|---|
# MAGIC | Item tower, with its Feature View feature (`category`) | `fe.log_model`, `mlflow.register_model` | `item_tower` model in UC |
# MAGIC | One vector per product | `fe.score_batch` on the item tower (`product_id` reaches the model: S3) | `item_embeddings` table |
# MAGIC | Nearest-neighbour index | Delta Sync index over `item_embeddings` (self-managed vectors, D = 64) | `item_embeddings_index` |
# MAGIC | User tower, with its feature (`region`) | `fe.log_model`, then express registration (S2) | `user_tower` model in UC |
# MAGIC
# MAGIC Both towers are `lib/inference.py`'s `TowerModel`, which encodes its inputs exactly as training did and selects
# MAGIC them by name (`score_batch` also passes the timeseries column). The AI Search endpoint and index are kept
# MAGIC between sessions (PLAN.md, Billable resources); reruns re-score, overwrite the table and sync the index.
# MAGIC
# MAGIC - `tower=item` on serverless (environment 6, torch pinned): `fe.score_batch` runs the model in a Spark UDF,
# MAGIC   and on AI Runtime those workers have no torch (`ModuleNotFoundError`, run 952953664310342).
# MAGIC - `tower=user` on one AI Runtime GPU (A10, AI environment v6): the user tower is registered with
# MAGIC   `env_pack="databricks_model_serving"` for a GPU endpoint (S2 finding), which packs this environment. That needs
# MAGIC   `databricks-feature-engineering` uninstalled first, so it is the task's last step.

# COMMAND ----------

import json
import os
import re
import subprocess
import sys
from datetime import timedelta

import mlflow
import numpy as np
import torch
from databricks.feature_engineering import FeatureEngineeringClient
from databricks.vector_search.client import VectorSearchClient
from mlflow.types import Schema, TensorSpec
from pyspark.sql import Window
from pyspark.sql import functions as F

from lib.contracts import AI_SEARCH_ENDPOINT, ITEM_EMBEDDINGS, ITEM_EMBEDDINGS_INDEX, ITEM_TOWER, TOP_K, USER_TOWER, D
from lib.features import TRACER
from lib.inference import TowerModel

names = {
    "tower": "",  # item or user
    "catalog": "",
    "schema": "",
    "train_experiment": "",  # 03's experiment; its latest finished run is used unless train_run_id is set
    "train_run_id": "",
    "experiment": "",
    "vs_endpoint": AI_SEARCH_ENDPOINT,
    "vector_table": ITEM_EMBEDDINGS,
    "index": ITEM_EMBEDDINGS_INDEX,
    "item_model": ITEM_TOWER,
    "user_model": USER_TOWER,
}
for name, default in names.items():
    dbutils.widgets.text(name, default)
P = {name: dbutils.widgets.get(name) for name in names}
if not all(
    re.fullmatch(r"[\w-]+", P[n]) for n in ("catalog", "schema", "vector_table", "index", "item_model", "user_model")
):
    raise ValueError("Supply a catalog, schema and object names using letters, digits, underscores or hyphens.")
if P["tower"] not in ("item", "user"):
    raise ValueError("Supply tower=item or tower=user.")
prefix = f"{P['catalog']}.{P['schema']}"
VECTOR_TABLE, INDEX = f"{prefix}.{P['vector_table']}", f"{prefix}.{P['index']}"
ITEM_MODEL, USER_MODEL = f"{prefix}.{P['item_model']}", f"{prefix}.{P['user_model']}"

# MLflow would read the repo's uv.lock (next to this notebook) as the model's requirements, which clash with the
# versions the job environment has installed (cloudpickle 3.1.3 vs 3.1.1 on AI v6). Infer them from the environment.
os.environ["MLFLOW_UV_AUTO_DETECT"] = "false"
mlflow.set_registry_uri("databricks-uc")
fe = FeatureEngineeringClient()
client = mlflow.MlflowClient()
TAGS = {"slice": "S9", "issue": "9"}
print(torch.__version__, torch.cuda.is_available())

# COMMAND ----------

# MAGIC %md
# MAGIC ## The checkpoint from `03_train_towers`

# COMMAND ----------

run_id = P["train_run_id"]
if not run_id:
    runs = mlflow.search_runs(
        experiment_names=[P["train_experiment"]],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    run_id = runs.iloc[0]["run_id"]
path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="checkpoint/towers.pt")
checkpoint = torch.load(path, map_location="cpu", weights_only=False)  # our own artifact: state dicts + vocabs
print(run_id, checkpoint["inputs"], {k: len(v) for k, v in checkpoint["vocabs"].items()})

features = {spec.name: fe.get_feature(full_name=f"{prefix}.{spec.name}") for spec in TRACER}
LIB = os.path.join(os.getcwd(), "lib")  # the pyfunc imports lib.inference / lib.towers / lib.training
PIP = [f"torch=={torch.__version__.split('+')[0]}"]
OUTPUT = Schema([TensorSpec(np.dtype(np.float32), (-1, D))])


def log_tower(tower, spec):
    """fe.log_model one tower with its Feature View feature. The spine holds the entity key and, as the lookup
    time, now: the latest value per entity, as at serving."""
    entities = spark.table(f"{prefix}.{spec.table}").select(spec.entity).distinct()
    spine = entities.withColumn(spec.timeseries, F.current_timestamp())
    training_set = fe.create_training_set(df=spine, features=[features[spec.name]], label=None)
    info = fe.log_model(
        model=TowerModel(checkpoint, tower),
        artifact_path=f"{tower}_tower",
        flavor=mlflow.pyfunc,
        training_set=training_set,
        output_schema=OUTPUT,
        code_paths=[LIB],
        extra_pip_requirements=PIP,
    )
    return info, spine


(item_spec,) = [s for s in TRACER if s.tower == "item"]
(user_spec,) = [s for s in TRACER if s.tower == "user"]
if P["experiment"]:
    mlflow.set_experiment(P["experiment"])
run = mlflow.start_run(run_name=f"log_and_index_{P['tower']}")
mlflow.log_params({"train_run_id": run_id, "tower": P["tower"]})

# COMMAND ----------

# MAGIC %md
# MAGIC ## User tower (`tower=user`): log, then express registration (S2)
# MAGIC `env_pack` tars this environment into the model version; with the FE client still in it the endpoint can't
# MAGIC load the model, so uninstall it first (the model's requirements bring `databricks-feature-lookup`).

# COMMAND ----------

if P["tower"] == "user":
    from mlflow.utils.env_pack import EnvPackConfig

    user_info, _ = log_tower("user", user_spec)
    mlflow.end_run()
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "databricks-feature-engineering"], check=True)
    user_version = mlflow.register_model(
        model_uri=user_info.model_uri, name=USER_MODEL, env_pack=EnvPackConfig(name="databricks_model_serving")
    ).version
    for key, value in {**TAGS, "train_run_id": run_id}.items():
        client.set_registered_model_tag(USER_MODEL, key, value)
    user_checks = {
        "tower": "user",
        "train_run_id": run_id,
        "log_run_id": run.info.run_id,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "user_model": f"{USER_MODEL}/{user_version}",
    }
    print(json.dumps(user_checks, indent=2))
    dbutils.notebook.exit(json.dumps(user_checks))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Item tower (`tower=item`): log, register, score every product

# COMMAND ----------

item_info, products = log_tower("item", item_spec)
mlflow.end_run()
item_version = mlflow.register_model(item_info.model_uri, ITEM_MODEL).version
for key, value in {**TAGS, "train_run_id": run_id}.items():
    client.set_registered_model_tag(ITEM_MODEL, key, value)

# The registered version: score_batch resolves MLflow 3's logged-model URI (models:/m-...) as a UC model name.
scored = fe.score_batch(model_uri=f"models:/{ITEM_MODEL}/{item_version}", df=products, result_type="array<float>")
vectors = scored.select("product_id", F.col("prediction").alias("embedding"))
(
    vectors.write.mode("overwrite")
    .option("overwriteSchema", "true")
    .option("delta.enableChangeDataFeed", "true")  # Delta Sync indexes read the change feed
    .saveAsTable(VECTOR_TABLE)
)
spark.sql(f"ALTER TABLE {VECTOR_TABLE} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
table_stats = (
    spark.table(VECTOR_TABLE)
    .select(
        F.count("*").alias("rows"),
        F.countDistinct("product_id").alias("products"),
        F.min(F.size("embedding")).alias("min_dim"),
        F.max(F.size("embedding")).alias("max_dim"),
        F.max(F.abs(F.sqrt(F.aggregate("embedding", F.lit(0.0), lambda a, x: a + x * x)) - 1)).alias("max_norm_err"),
    )
    .first()
    .asDict()
)
n_products = spark.table(f"{prefix}.{item_spec.table}").select("product_id").distinct().count()
print(table_stats, n_products)
assert table_stats["rows"] == table_stats["products"] == n_products, (table_stats, n_products)
assert table_stats["min_dim"] == table_stats["max_dim"] == D and table_stats["max_norm_err"] < 1e-5, table_stats

# COMMAND ----------

# MAGIC %md
# MAGIC ## AI Search: endpoint and Delta Sync index (kept between sessions)

# COMMAND ----------

vsc = VectorSearchClient(disable_notice=True)
if P["vs_endpoint"] not in [e["name"] for e in vsc.list_endpoints().get("endpoints", [])]:
    vsc.create_endpoint_and_wait(name=P["vs_endpoint"], endpoint_type="STANDARD")

if INDEX in [i["name"] for i in vsc.list_indexes(P["vs_endpoint"]).get("vector_indexes", [])]:
    index = vsc.get_index(endpoint_name=P["vs_endpoint"], index_name=INDEX)
    index.wait_until_ready()
    index.sync()
else:
    index = vsc.create_delta_sync_index(
        endpoint_name=P["vs_endpoint"],
        index_name=INDEX,
        source_table_name=VECTOR_TABLE,
        pipeline_type="TRIGGERED",
        primary_key="product_id",
        embedding_dimension=D,
        embedding_vector_column="embedding",
    )
index.wait_until_ready(timeout=timedelta(minutes=40), wait_for_updates=True)  # this run's write is in
status = index.describe()["status"]
assert status.get("indexed_row_count") == n_products, (status, n_products)
description = index.describe()
spec = description["delta_sync_index_spec"]["embedding_vector_columns"][0]
print(json.dumps(status, indent=2), spec)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Check: a nearest-neighbour query returns 10 ids
# MAGIC Query with trained products' own vectors (products unseen in training share `<unk>`, so may tie) and compare
# MAGIC with an exact top 10 over the table. AI Search is approximate: in run 642831578420179 it returned 10
# MAGIC neighbours without the query product itself, which a filtered query showed is in the index with score 1.
# MAGIC So recall is measured and reported here, not asserted.

# COMMAND ----------

trained = sorted(p for p in checkpoint["vocabs"]["product_id"] if not p.startswith("<"))
sample = trained[:: max(1, len(trained) // 20)][:20]
queries = spark.table(VECTOR_TABLE).where(F.col("product_id").isin(sample)).collect()
ann = {
    q.product_id: [
        row[0]
        for row in index.similarity_search(
            query_vector=[float(x) for x in q.embedding], columns=["product_id"], num_results=TOP_K
        )["result"]["data_array"]
    ]
    for q in queries
}
dot = F.aggregate(F.zip_with("q.embedding", "v.embedding", lambda a, b: a * b), F.lit(0.0), lambda acc, x: acc + x)
exact_rows = (
    spark.table(VECTOR_TABLE)
    .where(F.col("product_id").isin(sample))
    .alias("q")
    .crossJoin(spark.table(VECTOR_TABLE).alias("v"))
    .select(F.col("q.product_id").alias("query"), F.col("v.product_id").alias("hit"), dot.alias("score"))
    .withColumn("rank", F.row_number().over(Window.partitionBy("query").orderBy(F.desc("score"), "hit")))
    .where(F.col("rank") <= TOP_K)
    .collect()
)
exact = {}
for row in sorted(exact_rows, key=lambda r: (r.query, r.rank)):
    exact.setdefault(row.query, []).append(row.hit)
recall = {q: len(set(ann[q]) & set(exact[q])) / TOP_K for q in ann}
planted = queries[0].product_id
top = ann[planted]
retrieval = {
    "queries": len(ann),
    "all_return_10": all(len(v) == TOP_K for v in ann.values()),
    "mean_recall_at_10_vs_exact": round(sum(recall.values()) / len(recall), 3),
    "self_in_ann_top_10": round(sum(q in ann[q] for q in ann) / len(ann), 3),
    "self_is_exact_top_1": round(sum(exact[q][0] == q for q in exact) / len(exact), 3),
}
print(planted, top, json.dumps(retrieval, indent=2))
assert retrieval["all_return_10"] and len(ann) == len(sample), ann
known = spark.table(VECTOR_TABLE).where(F.col("product_id").isin([p for v in ann.values() for p in v])).count()
assert known == len({p for v in ann.values() for p in v}), "AI Search returned ids not in the vector table"

# COMMAND ----------

checks = {
    "tower": "item",
    "train_run_id": run_id,
    "log_run_id": run.info.run_id,
    "item_model": f"{ITEM_MODEL}/{item_version}",
    "vector_table": VECTOR_TABLE,
    "vector_table_stats": table_stats,
    "n_products": n_products,
    "index": INDEX,
    "vs_endpoint": P["vs_endpoint"],
    "index_embedding_dimension": spec["embedding_dimension"],
    "indexed_row_count": status.get("indexed_row_count"),
    "query_product_id": planted,
    "top_10": top,
    "retrieval": retrieval,
}
print(json.dumps(checks, indent=2))
assert checks["index_embedding_dimension"] == D and checks["indexed_row_count"] == n_products, checks
dbutils.notebook.exit(json.dumps(checks))
