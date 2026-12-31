# Databricks notebook source
# MAGIC %md
# MAGIC # S2 spike · 3/3 · Tear down everything the spike created
# MAGIC
# MAGIC Runs even if the earlier tasks failed. Deletes the endpoint, every model version and the registered model, the
# MAGIC online materialization with its managed job, online table and view, the feature and the source table. Only
# MAGIC "not found" counts as already gone; any other error fails the task.

# COMMAND ----------

import json

from databricks.feature_engineering import FeatureEngineeringClient
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound

for name in ("catalog", "schema", "table", "feature", "model", "endpoint"):
    dbutils.widgets.text(name, "")
P = {name: dbutils.widgets.get(name) for name in ("catalog", "schema", "table", "feature", "model", "endpoint")}
TABLE = f"{P['catalog']}.{P['schema']}.{P['table']}"
FEATURE = f"{P['catalog']}.{P['schema']}.{P['feature']}"
MODEL = f"{P['catalog']}.{P['schema']}.{P['model']}"
w = WorkspaceClient()
fe = FeatureEngineeringClient()
deleted, errors = [], []


def absent(error):
    return isinstance(error, NotFound) or "not found" in str(error).lower() or "does not exist" in str(error).lower()


def attempt(label, fn):
    try:
        fn()
        deleted.append(label)
    except Exception as error:  # noqa: BLE001 - a spike records any error as its finding
        if not absent(error):
            errors.append(f"{label}: {type(error).__name__}: {str(error)[:300]}")


attempt(f"endpoint {P['endpoint']}", lambda: w.serving_endpoints.delete(P["endpoint"]))

try:
    versions = [v.version for v in w.model_versions.list(full_name=MODEL)]
except Exception as error:  # noqa: BLE001 - a spike records any error as its finding
    versions = []
    if not absent(error):
        errors.append(f"list versions: {error}")
for v in versions:
    attempt(f"model version {MODEL} v{v}", lambda v=v: w.model_versions.delete(full_name=MODEL, version=v))
attempt(f"model {MODEL}", lambda: w.registered_models.delete(full_name=MODEL))

try:
    materializations = list(fe.list_materialized_features(feature_name=FEATURE))
except Exception as error:  # noqa: BLE001 - a spike records any error as its finding
    materializations = []
    if not absent(error):
        errors.append(f"list materializations: {error}")
for m in materializations:
    # Deleting a materialization left its online (synced) table and that table's _latest_view behind, and, while its
    # first run was still going, its system-managed job (hidden from `jobs list`, triggered by the source table)
    # (seen 2026-12-31), so they go too.
    detail = w.api_client.do("GET", f"/api/2.0/feature-engineering/materialized-features/{m.materialized_feature_id}")
    attempt(
        f"materialization {m.materialized_feature_id}",
        lambda m=m: fe.delete_materialized_feature(materialized_feature=m),
    )
    attempt(f"materialization job {detail['job_id']}", lambda d=detail: w.jobs.delete(d["job_id"]))
    if detail.get("table_name"):
        attempt(
            f"online table {detail['table_name']}",
            lambda d=detail: w.database.delete_synced_database_table(d["table_name"]),
        )
        attempt(
            f"view {detail['table_name']}_latest_view",
            lambda d=detail: spark.sql(f"DROP VIEW IF EXISTS {d['table_name']}_latest_view"),
        )
attempt(f"feature {FEATURE}", lambda: fe.delete_feature(full_name=FEATURE))
attempt(f"table {TABLE}", lambda: spark.sql(f"DROP TABLE IF EXISTS {TABLE}"))

# Anything still in the schema named after the spike (e.g. an online table the materialization left behind).
left = [
    r.tableName for r in spark.sql(f"SHOW TABLES IN {P['catalog']}.{P['schema']}").collect() if "issue2" in r.tableName
]
if left:
    errors.append(f"tables left: {left}")
result = {"deleted": deleted, "errors": errors}
print(json.dumps(result, indent=2))
if errors:
    raise RuntimeError(json.dumps(errors))
dbutils.notebook.exit(json.dumps(result))
