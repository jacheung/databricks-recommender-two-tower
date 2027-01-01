# Databricks notebook source
# MAGIC %md
# MAGIC # S2 spike · 2/3 · Serve the express-registered `fe.log_model` model and check the lookup
# MAGIC
# MAGIC Runs on serverless (environment 6). Serves the version `s2_log_and_register` registered on a GPU endpoint
# MAGIC (express serving has to match the registration compute), with scale-to-zero off. Requests carry only
# MAGIC `user_id`, the lookup key: the model returns `2x + 1`, so a response equal to `2x + 1` for the table's `x` means
# MAGIC the endpoint looked `x` up from the online store. The endpoint checks the online table exists when it is
# MAGIC created (a first run failed in seconds with "Feature table ... does not exist"), so this waits for the
# MAGIC materialization's first run to create it. `s2_teardown` deletes the endpoint.

# COMMAND ----------

import json
import time

from databricks.feature_engineering import FeatureEngineeringClient
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput, ServingModelWorkloadType

for name in ("catalog", "schema", "feature", "model", "endpoint"):
    dbutils.widgets.text(name, "")
P = {name: dbutils.widgets.get(name) for name in ("catalog", "schema", "feature", "model", "endpoint")}
MODEL = f"{P['catalog']}.{P['schema']}.{P['model']}"
ENDPOINT = P["endpoint"]
version = dbutils.jobs.taskValues.get(taskKey="log_and_register", key="version")
w = WorkspaceClient()
result = {"endpoint": ENDPOINT, "model": MODEL, "version": version, "workload_type": "GPU_SMALL"}

# COMMAND ----------

# Wait for the online table: the materialization's job creates it on its first run.
(materialized,) = FeatureEngineeringClient().list_materialized_features(
    feature_name=f"{P['catalog']}.{P['schema']}.{P['feature']}"
)
online_table = w.api_client.do(
    "GET", f"/api/2.0/feature-engineering/materialized-features/{materialized.materialized_feature_id}"
)["table_name"]
t0 = time.perf_counter()
for _ in range(60):  # up to 30 min
    if spark.catalog.tableExists(online_table):
        break
    time.sleep(30)
else:
    raise TimeoutError(f"{online_table} not created after 30 min")
result.update(online_table=online_table, online_table_wait_minutes=round((time.perf_counter() - t0) / 60, 1))

# COMMAND ----------

entity = ServedEntityInput(
    entity_name=MODEL,
    entity_version=version,
    workload_type=ServingModelWorkloadType.GPU_SMALL,
    workload_size="Small",
    scale_to_zero_enabled=False,
)
t0 = time.perf_counter()
w.serving_endpoints.create(name=ENDPOINT, config=EndpointCoreConfigInput(name=ENDPOINT, served_entities=[entity]))
for _ in range(120):  # up to 60 min
    endpoint = w.serving_endpoints.get(ENDPOINT)
    state = (endpoint.state.ready.value, endpoint.state.config_update.value)
    if state == ("READY", "NOT_UPDATING") or state[1] == "UPDATE_FAILED":
        break
    time.sleep(30)
result.update(state=list(state), ready_minutes=round((time.perf_counter() - t0) / 60, 1))
served_name = (endpoint.pending_config or endpoint.config).served_entities[0].name
if state[0] != "READY":
    try:
        result["build_logs_tail"] = w.serving_endpoints.build_logs(ENDPOINT, served_name).logs[-3000:]
    except Exception as error:  # noqa: BLE001 - a spike records any error as its finding
        result["build_logs_tail"] = f"{type(error).__name__}: {error}"
    try:
        result["server_logs_tail"] = w.serving_endpoints.logs(ENDPOINT, served_name).logs[-3000:]
    except Exception as error:  # noqa: BLE001 - a spike records any error as its finding
        result["server_logs_tail"] = f"{type(error).__name__}: {error}"
print(json.dumps(result, indent=2))

# COMMAND ----------

users = [f"u{i}" for i in range(5)]
expected = [2 * (10.0 * i + 0.5) + 1 for i in range(5)]
attempts = []
if state[0] == "READY":
    for _ in range(30):
        try:
            response = w.serving_endpoints.query(ENDPOINT, dataframe_records=[{"user_id": u} for u in users])
            attempts.append({"predictions": response.predictions})
            if [round(p, 4) for p in response.predictions] == expected:
                break
        except Exception as error:  # noqa: BLE001 - a spike records any error as its finding
            attempts.append({"error": f"{type(error).__name__}: {str(error)[:1000]}"})
        time.sleep(30)
result.update(
    expected=expected,
    attempts=len(attempts),
    last=attempts[-1] if attempts else None,
    lookup_works=bool(attempts)
    and attempts[-1].get("predictions") is not None
    and [round(p, 4) for p in attempts[-1]["predictions"]] == expected,
)
print(json.dumps(result, indent=2))
dbutils.jobs.taskValues.set("result", json.dumps(result))
dbutils.notebook.exit(json.dumps(result))
