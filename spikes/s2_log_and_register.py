# Databricks notebook source
# MAGIC %md
# MAGIC # S2 spike · 1/3 · `fe.log_model` on AI Runtime, then express registration
# MAGIC
# MAGIC Runs on AI Runtime (one A10, AI environment v6). Builds a throwaway Feature View feature (`x` per `user_id`,
# MAGIC `ColumnSelection` over a 5-row Delta table, materialized to the online store), logs a tiny torch pyfunc with
# MAGIC `fe.log_model`, and registers it with `env_pack="databricks_model_serving"`. `s2_serve_and_query` then serves it
# MAGIC and checks the endpoint looks `x` up itself. `s2_teardown` deletes everything.
# MAGIC
# MAGIC `fe.log_model` has no `env_pack` argument (its extra kwargs go to `save_model`), so it logs without
# MAGIC `registered_model_name` and `mlflow.register_model(..., env_pack=...)` registers the logged model, after
# MAGIC uninstalling `databricks-feature-engineering` from the environment it packs (see the register cell).

# COMMAND ----------

import json
import subprocess
import sys
import time
from datetime import datetime

import mlflow
import torch
from databricks.feature_engineering import FeatureEngineeringClient
from databricks.feature_engineering.entities import ColumnSelection, DeltaTableSource, OnlineStoreConfig, TableTrigger
from mlflow.utils.env_pack import EnvPackConfig

for name in ("catalog", "schema", "online_store", "table", "feature", "model"):
    dbutils.widgets.text(name, "")
P = {name: dbutils.widgets.get(name) for name in ("catalog", "schema", "online_store", "table", "feature", "model")}
TABLE = f"{P['catalog']}.{P['schema']}.{P['table']}"
FEATURE = f"{P['catalog']}.{P['schema']}.{P['feature']}"
MODEL = f"{P['catalog']}.{P['schema']}.{P['model']}"
fe = FeatureEngineeringClient()
result = {"torch": torch.__version__, "cuda": torch.cuda.is_available()}

# COMMAND ----------

# Throwaway source: x = 10 * i + 0.5 for users u0..u4. CDF on, so the TableTrigger materialization can follow it.
rows = [(f"u{i}", 10.0 * i + 0.5, datetime(2025, 1, 1)) for i in range(5)]
spark.createDataFrame(rows, "user_id string, x double, ts timestamp").write.mode("overwrite").option(
    "delta.enableChangeDataFeed", "true"
).saveAsTable(TABLE)

source = DeltaTableSource(catalog_name=P["catalog"], schema_name=P["schema"], table_name=P["table"])
feature = fe.create_feature(
    source=source,
    function=ColumnSelection("x"),
    entity=["user_id"],
    timeseries_column="ts",
    catalog_name=P["catalog"],
    schema_name=P["schema"],
    name=P["feature"],
)
materialized = fe.materialize_features(
    features=[feature],
    online_config=OnlineStoreConfig(
        catalog_name=P["catalog"],
        schema_name=P["schema"],
        table_name_prefix=P["feature"],
        online_store_name=P["online_store"],
    ),
    trigger=TableTrigger(),
)
result["materialized"] = [m.materialized_feature_id for m in materialized or []]
print(result)

# COMMAND ----------

# The model reads the looked-up feature and runs it through torch on the GPU: y = 2x + 1.


class Tiny(mlflow.pyfunc.PythonModel):
    def __init__(self, feature_column):
        self.feature_column = feature_column

    def load_context(self, context):
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.layer = torch.nn.Linear(1, 1).to(self.device)
        with torch.no_grad():
            self.layer.weight.fill_(2.0)
            self.layer.bias.fill_(1.0)

    def predict(self, context, model_input, params=None):
        import torch

        x = torch.tensor(model_input[self.feature_column].to_numpy(dtype="float32")).reshape(-1, 1)
        with torch.no_grad():
            return self.layer(x.to(self.device)).cpu().numpy().ravel().tolist()


spine = spark.createDataFrame(
    [(f"u{i}", datetime(2025, 2, 1), 0.0) for i in range(5)], "user_id string, ts timestamp, label double"
)
training_set = fe.create_training_set(df=spine, features=[feature], label="label")
train_pdf = training_set.load_df().toPandas().sort_values("user_id")
assert train_pdf[P["feature"]].tolist() == [r[1] for r in rows], train_pdf
model = Tiny(P["feature"])
model.load_context(None)
assert model.predict(None, train_pdf) == [2 * r[1] + 1 for r in rows]

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc")
with mlflow.start_run(run_name="s2_express_fe") as run:
    info = fe.log_model(
        model=model,
        artifact_path="model",
        flavor=mlflow.pyfunc,
        training_set=training_set,
        extra_pip_requirements=[f"torch=={torch.__version__.split('+')[0]}"],
    )
result["run_id"] = run.info.run_id
result["model_uri"] = info.model_uri
model_dir = mlflow.artifacts.download_artifacts(artifact_uri=info.model_uri)
with open(f"{model_dir}/requirements.txt") as f:
    result["requirements"] = f.read().split()

# env_pack tars this environment (sys.prefix) into the model version. Run 583419529010348 packed it with
# databricks-feature-engineering still installed, and the endpoint failed to load: "The Databricks Lookup client from
# databricks-feature-lookup and Databricks Feature Store client from databricks-feature-engineering cannot be
# installed in the same python environment". fe.log_model is done, so uninstall the client before packing; the
# model's requirements bring databricks-feature-lookup instead.
assert not any(r.startswith("databricks-feature-engineering") for r in result["requirements"]), result
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "databricks-feature-engineering"], check=True)

t0 = time.perf_counter()
try:
    version = mlflow.register_model(
        model_uri=info.model_uri, name=MODEL, env_pack=EnvPackConfig(name="databricks_model_serving")
    ).version
    result.update(registered=True, version=str(version))
except Exception as error:  # noqa: BLE001 - the finding: record why, then fail the task (teardown still runs)
    result.update(registered=False, error=f"{type(error).__name__}: {str(error)[:2000]}")
result["register_seconds"] = round(time.perf_counter() - t0, 1)
print(json.dumps(result, indent=2))
dbutils.jobs.taskValues.set("result", json.dumps(result))
if not result["registered"]:
    raise RuntimeError(result["error"])
dbutils.jobs.taskValues.set("version", result["version"])
dbutils.notebook.exit(json.dumps(result))
