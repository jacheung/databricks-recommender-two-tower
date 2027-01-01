# Databricks notebook source
# MAGIC %md
# MAGIC # Spike S3 · Does `fe.score_batch` pass `product_id` to the model?
# MAGIC
# MAGIC The item tower embeds `product_id`, which is also the lookup key for its item features. Serving endpoints strip
# MAGIC lookup keys before the model. This checks whether `fe.score_batch` does the same, by logging a probe model that
# MAGIC returns the columns it receives, and what changes when the id is also sent as a `RequestSource` field.
# MAGIC
# MAGIC Everything is created in a throwaway schema (`<schema>_issue3` by default) and dropped at the end.

# COMMAND ----------

import json
import re
from importlib.metadata import version

import mlflow
import pandas as pd
from databricks.feature_engineering import FeatureEngineeringClient
from databricks.feature_engineering.entities import ColumnSelection, DeltaTableSource, RequestSource
from mlflow.types import ColSpec, DataType, Schema

dbutils.widgets.text("catalog", "")
dbutils.widgets.text("source_schema", "")
dbutils.widgets.text("spike_schema", "")
catalog = dbutils.widgets.get("catalog")
source_schema = dbutils.widgets.get("source_schema")
spike_schema = dbutils.widgets.get("spike_schema")
if not all(re.fullmatch(r"\w+", n) for n in (catalog, source_schema, spike_schema)) or "issue" not in spike_schema:
    raise ValueError("Supply a catalog, the data schema and a throwaway spike schema named with its issue")

fe = FeatureEngineeringClient()
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{spike_schema}")
items = f"{catalog}.{spike_schema}.items"
spark.sql(
    f"CREATE OR REPLACE TABLE {items} AS SELECT product_id, CAST(price AS DOUBLE) AS price, "
    f"CAST(launch_date AS TIMESTAMP) AS launch_ts FROM {catalog}.{source_schema}.products "
    "ORDER BY product_id LIMIT 20"
)
user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/two-tower-spike-issue3")

# COMMAND ----------

# MAGIC %md
# MAGIC ## A probe model: it returns the columns it was given, and the id if it got one

# COMMAND ----------


class Probe(mlflow.pyfunc.PythonModel):
    def predict(self, context, model_input: pd.DataFrame):
        cols = sorted(model_input.columns)
        return [
            json.dumps({"columns": cols, "product_id": row.get("product_id"), "item_id": row.get("item_id")})
            for row in model_input.to_dict("records")
        ]


price = fe.create_feature(
    source=DeltaTableSource(catalog_name=catalog, schema_name=spike_schema, table_name="items"),
    function=ColumnSelection("price"),
    entity=["product_id"],
    timeseries_column="launch_ts",
    catalog_name=catalog,
    schema_name=spike_schema,
    name="price",
)
keys = spark.sql(f"SELECT product_id, current_timestamp() AS launch_ts FROM {items}")
item_id = fe.create_feature(
    source=RequestSource.from_dataframe(dataframe=keys.selectExpr("product_id AS item_id")),
    function=ColumnSelection("item_id"),
    catalog_name=catalog,
    schema_name=spike_schema,
    name="item_id",
)


def probe(name, features, df):
    """Log the probe with these features, then score_batch df. Returns what training and the model saw."""
    with mlflow.start_run(run_name=f"s3-{name}"):
        training_set = fe.create_training_set(df=df, features=features, label=None)
        training_columns = sorted(training_set.load_df().columns)
        fe.log_model(
            model=Probe(),
            artifact_path="model",
            flavor=mlflow.pyfunc,
            training_set=training_set,
            output_schema=Schema([ColSpec(DataType.string)]),
        )
        uri = f"runs:/{mlflow.active_run().info.run_id}/model"
    scored = fe.score_batch(model_uri=uri, df=df, result_type="string")
    seen = [json.loads(r.prediction) for r in scored.select("prediction").collect()]
    return {
        "training_set_columns": training_columns,
        "score_batch_df_columns": sorted(df.columns),
        "model_input_columns": seen[0]["columns"],
        "product_id_reached_model": all(s["product_id"] is not None for s in seen),
        "item_id_reached_model": all(s["item_id"] is not None for s in seen),
        "ids_match": all(s["item_id"] in (None, s["product_id"]) for s in seen),
        "rows": len(seen),
    }


# COMMAND ----------

# MAGIC %md
# MAGIC ## A: `product_id` as the lookup key only. B: also sent as the `RequestSource` field `item_id`

# COMMAND ----------

results = {}
for name, features, df in [
    ("key_only", [price], keys),
    ("request_source", [price, item_id], keys.withColumn("item_id", keys.product_id)),
]:
    try:
        results[name] = probe(name, features, df)
    except Exception as e:  # noqa: BLE001 - a failed variant is a finding, not a reason to stop
        results[name] = {"error": f"{type(e).__name__}: {e}"[:2000]}
    print(name, json.dumps(results[name], indent=2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Tear down: features, the throwaway schema and the experiment

# COMMAND ----------

for feature in (price, item_id):
    try:
        fe.delete_feature(full_name=f"{catalog}.{spike_schema}.{feature.name}")
    except Exception as e:  # noqa: BLE001 - teardown carries on; the schema drop below removes leftovers
        print("delete_feature", feature.name, e)
spark.sql(f"DROP SCHEMA IF EXISTS {catalog}.{spike_schema} CASCADE")
mlflow.delete_experiment(mlflow.get_experiment_by_name(f"/Users/{user}/two-tower-spike-issue3").experiment_id)

versions = {p: version(p) for p in ("databricks-feature-engineering", "mlflow-skinny")}
dbutils.notebook.exit(json.dumps({"versions": versions, **results}))
