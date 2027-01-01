# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Training set
# MAGIC
# MAGIC Tracer bullet: one row per `add_to_cart` before the cutoff, with the features `fe.create_training_set` looks up
# MAGIC point in time, and the cart rebuilt from the session's earlier `add_to_cart` events.
# MAGIC
# MAGIC | Column | From | As of |
# MAGIC |---|---|---|
# MAGIC | `user_id` | the event; guests get `<guest>` | — |
# MAGIC | `region` | Feature View (`ColumnSelection` on `users`) | `as_of` = event time − 1 ms |
# MAGIC | `category` | Feature View (`ColumnSelection` on `products`) | `as_of` |
# MAGIC | `order_count_90d` | Feature View (`Count` over a 90-day `SlidingWindow` on `orders`, 1-day slide) | midnight UTC before `as_of` |
# MAGIC | `cart_product_ids`, `cart_categories` | earlier `add_to_cart` events in the session, minus the labelled item | — |
# MAGIC
# MAGIC Skew traps this notebook guards against (and `tests/test_training_set.py` pins on the tiny fixture):
# MAGIC - **Counts are 0, not null, without history.** `count > 0` is the history flag, not `IS NOT NULL`.
# MAGIC - **The cart never holds the labelled item**: at serving the cart is what's already been added.
# MAGIC - **Last values never include the labelled event.** A `ColumnSelection` includes a row at the lookup time, so
# MAGIC   lookups use `as_of`, 1 ms before the event (event times are whole milliseconds).
# MAGIC
# MAGIC Every value is then checked against a direct pandas computation (`lib/training_set.py`): 0 mismatches.
# MAGIC Run on serverless environment 6 with `databricks-feature-engineering==0.16.1` (included in the job).

# COMMAND ----------

import json
import re
from datetime import timedelta

import pandas as pd
from databricks.feature_engineering import FeatureEngineeringClient
from databricks.feature_engineering.entities import AggregationFunction, Count, DeltaTableSource, SlidingWindow

from lib.contracts import CUTOFF, GUEST, LABEL_EVENT, TRAINING_SET
from lib.features import TRACER, WINDOWS
from lib.training_set import expected_features, spine

dbutils.widgets.text("catalog", "")
dbutils.widgets.text("schema", "")
dbutils.widgets.text("table", TRAINING_SET)
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
table = dbutils.widgets.get("table")
if not all(re.fullmatch(r"[\w-]+", name) for name in (catalog, schema, table)):
    raise ValueError("Supply a catalog, schema and table using letters, digits, underscores or hyphens.")
target = f"`{catalog}`.`{schema}`.`{table}`"

spark.conf.set("spark.sql.session.timeZone", "UTC")  # dates in the sources are UTC days, as in lib/training_set.py
fe = FeatureEngineeringClient()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Features
# MAGIC `01_feature_views` declares the tracer attributes. The window count is declared here (offline only for now;
# MAGIC it goes online with the full user features).

# COMMAND ----------


def declare_window(spec):
    try:
        return fe.create_feature(
            source=DeltaTableSource(catalog_name=catalog, schema_name=schema, table_name=spec.table),
            function=AggregationFunction(
                Count(input=spec.column),
                SlidingWindow(
                    window_duration=timedelta(days=spec.days), slide_duration=timedelta(days=spec.slide_days)
                ),
            ),
            entity=[spec.entity],
            timeseries_column=spec.timeseries,
            catalog_name=catalog,
            schema_name=schema,
            name=spec.name,
        )
    except Exception as error:  # definitions persist in UC across runs
        if "already exists" not in str(error).lower():
            raise
        return fe.get_feature(full_name=f"{catalog}.{schema}.{spec.name}")


features = [fe.get_feature(full_name=f"{catalog}.{schema}.{spec.name}") for spec in TRACER]
features += [declare_window(spec) for spec in WINDOWS]
print([f.name for f in features])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Spine
# MAGIC One row per `add_to_cart` before the cutoff. The SDK joins each feature on a spine column named after the
# MAGIC feature's timeseries column, so each of those is set to `as_of`.

# COMMAND ----------

events = (
    spark.table(f"`{catalog}`.`{schema}`.session_events")
    .where(f"event_type = '{LABEL_EVENT}' AND event_time < DATE'{CUTOFF.isoformat()}'")
    .select("event_id", "session_id", "user_id", "event_type", "product_id", "category", "event_time")
    .toPandas()
)
events["event_time"] = pd.to_datetime(events["event_time"], utc=True)
rows = spine(events, CUTOFF)
lookup_times = sorted({spec.timeseries for spec in (*TRACER, *WINDOWS)})

spine_df = spark.createDataFrame(
    rows,
    "event_id string, session_id string, user_id string, product_id string, event_time timestamp, "
    "as_of timestamp, cart_product_ids array<string>, cart_categories array<string>",
)
for column in lookup_times:
    spine_df = spine_df.withColumn(column, spine_df["as_of"])
print(len(rows), "rows; lookup columns", lookup_times)

# COMMAND ----------

# MAGIC %md
# MAGIC ## `fe.create_training_set` and write the Delta table

# COMMAND ----------

training_set = fe.create_training_set(df=spine_df, features=features, label=None, exclude_columns=lookup_times)
training_set.load_df().write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(target)
written = spark.table(target)
print(target, written.columns)
display(written.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Checks: skew traps and point in time
# MAGIC Recompute every feature from the source tables in pandas and compare row by row.

# COMMAND ----------

names = [spec.name for spec in (*TRACER, *WINDOWS)]
got = written.toPandas().set_index("event_id").loc[rows["event_id"]].reset_index()
tables = {
    spec.table: spark.table(f"`{catalog}`.`{schema}`.`{spec.table}`")
    .select(spec.entity, spec.timeseries, spec.column)
    .toPandas()
    for spec in (*TRACER, *WINDOWS)
}
expected = expected_features(rows, tables)

mismatches = {}
for name in names:
    a, b = got[name], expected[name]
    same = (a == b) | (a.isna() & b.isna())
    mismatches[name] = int((~same).sum())
    if mismatches[name]:
        print(name, "mismatches:\n", pd.DataFrame({"got": a, "expected": b, "event_id": got["event_id"]})[~same].head())

counts = [spec.name for spec in WINDOWS]
checks = {
    "rows": len(got),
    "rows_match_spine": written.count() == len(rows),
    "mismatches": mismatches,
    "null_counts": {name: int(got[name].isna().sum()) for name in counts},
    "history_share": {name: round(float((got[name] > 0).mean()), 4) for name in counts},
    "guest_rows": int((got["user_id"] == GUEST).sum()),
    "guest_nonzero_counts": {name: int((got.loc[got["user_id"] == GUEST, name] > 0).sum()) for name in counts},
    "carts_with_label": int(sum(p in c for p, c in zip(got["product_id"], got["cart_product_ids"], strict=True))),
    "non_empty_carts": int((got["cart_product_ids"].map(len) > 0).sum()),
    "lookups_after_event": int(
        (pd.to_datetime(got["as_of"], utc=True) >= pd.to_datetime(got["event_time"], utc=True)).sum()
    ),
    "null_share": {name: round(float(got[name].isna().mean()), 4) for name in names},
}
print(json.dumps(checks, indent=2))
assert checks["rows_match_spine"], checks
assert not any(mismatches.values()), mismatches
assert not any(checks["null_counts"].values()), checks
assert not any(checks["guest_nonzero_counts"].values()), checks
assert checks["carts_with_label"] == 0 and checks["lookups_after_event"] == 0, checks

# COMMAND ----------

dbutils.notebook.exit(json.dumps({"table": f"{catalog}.{schema}.{table}", "columns": written.columns, **checks}))
