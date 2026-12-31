# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Feature Views and the online store
# MAGIC
# MAGIC Tracer bullet: one user feature and one item feature, declared as Feature Views over the generated tables and
# MAGIC materialized to the Lakebase online store, where the serving endpoint will look them up.
# MAGIC
# MAGIC | Feature | Tower | Source | Entity | Function | Trigger |
# MAGIC |---|---|---|---|---|---|
# MAGIC | `region` | user | `users` | `user_id` | `ColumnSelection` (latest as of `signup_date`) | `TableTrigger` |
# MAGIC | `category` | item | `products` | `product_id` | `ColumnSelection` (latest as of `launch_date`) | `TableTrigger` |
# MAGIC
# MAGIC The online store is kept between sessions (PLAN.md, Billable resources). It never scales to zero.
# MAGIC Reruns are safe: the store, features and materializations are reused.
# MAGIC Run on serverless environment 6 with `databricks-feature-engineering==0.16.1` (included in the job).

# COMMAND ----------

import json
import re
import time

from databricks.feature_engineering import FeatureEngineeringClient
from databricks.feature_engineering.entities import (
    ColumnSelection,
    DeltaTableSource,
    OnlineStoreConfig,
    TableTrigger,
)

from lib.features import TRACER

dbutils.widgets.text("catalog", "")
dbutils.widgets.text("schema", "")
dbutils.widgets.text("online_store", "two-tower-online-store")
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
online_store = dbutils.widgets.get("online_store")
if not all(re.fullmatch(r"[\w-]+", name) for name in (catalog, schema)):
    raise ValueError("Supply a catalog and schema using letters, digits, underscores or hyphens.")
if not re.fullmatch(r"[a-z0-9-]+", online_store):
    raise ValueError("The online store name must be DNS compliant: lowercase letters, digits and hyphens.")

fe = FeatureEngineeringClient()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Online store (Lakebase)
# MAGIC Create it once; later runs reuse it. `get_online_store` returns None when it is missing.

# COMMAND ----------

store = fe.get_online_store(name=online_store)
if store is None:
    fe.create_online_store(name=online_store, capacity="CU_1")
for _ in range(40):  # bounded: long blocking polls can outlive a serverless session
    store = fe.get_online_store(name=online_store)
    if store is not None and str(store.state).upper().endswith("AVAILABLE"):
        break
    time.sleep(30)
else:
    raise TimeoutError(f"online store {online_store} is not available: {store and store.state}")
print(online_store, store.state)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Declare the features
# MAGIC Each is the latest value of one column per entity, as of the entity's timestamp (point in time in training).

# COMMAND ----------


def declare(spec):
    try:
        return fe.create_feature(
            source=DeltaTableSource(catalog_name=catalog, schema_name=schema, table_name=spec.table),
            function=ColumnSelection(spec.column),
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


features = {spec.name: declare(spec) for spec in TRACER}
print(sorted(features))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Materialize to the online store
# MAGIC `ColumnSelection` features are online only, refreshed on every commit to their source table.

# COMMAND ----------


def online_table(spec):
    for m in fe.list_materialized_features(feature_name=f"{catalog}.{schema}.{spec.name}"):
        if m.is_online:
            return m.table_name
    return None


pending = [spec for spec in TRACER if online_table(spec) is None]
if pending:
    fe.materialize_features(
        features=[features[spec.name] for spec in pending],
        online_config=OnlineStoreConfig(
            catalog_name=catalog,
            schema_name=schema,
            table_name_prefix="two_tower_online",
            online_store_name=online_store,
        ),
        trigger=TableTrigger(),
    )
tables = {spec.name: online_table(spec) for spec in TRACER}
print(tables)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Read both features back from the online store
# MAGIC For a known user and product, the online value must equal the source row.

# COMMAND ----------


def known(spec):
    """(entity id, source value) for the smallest id that has a value."""
    row = spark.sql(
        f"SELECT `{spec.entity}` AS id, `{spec.column}` AS value FROM `{catalog}`.`{schema}`.`{spec.table}` "
        f"WHERE `{spec.column}` IS NOT NULL ORDER BY id LIMIT 1"
    ).first()
    return row.id, row.value


def read_online(spec, entity_id):
    """The online row, or None until the first materialization run has created the table and written it."""
    try:
        rows = spark.sql(f"SELECT * FROM {tables[spec.name]} WHERE `{spec.entity}` = '{entity_id}'").collect()
    except Exception as error:
        if "TABLE_OR_VIEW_NOT_FOUND" not in str(error):
            raise
        return None
    return rows[0].asDict() if rows else None


readback = {}
for spec in TRACER:
    entity_id, expected = known(spec)
    deadline = time.time() + 30 * 60  # the first materialization run provisions a pipeline
    while (online := read_online(spec, entity_id)) is None and time.time() < deadline:
        time.sleep(30)
    if online is None:
        raise TimeoutError(f"{spec.name}: {spec.entity}={entity_id} never reached {tables[spec.name]}")
    readback[spec.name] = {
        "online_table": tables[spec.name],
        spec.entity: entity_id,
        "online_value": online.get(spec.name),
        "source_value": expected,
        "online_row": {k: str(v) for k, v in online.items()},
    }
    print(json.dumps(readback[spec.name], indent=2))
    assert online.get(spec.name) == expected, readback[spec.name]

# COMMAND ----------

dbutils.notebook.exit(json.dumps({"online_store": online_store, "features": readback}, default=str))
