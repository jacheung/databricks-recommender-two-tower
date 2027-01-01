# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Evaluate
# MAGIC
# MAGIC Every ablation row is scored on the same test events and slices (PLAN.md, Signal budget).
# MAGIC A test event is an `add_to_cart` from the cutoff on; its cart is the items added earlier in the same session.
# MAGIC Candidates are the products launched by that day, minus the cart. Hit@10 is the share of test events whose
# MAGIC added item is in the top 10. This version fills the popularity and ALS rows.

# COMMAND ----------

import json
import re

from lib.als import ALS
from lib.contracts import CUTOFF, SLICES, TOP_K
from lib.evaluation import Popularity, evaluate, test_events

dbutils.widgets.text("catalog", "")
dbutils.widgets.text("schema", "")
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
if not all(re.fullmatch(r"[\w-]+", name) for name in (catalog, schema)):
    raise ValueError("Supply a catalog and schema using letters, digits, underscores or hyphens.")

namespace = f"`{catalog}`.`{schema}`"
spark.conf.set("spark.sql.session.timeZone", "UTC")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load the events, products and orders
# MAGIC Only the columns the evaluation reads, and only events with a product.

# COMMAND ----------

events = spark.sql(f"""
    SELECT event_id, session_id, user_id, event_type, product_id, event_time
    FROM {namespace}.session_events WHERE product_id IS NOT NULL
""").toPandas()
products = spark.sql(f"SELECT product_id, category, launch_date FROM {namespace}.products").toPandas()
orders = spark.sql(f"SELECT user_id, basket, order_time FROM {namespace}.orders").toPandas()
print(len(events), "events,", len(products), "products,", len(orders), "orders")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Test events and slices

# COMMAND ----------

test = test_events(events, products, orders, CUTOFF)
display(test.head(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Popularity baseline
# MAGIC Rank products by `add_to_cart` events before the cutoff (the training label), ties by `product_id`;
# MAGIC recommend the top 10 launched by the event's day and not already in the cart.

# COMMAND ----------

popularity = Popularity(events, products, CUTOFF)
results = {"popularity": evaluate(test, lambda row: popularity.top_k(row.event_time.date(), row.cart, k=TOP_K))}

# COMMAND ----------

# MAGIC %md
# MAGIC ## ALS baseline (the starter)
# MAGIC Implicit ALS on signed-in orders before the cutoff, rated by the share of the user's ordered items
# MAGIC (`lib/als.py`, ported from recommender-system-starter). ALS has no vector for guests, users without orders,
# MAGIC or items nobody ordered, so those events get no recommendations and count as misses; PLAN.md reports the
# MAGIC cold-start and guest cells as n/a.

# COMMAND ----------

als = ALS(orders, products, CUTOFF)
results["als"] = evaluate(test, lambda row: als.top_k(row.user_id, row.event_time.date(), row.cart, k=TOP_K))
als_coverage = {
    "users_with_factors": len(als.user_index),
    "items_with_factors": len(als.items),
    "test_events_with_user_factors": int(test["user_id"].isin(als.user_index).sum()),
}
print(als_coverage)

# COMMAND ----------

for model, slices in results.items():
    print(model, {name: f"{s['hit_at_k']:.3f} ({s['events']:,})" for name, s in slices.items()})

# COMMAND ----------

dbutils.notebook.exit(
    json.dumps(
        {
            "cutoff": CUTOFF.isoformat(),
            "test_users": int(test["user_id"].nunique()),
            "slice_counts": {name: int(test[name].sum()) for name in SLICES},
            "hit_at_10": results,
            "als_coverage": als_coverage,
        }
    )
)
