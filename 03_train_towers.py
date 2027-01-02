# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Train towers
# MAGIC
# MAGIC Tracer bullet: train the user and item towers on one AI Runtime GPU (A10, AI environment v6) from the
# MAGIC `training_set` table `02_training_set` writes, and log the run to MLflow.
# MAGIC
# MAGIC | Tower | Inputs |
# MAGIC |---|---|
# MAGIC | User | `user_id` embedding (guests share `<guest>`) ‖ one-hot `region` |
# MAGIC | Item | `product_id` embedding (10% dropped to `<unk>` in training) ‖ one-hot `category` |
# MAGIC
# MAGIC Both: 2-layer MLP → L2-norm, D = 64; in-batch softmax, temperature 0.05, logQ correction (`lib/towers.py`).
# MAGIC The loop is `lib/training.py`; `tests/test_training.py` runs it on the tiny fixture. MLflow gets the
# MAGIC parameters, `train_loss` per epoch, and a checkpoint (both towers' weights and the vocabs) for `04`.

# COMMAND ----------

import json
import re
import tempfile
from itertools import pairwise

import mlflow
import torch

from lib.contracts import TRAINING_SET
from lib.training import TowerInputs, fit

for name, default in (("catalog", ""), ("schema", ""), ("table", TRAINING_SET), ("experiment", "")):
    dbutils.widgets.text(name, default)
for name in ("epochs", "batch_size", "lr"):
    dbutils.widgets.text(name, {"epochs": "5", "batch_size": "1024", "lr": "0.001"}[name])
catalog, schema, table, experiment = (dbutils.widgets.get(n) for n in ("catalog", "schema", "table", "experiment"))
if not all(re.fullmatch(r"[\w-]+", name) for name in (catalog, schema, table)):
    raise ValueError("Supply a catalog, schema and table using letters, digits, underscores or hyphens.")
params = {
    "epochs": int(dbutils.widgets.get("epochs")),
    "batch_size": int(dbutils.widgets.get("batch_size")),
    "lr": float(dbutils.widgets.get("lr")),
}
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device, torch.__version__, params)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load the training set

# COMMAND ----------

columns = ["user_id", "product_id", *TowerInputs.user, *TowerInputs.item]
rows = spark.table(f"`{catalog}`.`{schema}`.`{table}`").select(*columns).toPandas()
print(len(rows), "rows")
display(rows.head(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Train and log to MLflow

# COMMAND ----------

if experiment:
    mlflow.set_experiment(experiment)
with mlflow.start_run(run_name="train_towers_tracer") as run:
    mlflow.log_params({**params, "table": f"{catalog}.{schema}.{table}", "rows": len(rows), "device": device})
    mlflow.log_params({"user_inputs": ",".join(TowerInputs.user), "item_inputs": ",".join(TowerInputs.item)})
    result = fit(
        rows,
        device=device,
        on_epoch=lambda epoch, loss: mlflow.log_metric("train_loss", loss, step=epoch),
        **params,
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = f"{tmp}/towers.pt"
        torch.save(
            {
                "user_tower": result.user_tower.state_dict(),
                "item_tower": result.item_tower.state_dict(),
                "vocabs": result.vocabs,
                "inputs": TowerInputs._asdict(),
            },
            path,
        )
        mlflow.log_artifact(path, artifact_path="checkpoint")
    mlflow.log_dict({name: len(v) for name, v in result.vocabs.items()}, "vocab_sizes.json")
print(result.epoch_losses)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Check: loss decreases across epochs, as logged

# COMMAND ----------

logged = [
    m.value
    for m in sorted(
        mlflow.tracking.MlflowClient().get_metric_history(run.info.run_id, "train_loss"), key=lambda m: m.step
    )
]
checks = {
    "run_id": run.info.run_id,
    "experiment_id": run.info.experiment_id,
    "device": device,
    "rows": len(rows),
    "logged_train_loss": logged,
    "loss_decreases": all(b < a for a, b in pairwise(logged)),
    "vocab_sizes": {name: len(v) for name, v in result.vocabs.items()},
}
print(json.dumps(checks, indent=2))
assert device == "cuda", checks
assert len(logged) == params["epochs"] and checks["loss_decreases"], checks

# COMMAND ----------

dbutils.notebook.exit(json.dumps(checks))
