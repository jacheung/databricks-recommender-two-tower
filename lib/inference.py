"""Each tower as an MLflow pyfunc over 03_train_towers' checkpoint (04_log_and_index logs them with fe.log_model).

The model selects its inputs by name: `fe.score_batch` passes every `df` column (the lookup key and the timeseries
column too), and a serving endpoint strips lookup keys, so a missing id column reads as no id (`<guest>` for users).
Encoding is the one training used (`lib.training.encode_rows`), so vectors match the trained towers exactly.
"""

import mlflow
import numpy as np
import pandas as pd

from lib.towers import Tower

TOWERS = {"user": "user_id", "item": "product_id"}


class TowerModel(mlflow.pyfunc.PythonModel):
    def __init__(self, checkpoint: dict, tower: str):
        if tower not in TOWERS:
            raise ValueError(f"tower must be one of {sorted(TOWERS)}, not {tower!r}")
        self.tower = tower
        self.state_dict = {k: v.cpu() for k, v in checkpoint[f"{tower}_tower"].items()}
        self.vocabs = checkpoint["vocabs"]
        self.inputs = checkpoint["inputs"]

    def load_context(self, context):
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        n_ids, _ = self.state_dict["embedding.weight"].shape
        n_features = self.state_dict["mlp.0.weight"].shape[1] - self.state_dict["embedding.weight"].shape[1]
        self.model = Tower(n_ids, n_features=n_features)
        self.model.load_state_dict(self.state_dict)
        self.model.to(self.device).eval()

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        import torch

        from lib.training import encode_rows

        # encode_rows encodes both towers' columns; give the other tower's columns as nulls.
        n = len(model_input)
        columns = [*TOWERS.values(), *self.inputs["user"], *self.inputs["item"]]
        rows = pd.DataFrame({name: model_input[name] if name in model_input else [None] * n for name in columns})
        rows = rows.astype(object).where(rows.notna(), None)
        batch = encode_rows(rows, self.vocabs)
        with torch.no_grad():
            vectors = self.model(
                batch[TOWERS[self.tower]].to(self.device), batch[f"{self.tower}_features"].to(self.device)
            )
        return vectors.cpu().numpy().astype(np.float32)
