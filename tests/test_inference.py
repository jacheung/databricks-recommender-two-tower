"""04_log_and_index: each tower as a pyfunc over 03's checkpoint, on the tiny fixture."""

import cloudpickle
import numpy as np
import pandas as pd
import pytest
import torch

from lib import contracts as c
from lib.inference import TowerModel
from lib.training import TowerInputs, encode_rows, fit
from lib.training_set import expected_features, spine


@pytest.fixture(scope="module")
def checkpoint(tiny):
    """What 03_train_towers saves to MLflow, trained briefly on the tiny fixture."""
    tables = {name: table.to_pandas() for name, table in tiny.items()}
    rows = spine(tables["session_events"], c.CUTOFF)
    rows = pd.concat([rows, expected_features(rows, tables)], axis=1)
    result = fit(rows, epochs=1, batch_size=128, seed=0)
    return (
        {
            "user_tower": result.user_tower.state_dict(),
            "item_tower": result.item_tower.state_dict(),
            "vocabs": result.vocabs,
            "inputs": TowerInputs._asdict(),
        },
        result,
        rows,
    )


def loaded(checkpoint, tower):
    model = cloudpickle.loads(cloudpickle.dumps(TowerModel(checkpoint, tower)))  # as MLflow saves and loads it
    model.load_context(None)
    return model


def test_item_tower_gives_one_unit_vector_per_product_and_ignores_extra_columns(checkpoint, tiny):
    ckpt, result, _ = checkpoint
    products = tiny["products"].to_pandas()[["product_id", "category"]]
    df = products.assign(launch_date=pd.Timestamp("2026-01-01"))  # score_batch passes the timeseries column too
    vectors = loaded(ckpt, "item").predict(None, df)
    assert vectors.shape == (len(products), c.D) and vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    batch = encode_rows(df.assign(user_id=None, region=None), result.vocabs)
    with torch.no_grad():
        expected = result.item_tower(batch["product_id"], batch["item_features"]).numpy()
    np.testing.assert_allclose(vectors, expected, atol=1e-6)


def test_user_tower_matches_training_encoding(checkpoint):
    ckpt, result, rows = checkpoint
    sample = rows.head(50)[["user_id", "region"]]
    vectors = loaded(ckpt, "user").predict(None, sample)
    batch = encode_rows(sample.assign(product_id=None, category=None), result.vocabs)
    with torch.no_grad():
        expected = result.user_tower(batch["user_id"], batch["user_features"]).numpy()
    assert vectors.shape == (50, c.D)
    np.testing.assert_allclose(vectors, expected, atol=1e-6)


def test_a_user_without_an_id_column_is_a_guest(checkpoint):
    ckpt, _, _ = checkpoint
    model = loaded(ckpt, "user")
    without_id = model.predict(None, pd.DataFrame({"region": ["west"]}))
    guest = model.predict(None, pd.DataFrame({"user_id": [c.GUEST], "region": ["west"]}))
    np.testing.assert_allclose(without_id, guest, atol=1e-6)


def test_unknown_tower_is_rejected(checkpoint):
    with pytest.raises(ValueError):
        TowerModel(checkpoint[0], "ranker")
