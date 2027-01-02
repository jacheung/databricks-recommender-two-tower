"""03_train_towers on the tiny fixture: encoding the training-set table and the epoch loop."""

import pandas as pd
import pytest
import torch

from lib import contracts as c
from lib.training import TowerInputs, encode_rows, fit, fit_vocabs
from lib.training_set import expected_features, spine


@pytest.fixture(scope="module")
def training_set(tiny):
    """What 02_training_set writes, computed the same way from the tiny fixture."""
    tables = {name: table.to_pandas() for name, table in tiny.items()}
    rows = spine(tables["session_events"], c.CUTOFF)
    return pd.concat([rows, expected_features(rows, tables)], axis=1)


def test_tracer_uses_one_feature_per_tower():
    assert TowerInputs.user == ("region",) and TowerInputs.item == ("category",)


def test_vocabs_reserve_guest_for_users_and_unk_for_every_column(training_set):
    vocabs = fit_vocabs(training_set)
    assert vocabs["user_id"][c.UNK] == 0 and c.GUEST in vocabs["user_id"]
    assert c.GUEST not in vocabs["product_id"]
    assert all(v[c.UNK] == 0 for v in vocabs.values())


def test_encoding_one_hots_features_and_maps_missing_values_to_unk(training_set):
    vocabs = fit_vocabs(training_set)
    rows = training_set.head(20).copy()
    rows.loc[rows.index[0], "region"] = None
    batch = encode_rows(rows, vocabs)
    assert batch["user_id"].shape == batch["product_id"].shape == (20,)
    assert batch["user_features"].shape == (20, len(vocabs["region"]))
    assert batch["item_features"].shape == (20, len(vocabs["category"]))
    assert torch.equal(batch["user_features"].sum(dim=1), torch.ones(20))
    assert batch["user_features"][0, 0] == 1  # null region -> <unk>
    guests = (rows["user_id"] == c.GUEST).to_numpy()
    assert (batch["user_id"][torch.from_numpy(guests)] == vocabs["user_id"][c.GUEST]).all()


def test_loss_decreases_across_epochs(training_set):
    result = fit(training_set, epochs=5, batch_size=128, lr=1e-2, seed=0)
    losses = result.epoch_losses
    assert len(losses) == 5
    assert losses[-1] < losses[0]
    user = result.user_tower(torch.zeros(3, dtype=torch.long), torch.zeros(3, len(result.vocabs["region"])))
    assert user.shape == (3, c.D)
