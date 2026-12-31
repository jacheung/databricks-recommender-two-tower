"""ML smoke tests on the committed tiny fixture (see AGENTS.md)."""

import math

import pytest
import torch

from lib.contracts import GUEST, TOP_K, UNK, D
from lib.towers import Tower, encode, in_batch_softmax_loss, log_q, make_vocab, top_k


@pytest.fixture(scope="module")
def pairs(tiny):
    """(user_id or None, product_id) per add_to_cart in the tiny fixture."""
    events = tiny["session_events"].to_pylist()
    return [(e["user_id"], e["product_id"]) for e in events if e["event_type"] == "add_to_cart"]


@pytest.fixture(scope="module")
def vocabs(tiny):
    users = make_vocab([u["user_id"] for u in tiny["users"].to_pylist()] + ["planted"], reserved=(UNK, GUEST))
    items = make_vocab([p["product_id"] for p in tiny["products"].to_pylist()], reserved=(UNK,))
    return users, items


def test_vocab_reserves_unk_and_guest():
    vocab = make_vocab(["b", "a", "a"], reserved=(UNK, GUEST))
    assert vocab == {UNK: 0, GUEST: 1, "a": 2, "b": 3}
    assert encode(vocab, ["a", None, "unseen"]).tolist() == [2, 1, 0]
    assert encode(make_vocab(["a"], reserved=(UNK,)), [None]).tolist() == [0]  # no guest slot: unknown


@pytest.mark.parametrize("n_features", [0, 5])
def test_tower_output_is_batch_by_d_and_unit_norm(n_features):
    torch.manual_seed(0)
    tower = Tower(n_ids=50, n_features=n_features)
    features = torch.randn(32, n_features) if n_features else None
    for mode in (tower.train, tower.eval):
        mode()
        out = tower(torch.randint(0, 50, (32,)), features)
        assert out.shape == (32, D)
        assert torch.allclose(out.norm(dim=-1), torch.ones(32), atol=1e-5)


def test_item_id_dropout_maps_ids_to_unk_only_in_training():
    torch.manual_seed(0)
    tower = Tower(n_ids=50, id_dropout=1.0)
    ids = torch.arange(1, 11)
    tower.train()
    assert torch.allclose(tower(ids), tower(torch.zeros(10, dtype=torch.long)))  # index 0 is <unk>
    tower.eval()
    assert not torch.allclose(tower(ids)[0], tower(ids)[1])


def test_log_q_correction_is_subtracted_per_candidate():
    # All vectors equal, so every similarity ties and only the correction separates candidates: row i's loss is
    # log q_i + log sum_j 1/q_j. A popular candidate's logit drops, so as a negative it is pushed down less.
    vec = torch.nn.functional.normalize(torch.ones(4, D), dim=-1)
    q = torch.tensor([0.1, 0.2, 0.3, 0.4])
    expected = (q.log() + (1 / q).sum().log()).mean()
    loss = in_batch_softmax_loss(vec, vec, q.log())
    assert torch.allclose(loss, expected)
    assert not torch.allclose(loss, torch.tensor(4.0).log())  # what the loss is without the correction


def test_log_q_is_log_label_frequency():
    assert torch.allclose(log_q(torch.tensor([1.0, 3.0, 0.0])), torch.tensor([math.log(0.25), math.log(0.75), -1e9]))


def test_loss_drops_when_overfitting_one_batch(pairs, vocabs):
    torch.manual_seed(0)
    users, items = vocabs
    batch = pairs[:64]
    u_ids = encode(users, [u for u, _ in batch])
    i_ids = encode(items, [p for _, p in batch])
    q = torch.zeros(len(batch))
    user_tower, item_tower = Tower(len(users)), Tower(len(items))
    opt = torch.optim.Adam([*user_tower.parameters(), *item_tower.parameters()], lr=1e-2)
    losses = []
    for _ in range(11):
        loss = in_batch_softmax_loss(user_tower(u_ids), item_tower(i_ids), q)
        losses.append(loss.item())
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert losses[10] < losses[0]


def test_planted_user_retrieves_its_own_item(pairs, vocabs):
    torch.manual_seed(0)
    users, items = vocabs
    planted_item = pairs[0][1]
    data = pairs + [("planted", planted_item)] * 30
    u_all = encode(users, [u for u, _ in data])
    i_all = encode(items, [p for _, p in data])
    counts = torch.bincount(i_all, minlength=len(items)).float()
    user_tower, item_tower = Tower(len(users)), Tower(len(items))
    opt = torch.optim.Adam([*user_tower.parameters(), *item_tower.parameters()], lr=1e-2)
    for _ in range(150):
        idx = torch.randint(0, len(data), (256,))
        loss = in_batch_softmax_loss(user_tower(u_all[idx]), item_tower(i_all[idx]), log_q(counts)[i_all[idx]])
        opt.zero_grad()
        loss.backward()
        opt.step()
    user_tower.eval()
    item_tower.eval()
    with torch.no_grad():
        index = item_tower(torch.arange(len(items)))
        hits = top_k(user_tower(encode(users, ["planted"])), index, k=TOP_K)
    assert items[planted_item] in hits[0].tolist()
