"""Train both towers from the training-set table (03_train_towers).

Tracer bullet: each tower reads its ID plus one categorical feature from `lib.features.TRACER`, one-hot encoded.
Guests are already `<guest>` in the table; ids and feature values not seen in training map to `<unk>` (index 0).
"""

from typing import NamedTuple

import pandas as pd
import torch
import torch.nn.functional as F

from lib.contracts import GUEST, ITEM_ID_DROPOUT, UNK, Inputs
from lib.features import TRACER
from lib.towers import Tower, encode, in_batch_softmax_loss, log_q, make_vocab

TowerInputs = Inputs(
    user=tuple(s.name for s in TRACER if s.tower == "user"),
    item=tuple(s.name for s in TRACER if s.tower == "item"),
)


def fit_vocabs(rows: pd.DataFrame) -> dict[str, dict]:
    """One vocab per id and feature column, from the training rows."""
    vocabs = {
        "user_id": make_vocab(rows["user_id"].dropna(), reserved=(UNK, GUEST)),
        "product_id": make_vocab(rows["product_id"].dropna(), reserved=(UNK,)),
    }
    for name in (*TowerInputs.user, *TowerInputs.item):
        vocabs[name] = make_vocab(rows[name].dropna(), reserved=(UNK,))
    return vocabs


def _one_hot(vocabs, rows, names):
    parts = [F.one_hot(encode(vocabs[n], rows[n].where(rows[n].notna(), None)), len(vocabs[n])) for n in names]
    return torch.cat(parts, dim=1).float()


def encode_rows(rows: pd.DataFrame, vocabs: dict[str, dict]) -> dict[str, torch.Tensor]:
    return {
        "user_id": encode(vocabs["user_id"], rows["user_id"]),
        "product_id": encode(vocabs["product_id"], rows["product_id"]),
        "user_features": _one_hot(vocabs, rows, TowerInputs.user),
        "item_features": _one_hot(vocabs, rows, TowerInputs.item),
    }


class FitResult(NamedTuple):
    user_tower: Tower
    item_tower: Tower
    vocabs: dict[str, dict]
    epoch_losses: list[float]


def fit(rows: pd.DataFrame, epochs=5, batch_size=1024, lr=1e-3, seed=0, device="cpu", on_epoch=None) -> FitResult:
    """Adam over shuffled batches, in-batch softmax with logQ; `on_epoch(epoch, mean_loss)` after each epoch."""
    torch.manual_seed(seed)
    vocabs = fit_vocabs(rows)
    data = {k: v.to(device) for k, v in encode_rows(rows, vocabs).items()}
    item_log_q = log_q(torch.bincount(data["product_id"], minlength=len(vocabs["product_id"])).float())
    user_tower = Tower(len(vocabs["user_id"]), n_features=data["user_features"].shape[1]).to(device)
    item_tower = Tower(
        len(vocabs["product_id"]), n_features=data["item_features"].shape[1], id_dropout=ITEM_ID_DROPOUT
    ).to(device)
    opt = torch.optim.Adam([*user_tower.parameters(), *item_tower.parameters()], lr=lr)
    losses = []
    for epoch in range(epochs):
        user_tower.train()
        item_tower.train()
        total, n = 0.0, 0
        for idx in torch.randperm(len(rows), device=device).split(batch_size):
            items = data["product_id"][idx]
            loss = in_batch_softmax_loss(
                user_tower(data["user_id"][idx], data["user_features"][idx]),
                item_tower(items, data["item_features"][idx]),
                item_log_q[items],
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            n += len(idx)
        losses.append(total / n)
        if on_epoch:
            on_epoch(epoch, losses[-1])
    user_tower.eval()
    item_tower.eval()
    return FitResult(user_tower.cpu(), item_tower.cpu(), vocabs, losses)
