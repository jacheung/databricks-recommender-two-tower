"""Minimal two-tower model: [ID emb ‖ features] → 2-layer MLP → L2-norm, in-batch softmax with logQ correction."""

import torch
import torch.nn.functional as F
from torch import nn

from lib.contracts import GUEST, TEMPERATURE, TOP_K, UNK, D


def make_vocab(ids, reserved):
    """Reserved tokens first (UNK at 0), then the distinct ids sorted, so indices don't depend on input order."""
    return {token: i for i, token in enumerate([*reserved, *sorted(set(ids) - set(reserved))])}


def encode(vocab, ids):
    """Missing ids (guests) map to GUEST if the vocab has it, unseen ids to UNK."""
    unk = vocab[UNK]
    missing = vocab.get(GUEST, unk)
    return torch.tensor([missing if i is None else vocab.get(i, unk) for i in ids], dtype=torch.long)


class Tower(nn.Module):
    def __init__(self, n_ids, n_features=0, hidden=128, dim=D, id_dropout=0.0):
        super().__init__()
        self.id_dropout = id_dropout
        self.embedding = nn.Embedding(n_ids, dim)
        self.mlp = nn.Sequential(nn.Linear(dim + n_features, hidden), nn.ReLU(), nn.Linear(hidden, dim))

    def forward(self, ids, features=None):
        if self.training and self.id_dropout:
            ids = ids.masked_fill(torch.rand(ids.shape, device=ids.device) < self.id_dropout, 0)  # 0 is UNK
        x = self.embedding(ids)
        if features is not None:
            x = torch.cat([x, features], dim=-1)
        return F.normalize(self.mlp(x), dim=-1)


def log_q(counts):
    """Log share of training labels per item. Items never labelled get a large negative (they are never in-batch)."""
    q = counts / counts.sum()
    return torch.where(q > 0, q.log(), torch.full_like(q, -1e9))


def in_batch_softmax_loss(user, item, item_log_q, temperature=TEMPERATURE):
    """Row i's positive is item i; the other items in the batch are its negatives. Subtracting log q per candidate
    stops popular items, which appear as negatives more often, from being over-penalized."""
    logits = user @ item.T / temperature - item_log_q
    return F.cross_entropy(logits, torch.arange(len(user), device=user.device))


def top_k(user, items, k=TOP_K):
    """Indices of the k items with the highest dot product per user (vectors are unit norm, so cosine)."""
    return (user @ items.T).topk(k, dim=-1).indices
