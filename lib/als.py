"""The ALS baseline, ported from recommender-system-starter (02_collaborative_filter).

Same model as the starter: implicit-feedback ALS (Hu, Koren & Volinsky 2008, as in Spark's `ALS(implicitPrefs=True)`)
on signed-in users' orders, rated by the share of the user's ordered items that are this item. regParam is scaled by
each row's rating count. The starter tuned rank and maxIter with Optuna; here the hyperparameters are constructor
arguments, chosen on a validation split before the cutoff (`validation_split`, `06_evaluate`). Written in numpy so it
runs in the same pandas harness as every other row and is unit-tested locally.

ALS has no factor for a guest, a user without orders before the cutoff, or an item nobody ordered before it, so
`top_k` returns nothing for those users and never ranks those items.
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd

VALIDATION_DAYS = 14  # the tuning window sits right before the test window, the same length
CHUNK = 4096  # ratings per accumulation step, so rank 64 never holds nnz x rank x rank floats at once


def implicit_ratings(orders: pd.DataFrame, cutoff: date) -> pd.DataFrame:
    """(user_id, product_id, rating): the starter's proportion_of_orders, from signed-in orders before the cutoff."""
    train = orders[orders["user_id"].notna() & (orders["order_time"].dt.date < cutoff)]
    items = train[["user_id", "basket"]].explode("basket").rename(columns={"basket": "product_id"})
    counts = items.groupby(["user_id", "product_id"]).size().rename("n").reset_index()
    counts["rating"] = counts["n"] / counts.groupby("user_id")["n"].transform("sum")
    return counts[["user_id", "product_id", "rating"]]


def validation_split(
    events: pd.DataFrame, orders: pd.DataFrame, cutoff: date
) -> tuple[pd.DataFrame, pd.DataFrame, date]:
    """For tuning: events and orders before the cutoff, and the validation cutoff 14 days earlier.

    Drop everything from the cutoff on first, so the test window never reaches selection. Then train ALS with
    cutoff=val_cutoff and score test_events(events, products, orders, val_cutoff).
    """
    before = events["event_time"].dt.date < cutoff
    val_orders = orders[orders["order_time"].dt.date < cutoff]
    return events[before], val_orders, cutoff - timedelta(days=VALIDATION_DAYS)


def _init(n: int, rank: int, rng: np.random.Generator) -> np.ndarray:
    """Spark's init: |gaussian| rows scaled to unit norm."""
    x = np.abs(rng.standard_normal((n, rank)))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _solve(rows: np.ndarray, cols: np.ndarray, conf: np.ndarray, other: np.ndarray, n: int, reg: float) -> np.ndarray:
    """One half-step: x_r = (YᵀY + Σ (c-1) y yᵀ + reg·n_r·I)⁻¹ Σ c y over each row's rated columns."""
    rank = other.shape[1]
    y = other[cols]
    a = np.broadcast_to(other.T @ other, (n, rank, rank)).copy()
    for start in range(0, len(rows), CHUNK):
        sl = slice(start, start + CHUNK)
        yc = y[sl]
        np.add.at(a, rows[sl], (conf[sl] - 1)[:, None, None] * yc[:, :, None] * yc[:, None, :])
    a += reg * np.bincount(rows, minlength=n)[:, None, None] * np.eye(rank)
    b = np.zeros((n, rank))
    np.add.at(b, rows, conf[:, None] * y)
    return np.linalg.solve(a, b[:, :, None])[:, :, 0]


class ALS:
    """Implicit ALS on orders before the cutoff; recommends a user's top-scored launched items not in the cart."""

    def __init__(
        self,
        orders: pd.DataFrame,
        products: pd.DataFrame,
        cutoff: date,
        rank: int = 10,
        max_iter: int = 10,
        reg: float = 0.1,
        alpha: float = 1.0,
        seed: int = 0,
    ):
        ratings = implicit_ratings(orders, cutoff)
        users, u = np.unique(ratings["user_id"].to_numpy(), return_inverse=True)
        items, i = np.unique(ratings["product_id"].to_numpy(), return_inverse=True)
        conf = 1 + alpha * ratings["rating"].to_numpy()
        rng = np.random.default_rng(seed)
        self.user_factors, self.item_factors = _init(len(users), rank, rng), _init(len(items), rank, rng)
        for _ in range(max_iter):
            self.user_factors = _solve(u, i, conf, self.item_factors, len(users), reg)
            self.item_factors = _solve(i, u, conf, self.user_factors, len(items), reg)
        self.user_index = {user: n for n, user in enumerate(users)}
        self.items = items
        launch = products.set_index("product_id")["launch_date"]
        self.launch = launch.reindex(items).to_numpy()
        self._rankings: dict[str, np.ndarray] = {}

    def top_k(self, user_id: str | None, day: date, cart: tuple[str, ...], k: int) -> list[str]:
        if user_id not in self.user_index:
            return []
        if user_id not in self._rankings:
            scores = self.item_factors @ self.user_factors[self.user_index[user_id]]
            self._rankings[user_id] = np.lexsort((self.items, -scores))  # ties by product_id
        top = []
        for n in self._rankings[user_id]:
            pid = self.items[n]
            if self.launch[n] <= day and pid not in cart:
                top.append(str(pid))
                if len(top) == k:
                    break
        return top
