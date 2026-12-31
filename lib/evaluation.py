"""The shared evaluation every ablation row uses (PLAN.md, What a hit is; Signal budget).

A test event is each add_to_cart from the cutoff on. Its cart is the items added earlier in the same session; the
candidates are the products launched by that day, minus the cart. Hit@K is the share of test events whose added
item is in the top K. Inputs are pandas frames with the generator's columns.
"""

from collections.abc import Callable
from datetime import date

import pandas as pd

from lib.contracts import LABEL_EVENT, SLICES, SPARSE_USER_MAX_ORDERS


def _before(times: pd.Series, cutoff: date) -> pd.Series:
    return times.dt.date < cutoff


def test_events(events: pd.DataFrame, products: pd.DataFrame, orders: pd.DataFrame, cutoff: date) -> pd.DataFrame:
    """One row per test add_to_cart: its ids, `cart` (tuple, in add order) and one bool column per slice."""
    adds = events[events["event_type"] == LABEL_EVENT].sort_values(["session_id", "event_time", "event_id"])
    adds = adds[~_before(adds["event_time"], cutoff)]
    carts = []
    for _, session in adds.groupby("session_id", sort=False):
        items = session["product_id"].tolist()
        carts += [tuple(dict.fromkeys(items[:i])) for i in range(len(items))]
    test = adds[["event_id", "session_id", "user_id", "product_id", "event_time"]].assign(cart=carts)

    category = products.set_index("product_id")["category"]
    seen = set(events.loc[_before(events["event_time"], cutoff), "product_id"].dropna())
    order_counts = orders.loc[_before(orders["order_time"], cutoff), "user_id"].value_counts()
    added_category = test["product_id"].map(category)

    test["all"] = True
    test["cold_start_items"] = ~test["product_id"].isin(seen)
    test["guests"] = test["user_id"].isna()
    test["sparse_users"] = ~test["guests"] & (test["user_id"].map(order_counts).fillna(0) <= SPARSE_USER_MAX_ORDERS)
    test["cart_non_empty"] = test["cart"].map(len) > 0
    test["cross_category_cart"] = [
        any(category[item] != cat for item in cart) for cart, cat in zip(test["cart"], added_category, strict=True)
    ]
    return test[["event_id", "session_id", "user_id", "product_id", "event_time", "cart", *SLICES]].reset_index(
        drop=True
    )


def popularity_ranking(events: pd.DataFrame, products: pd.DataFrame, cutoff: date) -> list[str]:
    """Every product, by add_to_carts before the cutoff (the training label), ties broken by product_id."""
    train = events[(events["event_type"] == LABEL_EVENT) & _before(events["event_time"], cutoff)]
    counts = train["product_id"].value_counts()
    ranked = products[["product_id"]].assign(n=products["product_id"].map(counts).fillna(0))
    return ranked.sort_values(["n", "product_id"], ascending=[False, True])["product_id"].tolist()


class Popularity:
    """The popularity baseline: the most-added launched products not already in the cart."""

    def __init__(self, events: pd.DataFrame, products: pd.DataFrame, cutoff: date):
        launch = products.set_index("product_id")["launch_date"]
        self.ranking = [(pid, launch[pid]) for pid in popularity_ranking(events, products, cutoff)]

    def top_k(self, day: date, cart: tuple[str, ...], k: int) -> list[str]:
        top = []
        for pid, launched in self.ranking:
            if launched <= day and pid not in cart:
                top.append(pid)
                if len(top) == k:
                    break
        return top


def evaluate(test: pd.DataFrame, recommend: Callable) -> dict[str, dict]:
    """Hit@K per slice. `recommend(row)` gets a test_events row (a namedtuple) and returns its top K product ids."""
    hit = pd.Series([row.product_id in recommend(row) for row in test.itertuples(index=False)], index=test.index)
    results = {}
    for name in SLICES:
        in_slice = test[name]
        events, hits = int(in_slice.sum()), int(hit[in_slice].sum())
        results[name] = {"events": events, "hits": hits, "hit_at_k": hits / events if events else None}
    return results
