"""Shared interfaces every slice builds on (PLAN.md, Model). Changing anything here is a human decision."""

from typing import NamedTuple

from lib.data.catalog import CUTOFF  # noqa: F401 - re-exported; 2025-06-16: train before it, test on the 14 days from it

D = 64  # tower output dim
TEMPERATURE = 0.05  # in-batch softmax
ITEM_ID_DROPOUT = 0.1  # share of item ids replaced by UNK in training, so the item tower leans on features
TOP_K = 10  # Hit@10

UNK = "<unk>"  # unseen ids (and dropped-out item ids)
GUEST = "<guest>"  # every request without a user_id; its embedding is trained on anonymous sessions
OTHER = "<other>"  # categorical values outside a feature's top-K vocab (e.g. brand)

LABEL_EVENT = "add_to_cart"  # not purchase: the simulator purchases the whole cart, which is an input
TRAINING_SET = "training_set"  # 02's output table, in the job's catalog.schema (two_tower on fevm-jon)

# 04's outputs, which 05 and 06 build on. Tables, index and models live in the job's catalog.schema.
ITEM_TOWER = "item_tower"  # UC model
USER_TOWER = "user_tower"  # UC model
ITEM_EMBEDDINGS = "item_embeddings"  # one D-dim vector per product, from fe.score_batch on the item tower
ITEM_EMBEDDINGS_INDEX = "item_embeddings_index"  # Delta Sync AI Search index over ITEM_EMBEDDINGS
AI_SEARCH_ENDPOINT = "two-tower-ai-search"  # kept between sessions (PLAN.md, Billable resources)

# Evaluation slices over test add_to_cart events (PLAN.md, Signal budget). 06_evaluate implements them.
SPARSE_USER_MAX_ORDERS = 2
SLICES = {
    "all": "every test add_to_cart",
    "cold_start_items": "the added item has no events before the cutoff",
    "sparse_users": f"signed in, <= {SPARSE_USER_MAX_ORDERS} orders before the cutoff",
    "guests": "user_id is null",
    "cart_non_empty": "an item was already in the session's cart",
    "cross_category_cart": "an item of a different category from the added one was already in the cart",
}


class Inputs(NamedTuple):
    user: tuple[str, ...] = ()
    item: tuple[str, ...] = ()


# Ablation rows in order. Each adds one input group to the row above, so its lift is its contribution given
# everything above it.
ROWS = ("ids_only", "item_features", "user_features", "cart", "session")
ADDED = {
    "ids_only": Inputs(user=("user_id",), item=("product_id",)),
    "item_features": Inputs(item=("category", "brand", "log_price", "days_since_launch")),
    "user_features": Inputs(
        user=(
            "region",
            "age_band",
            "loyalty_tier",
            "tenure_days",
            "category_counts_90d",
            "avg_price_90d",
            "order_count_90d",
        )
    ),
    # cart_product_ids: mean of their ID embeddings, shared with the item tower; request field, excludes the label
    "cart": Inputs(user=("cart_product_ids", "cart_categories")),
    "session": Inputs(user=("session_category_counts",)),  # stage 3
}
STAGE_ROWS = {2: ROWS[:4], 3: ROWS}


def inputs(row: str) -> Inputs:
    """All inputs a row uses: its own group plus every row above it."""
    if row not in ROWS:
        raise KeyError(row)
    groups = [ADDED[r] for r in ROWS[: ROWS.index(row) + 1]]
    return Inputs(user=sum((g.user for g in groups), ()), item=sum((g.item for g in groups), ()))
