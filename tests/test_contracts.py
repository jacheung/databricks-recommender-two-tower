from datetime import date

import pytest

from lib import contracts as c


def test_model_constants_match_the_plan():
    assert c.D == 64
    assert c.TEMPERATURE == 0.05
    assert c.ITEM_ID_DROPOUT == 0.1
    assert c.TOP_K == 10
    assert c.LABEL_EVENT == "add_to_cart"
    assert c.CUTOFF == date(2025, 6, 16)


def test_reserved_ids_are_distinct_and_cannot_be_real_ids():
    reserved = [c.UNK, c.GUEST, c.OTHER]
    assert len(set(reserved)) == 3
    assert all(r.startswith("<") and r.endswith(">") for r in reserved)


def test_slices_cover_the_signal_budget():
    assert list(c.SLICES) == [
        "all",
        "cold_start_items",
        "sparse_users",
        "guests",
        "cart_non_empty",
        "cross_category_cart",
    ]
    assert c.SPARSE_USER_MAX_ORDERS == 2


def test_each_row_adds_one_input_group_to_the_row_above():
    assert c.ROWS == ("ids_only", "item_features", "user_features", "cart", "session")
    assert c.inputs("ids_only") == c.Inputs(user=("user_id",), item=("product_id",))
    for above, row in zip(c.ROWS, c.ROWS[1:], strict=False):
        prev, cur = c.inputs(above), c.inputs(row)
        added = (cur.user[len(prev.user) :], cur.item[len(prev.item) :])
        assert cur.user[: len(prev.user)] == prev.user and cur.item[: len(prev.item)] == prev.item
        assert added == (c.ADDED[row].user, c.ADDED[row].item) and any(added)


def test_input_names_per_row_are_pinned():
    # Later slices build features to these names; renaming one is a contract change (AGENTS.md).
    assert c.ADDED == {
        "ids_only": c.Inputs(user=("user_id",), item=("product_id",)),
        "item_features": c.Inputs(item=("category", "brand", "log_price", "days_since_launch")),
        "user_features": c.Inputs(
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
        "cart": c.Inputs(user=("cart_product_ids", "cart_categories")),
        "session": c.Inputs(user=("session_category_counts",)),
    }


def test_row_inputs_are_in_the_right_tower():
    assert c.ADDED["item_features"].user == () and "category" in c.ADDED["item_features"].item
    assert c.ADDED["user_features"].item == () and "tenure_days" in c.ADDED["user_features"].user
    assert c.ADDED["cart"].item == () and "cart_product_ids" in c.ADDED["cart"].user


def test_no_input_appears_twice():
    full = c.inputs(c.ROWS[-1])
    assert len(set(full.user + full.item)) == len(full.user) + len(full.item)


def test_stage_2_rows_exclude_session_features():
    assert c.STAGE_ROWS[2] == c.ROWS[:4]
    assert c.STAGE_ROWS[3] == c.ROWS


def test_unknown_row_fails():
    with pytest.raises(KeyError):
        c.inputs("everything")
