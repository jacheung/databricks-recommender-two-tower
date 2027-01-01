from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from lib import als
from lib import contracts as c
from lib import evaluation as ev

CUT = datetime(2025, 6, 16, tzinfo=UTC)


def orders(*rows):
    """(user_id, basket, days from the cutoff) -> an orders frame."""
    return pd.DataFrame(
        [(u, list(basket), CUT + timedelta(days=d)) for u, basket, d in rows],
        columns=["user_id", "basket", "order_time"],
    )


def products(*pids, launched=date(2025, 1, 1)):
    return pd.DataFrame({"product_id": list(pids), "launch_date": launched})


def test_rating_is_the_share_of_a_users_orders_containing_the_item():
    o = orders(("u", ["a", "b"], -3), ("u", ["a"], -2), ("u", ["a", "c"], -1), ("v", ["b"], -1))
    r = als.implicit_ratings(o, c.CUTOFF).set_index(["user_id", "product_id"])["rating"]
    # the starter's proportion_of_orders: item count over the user's total item count
    assert r.to_dict() == {
        ("u", "a"): pytest.approx(3 / 5),
        ("u", "b"): pytest.approx(1 / 5),
        ("u", "c"): pytest.approx(1 / 5),
        ("v", "b"): 1.0,
    }


def test_ratings_use_signed_in_orders_before_the_cutoff_only():
    o = orders(("u", ["a"], -1), (None, ["b"], -1), ("u", ["c"], 0), ("u", ["d"], 3))
    r = als.implicit_ratings(o, c.CUTOFF)
    assert r[["user_id", "product_id"]].values.tolist() == [["u", "a"]]


# two planted taste groups with disjoint items; each user bought a subset of their group's items
GROUP_A, GROUP_B = ["a1", "a2", "a3", "a4"], ["b1", "b2", "b3", "b4"]
PLANTED = orders(
    *[(f"ua{i}", [GROUP_A[i], GROUP_A[(i + 1) % 4]], -d) for i in range(4) for d in (1, 2)],
    *[(f"ub{i}", [GROUP_B[i], GROUP_B[(i + 1) % 4]], -d) for i in range(4) for d in (1, 2)],
)
CATALOG = products(*GROUP_A, *GROUP_B, "new")


@pytest.fixture(scope="module")
def model():
    return als.ALS(PLANTED, CATALOG, c.CUTOFF, rank=2, seed=0)


def test_a_user_is_recommended_their_groups_items_first(model):
    # ua0 bought a1, a2; the unbought group items a3, a4 outrank every b item
    top = model.top_k("ua0", date(2025, 6, 17), ("a1", "a2"), k=2)
    assert sorted(top) == ["a3", "a4"]
    assert set(model.top_k("ub2", date(2025, 6, 17), (), k=4)) == set(GROUP_B)


def test_top_k_skips_cart_and_unlaunched_items_and_stops_at_k(model):
    assert len(model.top_k("ua0", date(2025, 6, 17), (), k=3)) == 3
    assert "a1" not in model.top_k("ua0", date(2025, 6, 17), ("a1",), k=8)
    late = als.ALS(PLANTED, products(*GROUP_A, *GROUP_B, launched=date(2025, 6, 20)), c.CUTOFF, rank=2, seed=0)
    assert late.top_k("ua0", date(2025, 6, 17), (), k=8) == []


def test_guests_unknown_users_and_unseen_items_get_no_score(model):
    assert model.top_k(None, date(2025, 6, 17), (), k=10) == []
    assert model.top_k("never-ordered", date(2025, 6, 17), (), k=10) == []
    assert "new" not in model.top_k("ua0", date(2025, 6, 17), (), k=10)  # no orders before the cutoff


def test_training_is_deterministic_for_a_seed():
    one, two = (als.ALS(PLANTED, CATALOG, c.CUTOFF, rank=2, seed=7) for _ in range(2))
    assert one.top_k("ua1", date(2025, 6, 17), (), k=8) == two.top_k("ua1", date(2025, 6, 17), (), k=8)


def test_als_on_the_tiny_fixture_beats_chance_for_signed_in_users(tiny):
    events, products_, orders_ = (tiny[t].to_pandas() for t in ("session_events", "products", "orders"))
    test = ev.test_events(events, products_, orders_, c.CUTOFF)
    model = als.ALS(orders_, products_, c.CUTOFF)
    results = ev.evaluate(
        test[~test["guests"]], lambda row: model.top_k(row.user_id, row.event_time.date(), row.cart, k=c.TOP_K)
    )
    assert results["all"]["hit_at_k"] > c.TOP_K / len(products_)
    assert results["cold_start_items"]["hits"] == 0


def test_validation_split_has_no_events_or_orders_from_the_test_window():
    # the tuning split must never see the test window: events and orders from CUTOFF on are dropped
    events = pd.DataFrame(
        {
            "event_time": [CUT - timedelta(days=20), CUT - timedelta(days=3), CUT, CUT + timedelta(days=1)],
            "product_id": ["a", "b", "c", "d"],
        }
    )
    o = orders(("u", ["a"], -20), ("u", ["b"], -1), ("u", ["c"], 0), ("u", ["d"], 2))
    val_events, val_orders, val_cutoff = als.validation_split(events, o, c.CUTOFF)
    assert val_cutoff == date(2025, 6, 2)
    assert (val_events["event_time"] < CUT).all() and val_events["product_id"].tolist() == ["a", "b"]
    assert (val_orders["order_time"] < CUT).all() and len(val_orders) == 2
