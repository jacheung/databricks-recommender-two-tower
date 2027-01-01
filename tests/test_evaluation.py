from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from lib import contracts as c
from lib import evaluation as ev

CUT = datetime(2025, 6, 16, tzinfo=UTC)


def at(days, minutes=0):
    return CUT + timedelta(days=days, minutes=minutes)


PRODUCTS = pd.DataFrame(
    [
        ("toy-a", "Toys", date(2025, 1, 1)),
        ("toy-b", "Toys", date(2025, 1, 1)),
        ("book-a", "Books", date(2025, 1, 1)),
        ("book-new", "Books", date(2025, 6, 20)),  # launched during the test window, never seen before the cutoff
    ],
    columns=["product_id", "category", "launch_date"],
)


def event(eid, session, user, kind, product, t):
    return {
        "event_id": eid,
        "session_id": session,
        "user_id": user,
        "event_type": kind,
        "product_id": product,
        "event_time": t,
    }


EVENTS = pd.DataFrame(
    [
        # train: toy-a added twice, toy-b once, book-a clicked only
        event("s1-1", "s1", "heavy", "add_to_cart", "toy-a", at(-30)),
        event("s1-2", "s1", "heavy", "add_to_cart", "toy-b", at(-30, 1)),
        event("s2-1", "s2", None, "add_to_cart", "toy-a", at(-20)),
        event("s2-2", "s2", None, "click", "book-a", at(-20, 1)),
        # test: a signed-in sparse user adds toy-b, then book-a (cross-category), then toy-a (same and cross)
        event("t1-1", "t1", "sparse", "click", "toy-b", at(1)),
        event("t1-2", "t1", "sparse", "add_to_cart", "toy-b", at(1, 1)),
        event("t1-3", "t1", "sparse", "add_to_cart", "book-a", at(1, 2)),
        event("t1-4", "t1", "sparse", "add_to_cart", "toy-a", at(1, 3)),
        # test: a guest adds the new book, then another toy in a second session (cart does not carry over)
        event("t2-1", "t2", None, "add_to_cart", "book-new", at(5)),
        event("t3-1", "t3", None, "add_to_cart", "toy-b", at(6)),
        # test: the heavy user adds a same-category item
        event("t4-1", "t4", "heavy", "add_to_cart", "toy-a", at(2)),
        event("t4-2", "t4", "heavy", "add_to_cart", "toy-b", at(2, 1)),
    ]
)
ORDERS = pd.DataFrame(
    [
        ("heavy", at(-40)),
        ("heavy", at(-30)),
        ("heavy", at(-10)),
        ("sparse", at(-10)),
        ("sparse", at(3)),  # after the cutoff: doesn't count
        ("sparse", at(4)),
    ],
    columns=["user_id", "order_time"],
)


@pytest.fixture
def test():
    return ev.test_events(EVENTS, PRODUCTS, ORDERS, c.CUTOFF).set_index("event_id")


def test_test_events_are_add_to_carts_from_the_cutoff(test):
    assert sorted(test.index) == ["t1-2", "t1-3", "t1-4", "t2-1", "t3-1", "t4-1", "t4-2"]
    assert test["all"].all()


def test_cart_is_the_items_added_earlier_in_the_same_session(test):
    assert test.loc["t1-2", "cart"] == ()
    assert test.loc["t1-3", "cart"] == ("toy-b",)
    assert test.loc["t1-4", "cart"] == ("toy-b", "book-a")
    assert test.loc["t3-1", "cart"] == ()  # the earlier guest session's book is not in this session's cart


def test_cart_ignores_clicks_and_follows_event_time_not_row_order():
    shuffled = EVENTS.sample(frac=1, random_state=0)
    test = ev.test_events(shuffled, PRODUCTS, ORDERS, c.CUTOFF).set_index("event_id")
    assert test.loc["t1-4", "cart"] == ("toy-b", "book-a")
    assert test.loc["t1-2", "cart"] == ()  # the click on toy-b just before is not a cart item


def test_cart_follows_event_time_when_event_ids_sort_the_other_way():
    # ids sort opposite to time; the same-timestamp pair is ordered by event_id
    events = pd.DataFrame(
        [
            event("r-9", "r", "sparse", "add_to_cart", "toy-a", at(1)),
            event("r-5", "r", "sparse", "add_to_cart", "toy-b", at(1, 1)),
            event("r-1", "r", "sparse", "add_to_cart", "book-a", at(1, 2)),
            event("r-2", "r", "sparse", "add_to_cart", "toy-a", at(1, 3)),
            event("r-0", "r", "sparse", "add_to_cart", "book-new", at(1, 3)),
        ]
    )
    test = ev.test_events(events, PRODUCTS, ORDERS, c.CUTOFF).set_index("event_id")
    assert test.loc["r-1", "cart"] == ("toy-a", "toy-b")
    assert test.loc["r-0", "cart"] == ("toy-a", "toy-b", "book-a")
    assert test.loc["r-2", "cart"] == ("toy-a", "toy-b", "book-a", "book-new")


def test_cold_start_items_have_no_events_of_any_type_before_the_cutoff(test):
    assert test["cold_start_items"][lambda s: s].index.tolist() == ["t2-1"]  # book-a was only clicked, still seen


def test_sparse_users_are_signed_in_with_at_most_two_orders_before_the_cutoff(test):
    assert sorted(test["sparse_users"][lambda s: s].index) == ["t1-2", "t1-3", "t1-4"]  # heavy has 3, guests none


def test_sparse_users_boundary_is_two_orders_inclusive():
    two = pd.DataFrame([("sparse", at(-20))], columns=["user_id", "order_time"])
    test = ev.test_events(EVENTS, PRODUCTS, pd.concat([ORDERS, two]), c.CUTOFF).set_index("event_id")
    assert test.loc["t1-2", "sparse_users"]  # exactly 2 orders before the cutoff
    three = pd.concat([ORDERS, two, two])
    test = ev.test_events(EVENTS, PRODUCTS, three, c.CUTOFF).set_index("event_id")
    assert not test.loc["t1-2", "sparse_users"]  # 3 orders


def test_signed_in_users_without_orders_are_sparse():
    events = EVENTS.assign(user_id=EVENTS["user_id"].replace("sparse", "newbie"))
    test = ev.test_events(events, PRODUCTS, ORDERS, c.CUTOFF).set_index("event_id")
    assert test.loc["t1-2", "sparse_users"]


def test_guests_have_no_user_id(test):
    assert sorted(test["guests"][lambda s: s].index) == ["t2-1", "t3-1"]


def test_cart_non_empty(test):
    assert sorted(test["cart_non_empty"][lambda s: s].index) == ["t1-3", "t1-4", "t4-2"]


def test_cross_category_cart_needs_a_cart_item_of_another_category(test):
    # t1-4 (toy after toy + book) counts; t4-2 (toy after toy) doesn't
    assert sorted(test["cross_category_cart"][lambda s: s].index) == ["t1-3", "t1-4"]


def test_popularity_ranks_by_add_to_carts_before_the_cutoff_then_product_id():
    assert ev.popularity_ranking(EVENTS, PRODUCTS, c.CUTOFF) == ["toy-a", "toy-b", "book-a", "book-new"]


def test_popular_top_k_skips_unlaunched_and_cart_items():
    model = ev.Popularity(EVENTS, PRODUCTS, c.CUTOFF)
    assert model.top_k(date(2025, 6, 17), (), k=10) == ["toy-a", "toy-b", "book-a"]
    assert model.top_k(date(2025, 6, 21), ("toy-a",), k=2) == ["toy-b", "book-a"]
    assert model.top_k(date(2025, 6, 21), ("toy-a",), k=10) == ["toy-b", "book-a", "book-new"]


def test_hit_at_k_per_slice(test):
    model = ev.Popularity(EVENTS, PRODUCTS, c.CUTOFF)
    results = ev.evaluate(test.reset_index(), lambda row: model.top_k(row.event_time.date(), row.cart, k=1))
    assert list(results) == list(c.SLICES)
    # top 1 is toy-a, or toy-b when toy-a is in the cart: hits are t1-4, t4-1 and t4-2
    assert results["all"] == {"events": 7, "hits": 3, "hit_at_k": pytest.approx(3 / 7)}
    assert results["guests"] == {"events": 2, "hits": 0, "hit_at_k": 0.0}
    assert results["cart_non_empty"]["hits"] == 2  # t1-4, t4-2


def test_slices_on_the_tiny_fixture(tiny):
    events, products, orders = (tiny[t].to_pandas() for t in ("session_events", "products", "orders"))
    test = ev.test_events(events, products, orders, c.CUTOFF)
    adds = events[events["event_type"] == c.LABEL_EVENT]
    assert len(test) == (adds["event_time"].dt.date >= c.CUTOFF).sum() > 0
    assert test["guests"].sum() == test["user_id"].isna().sum() > 0
    assert 0 < test["sparse_users"].sum() < (~test["guests"]).sum()
    assert 0 < test["cross_category_cart"].sum() <= test["cart_non_empty"].sum() < len(test)
    assert (test["cart"].map(len) > 0).sum() == test["cart_non_empty"].sum()
    assert not (test["cold_start_items"] & ~test["product_id"].isin(products["product_id"])).any()
    seen = set(events.loc[events["event_time"].dt.date < c.CUTOFF, "product_id"].dropna())
    assert test["cold_start_items"].equals(~test["product_id"].isin(seen))


def test_popularity_on_the_tiny_fixture_beats_chance(tiny):
    events, products, orders = (tiny[t].to_pandas() for t in ("session_events", "products", "orders"))
    test = ev.test_events(events, products, orders, c.CUTOFF)
    model = ev.Popularity(events, products, c.CUTOFF)
    results = ev.evaluate(test, lambda row: model.top_k(row.event_time.date(), row.cart, k=c.TOP_K))
    assert results["all"]["hit_at_k"] > c.TOP_K / len(products)
