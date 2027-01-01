from datetime import date

import pandas as pd
import pytest

from lib import contracts as c
from lib.features import TRACER, WINDOWS
from lib.training_set import AS_OF_OFFSET, expected_features, latest_as_of, spine, window_count


@pytest.fixture(scope="module")
def tables(tiny):
    return {name: table.to_pandas() for name, table in tiny.items()}


@pytest.fixture(scope="module")
def rows(tables):
    return spine(tables["session_events"], c.CUTOFF)


def _events(*adds):
    """add_to_cart events from (session_id, user_id, product_id, category, minute)."""
    return pd.DataFrame(
        [
            {
                "event_id": f"{s}-{m:03d}",
                "session_id": s,
                "user_id": u,
                "event_type": c.LABEL_EVENT,
                "product_id": p,
                "category": cat,
                "event_time": pd.Timestamp("2025-06-01", tz="UTC") + pd.Timedelta(minutes=m),
            }
            for s, u, p, cat, m in adds
        ]
    )


def test_one_row_per_add_to_cart_before_the_cutoff(tables, rows):
    events = tables["session_events"]
    adds = events[(events["event_type"] == c.LABEL_EVENT) & (events["event_time"].dt.date < c.CUTOFF)]
    assert sorted(rows["event_id"]) == sorted(adds["event_id"])
    assert rows["event_time"].dt.date.max() < c.CUTOFF


def test_guests_get_the_reserved_id(tables, rows):
    events = tables["session_events"].set_index("event_id")
    guest = events.loc[rows["event_id"], "user_id"].isna().to_numpy()
    assert guest.any() and (rows.loc[guest, "user_id"] == c.GUEST).all()
    assert rows["user_id"].notna().all()


def test_features_are_read_as_of_just_before_the_event(rows):
    assert (rows["as_of"] == rows["event_time"] - AS_OF_OFFSET).all()


# Skew trap: the cart is a request field at serving, built from the items already added; it can't hold the label.


def test_the_cart_never_contains_the_labelled_item(rows):
    assert all(pid not in cart for pid, cart in zip(rows["product_id"], rows["cart_product_ids"], strict=True))
    assert (rows["cart_product_ids"].map(len) > 0).any()


def test_the_cart_is_the_earlier_adds_in_the_session_without_the_label_even_when_re_added():
    events = _events(
        ("s1", "u1", "a", "x", 1),
        ("s1", "u1", "b", "y", 2),
        ("s1", "u1", "a", "x", 3),  # re-adds a: the label, so a is not in its own cart
        ("s1", "u1", "c", "x", 4),
        ("s2", None, "d", "y", 5),  # another session starts empty
    )
    carts = spine(events, date(2025, 6, 16)).set_index("event_id")
    assert carts["cart_product_ids"].to_dict() == {
        "s1-001": [],
        "s1-002": ["a"],
        "s1-003": ["b"],
        "s1-004": ["a", "b"],
        "s2-005": [],
    }
    assert carts["cart_categories"].to_dict() == {
        "s1-001": [],
        "s1-002": ["x"],
        "s1-003": ["y"],
        "s1-004": ["x", "y"],
        "s2-005": [],
    }


# Skew trap: window counts are 0, not null, without history (offline and online), so count > 0 marks history.


def test_counts_are_zero_not_null_without_history(tables, rows):
    (spec,) = WINDOWS
    counts = window_count(rows, tables[spec.table], spec)
    assert counts.notna().all() and counts.dtype.kind == "i"
    no_orders = ~rows["user_id"].isin(tables["orders"]["user_id"])
    assert no_orders.any() and (counts[no_orders] == 0).all()
    assert (counts[rows["user_id"] == c.GUEST] == 0).all()
    assert (counts > 0).any()


def test_window_counts_cover_only_events_before_the_label():
    (spec,) = WINDOWS
    label = pd.Timestamp("2025-06-01 12:00", tz="UTC")
    rows = pd.DataFrame({"user_id": ["u1"], "as_of": [label - AS_OF_OFFSET]})
    orders = pd.DataFrame(
        {
            "order_id": ["day_before", "first_day", "same_day", "at_label", "after", "too_old"],
            "user_id": ["u1"] * 6,
            "order_time": [
                label - pd.Timedelta(days=1),
                pd.Timestamp("2025-03-03", tz="UTC"),  # the window is [2025-03-03, 2025-06-01)
                label - pd.Timedelta(hours=1),  # the 1-day slide ends the window at midnight before the label
                label,
                label + AS_OF_OFFSET,
                pd.Timestamp("2025-03-03", tz="UTC") - AS_OF_OFFSET,
            ],
        }
    )
    assert window_count(rows, orders, spec).tolist() == [2]


# Skew trap: a last value (ColumnSelection) includes a row at the lookup time. Online, the labelled event hasn't
# happened yet, so training must look up just before it.


def test_last_value_features_never_include_the_labelled_event(tables, rows):
    events = tables["session_events"]
    last = latest_as_of(rows, events, entity="session_id", timeseries="event_time", column="event_id")
    assert (last != rows["event_id"]).all()
    at_label = latest_as_of(
        rows.assign(as_of=rows["event_time"]), events, entity="session_id", timeseries="event_time", column="event_id"
    )
    assert (at_label == rows["event_id"]).all()  # the trap, had the lookup used the event time


def test_expected_features_have_a_column_per_feature_and_a_user_attribute_for_signed_in_users(tables, rows):
    expected = expected_features(rows, tables)
    assert list(expected.columns) == [spec.name for spec in (*TRACER, *WINDOWS)]
    signed_in = rows["user_id"] != c.GUEST
    assert expected.loc[signed_in, "region"].notna().all()
    assert expected.loc[~signed_in, "region"].isna().all()
    assert expected["category"].notna().all()
