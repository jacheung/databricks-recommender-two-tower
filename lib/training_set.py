"""The training spine and a pandas reference for its point-in-time features (02_training_set).

One row per `add_to_cart` before the cutoff. Features are looked up as of `as_of`, 1 ms before the event (event
times are whole milliseconds), so the labelled event is never part of its own features: online, it hasn't happened
yet. The cart is the items added earlier in the same session, without the labelled item.

`latest_as_of` and `window_count` restate what `fe.create_training_set` computes, so the notebook can check the SDK's
values against them and the tests can pin the skew traps on the tiny fixture.
"""

from datetime import date

import pandas as pd

from lib.contracts import GUEST, LABEL_EVENT
from lib.features import TRACER, WINDOWS, WindowSpec

AS_OF_OFFSET = pd.Timedelta(milliseconds=1)
COLUMNS = [
    "event_id",
    "session_id",
    "user_id",
    "product_id",
    "event_time",
    "as_of",
    "cart_product_ids",
    "cart_categories",
]


def spine(events: pd.DataFrame, cutoff: date) -> pd.DataFrame:
    """One row per add_to_cart before the cutoff, with its cart (lists, in add order) and lookup time."""
    adds = events[(events["event_type"] == LABEL_EVENT) & (events["event_time"].dt.date < cutoff)]
    adds = adds.sort_values(["session_id", "event_time", "event_id"]).reset_index(drop=True)
    carts, categories = [], []
    for _, session in adds.groupby("session_id", sort=False):
        earlier = {}  # product_id -> category, first add first
        for pid, category in zip(session["product_id"], session["category"], strict=True):
            cart = [p for p in earlier if p != pid]
            carts.append(cart)
            categories.append(list(dict.fromkeys(earlier[p] for p in cart)))
            earlier.setdefault(pid, category)
    return adds.assign(
        user_id=adds["user_id"].fillna(GUEST),
        as_of=adds["event_time"] - AS_OF_OFFSET,
        cart_product_ids=carts,
        cart_categories=categories,
    )[COLUMNS]


def _utc(times: pd.Series) -> pd.Series:
    times = pd.to_datetime(times)
    return times.dt.tz_localize("UTC") if times.dt.tz is None else times.dt.tz_convert("UTC")


def latest_as_of(rows: pd.DataFrame, source: pd.DataFrame, entity: str, timeseries: str, column: str) -> pd.Series:
    """ColumnSelection: the entity's latest `column` with `timeseries` <= `as_of` (inclusive), else null."""
    left = rows[[entity]].assign(_t=_utc(rows["as_of"]).astype("datetime64[us, UTC]"), _i=range(len(rows)))
    right = source[[entity, column]].assign(_t=_utc(source[timeseries]).astype("datetime64[us, UTC]"))
    right = right.dropna(subset=[entity, "_t"]).rename(columns={column: "_v"})
    merged = pd.merge_asof(left.sort_values("_t"), right.sort_values("_t"), on="_t", by=entity, direction="backward")
    return pd.Series(merged.sort_values("_i")["_v"].to_numpy(), index=rows.index, name=column)


def window_count(rows: pd.DataFrame, source: pd.DataFrame, spec: WindowSpec) -> pd.Series:
    """Count of `spec.column` per entity over [end - days, end): 0, not null, without history.

    As in the SDK's SlidingWindow, `end` is the last slide boundary at or before `as_of` (epoch-aligned, so UTC
    midnight for a 1-day slide): events earlier on the same day aren't counted until the day is over.
    """
    end = _utc(rows["as_of"]).dt.floor(pd.Timedelta(days=spec.slide_days))
    left = rows[[spec.entity]].assign(_t=end, _i=range(len(rows)))
    right = source[[spec.entity, spec.column]].assign(_s=_utc(source[spec.timeseries])).dropna(subset=[spec.column])
    pairs = left.merge(right, on=spec.entity)
    start = pairs["_t"] - pd.Timedelta(days=spec.days)
    inside = pairs[(pairs["_s"] >= start) & (pairs["_s"] < pairs["_t"])]
    counts = inside.groupby("_i").size().reindex(range(len(rows)), fill_value=0)
    return pd.Series(counts.to_numpy(dtype="int64"), index=rows.index, name=spec.name)


def expected_features(rows: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Every S7 feature per spine row, as create_training_set should return it."""
    columns = {
        spec.name: latest_as_of(rows, tables[spec.table], spec.entity, spec.timeseries, spec.column) for spec in TRACER
    }
    columns |= {spec.name: window_count(rows, tables[spec.table], spec) for spec in WINDOWS}
    return pd.DataFrame(columns, index=rows.index)
