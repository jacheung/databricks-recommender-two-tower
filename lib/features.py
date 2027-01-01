"""Feature View definitions over the generated tables (01_feature_views registers and materializes them)."""

from typing import NamedTuple


class FeatureSpec(NamedTuple):
    name: str  # also the tower input name in lib/contracts.py
    tower: str  # "user" or "item"
    table: str
    entity: str
    timeseries: str
    column: str  # ColumnSelection: the latest value per entity as of the timeseries column


# Tracer bullet (S6): one attribute per tower. ColumnSelection, not a window, so the online value doesn't depend on
# the calendar (batch SlidingWindows slide with it, and the generated history ends in 2025).
TRACER = (
    FeatureSpec("region", "user", "users", "user_id", "signup_date", "region"),
    FeatureSpec("category", "item", "products", "product_id", "launch_date", "category"),
)


class WindowSpec(NamedTuple):
    name: str
    tower: str
    table: str
    entity: str
    timeseries: str
    column: str  # Count of this column over the window
    days: int  # SlidingWindow duration
    slide_days: int  # SlidingWindow slide: the window ends at the last slide boundary (UTC epoch) at or before as_of


# S7: one window count, so the training set carries the "0, not null, without history" trap. Offline only for now:
# 02_training_set declares it and create_training_set computes it point in time; materializing it online is S14.
WINDOWS = (WindowSpec("order_count_90d", "user", "orders", "user_id", "order_time", "order_id", 90, 1),)
