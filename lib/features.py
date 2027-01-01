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
