from lib import contracts as c
from lib.features import TRACER


def test_tracer_has_one_user_and_one_item_feature_named_as_contract_inputs():
    by_tower = {spec.tower: spec for spec in TRACER}
    assert len(TRACER) == 2 and set(by_tower) == {"user", "item"}
    assert by_tower["user"].name in c.ADDED["user_features"].user
    assert by_tower["item"].name in c.ADDED["item_features"].item


def test_tracer_features_read_columns_the_generated_tables_have(tiny):
    for spec in TRACER:
        columns = tiny[spec.table].column_names
        assert {spec.entity, spec.timeseries, spec.column} <= set(columns), spec
