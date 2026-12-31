import pyarrow.parquet as pq

from tests.fixtures.tiny import TABLES, TINY, write_tiny


def test_committed_fixture_matches_a_fresh_build(tmp_path):
    write_tiny(tmp_path)
    for name in TABLES:
        assert (
            pq.read_table(tmp_path / f"{name}.parquet").to_pylist()
            == pq.read_table(TINY / f"{name}.parquet").to_pylist()
        ), name


def test_fixture_has_signed_in_and_guest_add_to_carts(tiny):
    carts = [e for e in tiny["session_events"].to_pylist() if e["event_type"] == "add_to_cart"]
    assert any(e["user_id"] is None for e in carts) and any(e["user_id"] for e in carts)
