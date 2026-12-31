import pyarrow.parquet as pq
import pytest

from tests.fixtures.tiny import TABLES, TINY


@pytest.fixture(scope="session")
def tiny():
    """The committed tiny dataset: the generator's seven tables at toy scale."""
    return {name: pq.read_table(TINY / f"{name}.parquet") for name in TABLES}
