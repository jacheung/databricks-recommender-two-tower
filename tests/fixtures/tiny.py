"""The tiny committed dataset: the real generator on a toy catalog, so tests run in seconds.

Rebuild after a generator change with `uv run python -m tests.fixtures.tiny`.
"""

import tempfile
from pathlib import Path

import pyarrow as pa

from lib.data.build import KEYS, stage_tables
from lib.data.catalog import launch_date
from lib.data.simulator import simulate

TINY = Path(__file__).resolve().parent / "tiny"
TABLES = list(KEYS)
CATEGORIES = ["Automotive", "Baby", "Books & Media", "Electronics", "Office Products", "Pet Supplies", "Toys & Games"]


def catalog():
    queries, labels, products = [], [], []
    for q, cat in enumerate(CATEGORIES):
        queries.append({"query_id": q, "query": cat, "category": cat})
        for i in range(30):
            pid = f"{q}-{i}"
            products.append(
                {
                    "product_id": pid,
                    "category": cat,
                    "brand": f"brand{i % 4}",
                    "price": float(5 + i * 3),
                    "launch_date": launch_date(pid),
                }
            )
            labels.append({"query_id": q, "product_id": pid, "esci_label": "E" if i < 12 else "I"})
        for i in range(25, 28):  # products of the next category complement this query's exact matches
            labels.append({"query_id": q, "product_id": f"{(q + 1) % len(CATEGORIES)}-{i}", "esci_label": "C"})
    return {
        name: pa.Table.from_pylist(rows)
        for name, rows in [("queries", queries), ("esci_labels", labels), ("products", products)]
    }


def write_tiny(directory):
    tables = catalog()
    stage_tables(Path(directory), tables, simulate(tables, n_users=100, n_sessions=1500))


if __name__ == "__main__":
    TINY.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:  # write, then replace, so a failed build leaves the old fixture
        write_tiny(tmp)
        for name in TABLES:
            (Path(tmp) / f"{name}.parquet").replace(TINY / f"{name}.parquet")
