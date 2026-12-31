"""Re-lock through a PyPI mirror and commit public PyPI URLs, so `uv sync --frozen` works for anyone.

    PYPI_MIRROR=https://pypi-proxy.cloud.databricks.com python scripts/lock.py [uv lock args, e.g. --upgrade]

The mirror must serve files under the same /packages/... paths as files.pythonhosted.org. Without PYPI_MIRROR this
is plain `uv lock` against pypi.org.
"""

import os
import subprocess
import sys
from pathlib import Path

LOCK = Path(__file__).resolve().parents[1] / "uv.lock"
PUBLIC = {"index": "https://pypi.org/simple", "files": "https://files.pythonhosted.org/packages/"}


def rewrite(text, src, dst):
    return text.replace(src["index"], dst["index"]).replace(src["files"], dst["files"])


def main():
    mirror = os.environ.get("PYPI_MIRROR", "").rstrip("/")
    if not mirror:
        subprocess.run(["uv", "lock", *sys.argv[1:]], check=True)
        return
    via = {"index": f"{mirror}/simple", "files": f"{mirror}/packages/"}
    if LOCK.exists():  # point the existing lock at the mirror so uv keeps its pins instead of re-resolving
        LOCK.write_text(rewrite(LOCK.read_text(), PUBLIC, via))
    try:
        subprocess.run(["uv", "lock", "--default-index", via["index"], *sys.argv[1:]], check=True)
    finally:
        LOCK.write_text(rewrite(LOCK.read_text(), via, PUBLIC))
    if mirror in LOCK.read_text():
        sys.exit(f"{LOCK} still references {mirror}")


if __name__ == "__main__":
    main()
