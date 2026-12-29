"""Loads the raw HDB resale transaction CSV into a DuckDB database file the
server queries at runtime (see app/trends/query.py). Mirrors
scripts/build_index.py: always rebuilds from scratch, run locally whenever
the source CSV is refreshed - not run at request time or container boot.

Usage: python scripts/build_trends_db.py [path/to/hdb_dataset.csv]
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CSV = BACKEND_DIR.parent / "hdb_dataset.csv"
DB_PATH = BACKEND_DIR / "app" / "data" / "trends" / "hdb_transactions.duckdb"


def build_trends_db(csv_path: Path = DEFAULT_CSV, db_path: Path = DB_PATH) -> int:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"No transaction CSV found at {csv_path}")

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)  # always rebuilt from scratch - see module docstring

    conn = duckdb.connect(str(db_path))
    try:
        # price_per_sqm is the trend metric, not raw resale_price - a town's flat-type mix
        # shifting month to month would otherwise show up as a fake price swing. Named _sqm, not
        # the Singapore-convention "psf" (per square foot), because floor_area_sqm - this dataset's
        # only size column - is in square meters; mislabeling it psf would understate the real
        # $/sqft by ~10x (1 sqm = 10.76 sqft). month_date is parsed once here (not at query time)
        # so every query just compares dates directly.
        conn.execute(
            """
            CREATE TABLE transactions AS
            SELECT
                town,
                flat_type,
                floor_area_sqm,
                resale_price,
                resale_price / floor_area_sqm AS price_per_sqm,
                strptime(month, '%Y-%m')::DATE AS month_date
            FROM read_csv(?, header=true)
            """,
            [str(csv_path)],
        )
        count = conn.execute("SELECT count(*) FROM transactions").fetchone()[0]
    finally:
        conn.close()

    print(f"build_trends_db: loaded {count} transaction(s) into {db_path}")
    return count


if __name__ == "__main__":
    csv_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    build_trends_db(csv_arg)
