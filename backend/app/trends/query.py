"""Queries the pre-built DuckDB file of HDB resale transactions (see
scripts/build_trends_db.py) for town-level price trends.

Deliberately one fixed, parameterized template query (trending_towns) rather
than open-ended SQL generation from the LLM - letting a model write arbitrary
SQL against a real database is a real injection/abuse risk (it could be
talked into dumping unrelated data or running something expensive). The
orchestration graph only ever calls this one function; months/top_n are
clamped below regardless of what calls it.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import TypedDict

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "trends" / "hdb_transactions.duckdb"

# A town's median $/sqm isn't trusted below this many transactions in either window - 26 towns
# sharing ~1,000-1,800 sales/month leaves plenty of margin above this for every real town.
MIN_TRANSACTIONS = 20
MAX_WINDOW_MONTHS = 24
MAX_TOP_N = 10


class TownTrend(TypedDict):
    town: str
    recent_median_price_per_sqm: float
    prior_median_price_per_sqm: float
    pct_change: float
    recent_transactions: int


class TrendResult(TypedDict):
    """Return shape of TrendsStore.trending_towns(). Must stay in sync with
    frontend/src/lib/api.ts's TrendResult type by hand."""

    window_months: int
    latest_month: str  # "2026-12"
    rising: list[TownTrend]
    cooling: list[TownTrend]


def _shift_months(d: date, months: int) -> date:
    """The 1st of the month `months` calendar months before d (d must already be day 1)."""
    total = d.year * 12 + (d.month - 1) - months
    return date(total // 12, total % 12 + 1, 1)


class TrendsStore:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._conn = None

    def _ensure_loaded(self):
        if self._conn is None:
            if not self.db_path.exists():
                raise FileNotFoundError(
                    f"No trends database found at {self.db_path}. Run scripts/build_trends_db.py first."
                )
            import duckdb

            self._conn = duckdb.connect(str(self.db_path), read_only=True)
        return self._conn

    def warm_up(self) -> None:
        """Opens the database now rather than lazily on the first request - see main.py's startup hook."""
        self._ensure_loaded()

    def trending_towns(self, months: int = 6, top_n: int = 5) -> TrendResult:
        """Compares each town's median price per sqm over the last `months` months against the
        `months` months before that, and splits the towns into the biggest risers and the
        biggest decliners. latest_month anchors both windows to the data's own newest month,
        not the system clock, so this still works even if the dataset goes stale."""
        months = max(1, min(MAX_WINDOW_MONTHS, int(months)))
        top_n = max(1, min(MAX_TOP_N, int(top_n)))
        conn = self._ensure_loaded()

        latest = conn.execute("SELECT max(month_date) FROM transactions").fetchone()[0]
        if latest is None:
            raise ValueError("Trends database has no rows")

        recent_start = _shift_months(latest, months - 1)
        prior_start = _shift_months(latest, 2 * months - 1)

        rows = conn.execute(
            """
            WITH recent AS (
                SELECT town, median(price_per_sqm) AS psm, count(*) AS n
                FROM transactions
                WHERE month_date >= ? AND month_date <= ?
                GROUP BY town
            ),
            prior AS (
                SELECT town, median(price_per_sqm) AS psm, count(*) AS n
                FROM transactions
                WHERE month_date >= ? AND month_date < ?
                GROUP BY town
            )
            SELECT r.town, p.psm, r.psm, r.n, p.n
            FROM recent r JOIN prior p USING (town)
            WHERE r.n >= ? AND p.n >= ?
            """,
            [recent_start, latest, prior_start, recent_start, MIN_TRANSACTIONS, MIN_TRANSACTIONS],
        ).fetchall()

        trends: list[TownTrend] = []
        for town, prior_psm, recent_psm, recent_n, _prior_n in rows:
            trends.append(
                {
                    "town": town,
                    "recent_median_price_per_sqm": round(recent_psm, 2),
                    "prior_median_price_per_sqm": round(prior_psm, 2),
                    "pct_change": round((recent_psm - prior_psm) / prior_psm * 100, 2),
                    "recent_transactions": recent_n,
                }
            )

        if not trends:
            raise ValueError(f"Not enough transactions in the last {months} month(s) to compute a trend.")

        trends.sort(key=lambda t: t["pct_change"], reverse=True)
        rising = trends[:top_n]
        remaining = trends[top_n:]
        # Drawn only from towns not already in `rising`, so a short list (few towns pass the
        # MIN_TRANSACTIONS filter) can't show the same town as both rising and cooling.
        cooling = list(reversed(remaining[-top_n:])) if remaining else []

        return {
            "window_months": months,
            "latest_month": latest.strftime("%Y-%m"),
            "rising": rising,
            "cooling": cooling,
        }


trends_store = TrendsStore()
