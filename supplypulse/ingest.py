"""Load the raw Online Retail II parquet into DuckDB and apply the cleaning rules."""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "online_retail_ii.parquet"
DB = ROOT / "supplypulse.duckdb"

# Cleaning rules. A product line is a real sale (not a cancellation, "C" invoice),
# with positive quantity and price, and a product stock code: five digits plus an
# optional letter suffix. That drops POST, M, BANK CHARGES, DOT, ADJUST, AMAZONFEE,
# gift vouchers, test codes and the like. A cancellation (same customer, SKU and
# quantity) reverses the most recent earlier sale it can still reverse: it is kept as a
# negative line on that sale's date, booked at the cancellation's time, so a forecast
# made before the cancellation still sees the sale. Two reversed sales (80,995 and
# 74,215 units) would otherwise swamp the top SKUs.
SALE_FILTER = """
    NOT starts_with(Invoice, 'C')
    AND Quantity > 0
    AND Price > 0
    AND regexp_full_match(StockCode, '[0-9]{5}[A-Za-z]{0,2}')
"""

EVENTS_SQL = f"""
SELECT 0 AS kind, Invoice AS invoice, "Customer ID" AS customer_id, upper(StockCode) AS sku,
       Quantity AS quantity, InvoiceDate AS t
FROM raw_sales WHERE {SALE_FILTER} AND "Customer ID" IS NOT NULL
UNION ALL
SELECT 1, Invoice, "Customer ID", upper(StockCode), -Quantity, InvoiceDate
FROM raw_sales WHERE starts_with(Invoice, 'C') AND "Customer ID" IS NOT NULL
ORDER BY customer_id, sku, quantity, t, kind, invoice
"""

CLEAN_SQL = f"""
CREATE OR REPLACE TABLE sales_clean AS
SELECT
    Invoice                       AS invoice,
    upper(StockCode)              AS sku,
    Description                   AS description,
    Quantity                      AS quantity,
    InvoiceDate                   AS invoice_date,
    CAST(InvoiceDate AS DATE)     AS sale_date,
    Price                         AS price,
    "Customer ID"                 AS customer_id,
    Country                       AS country,
    InvoiceDate                   AS transaction_date
FROM raw_sales
WHERE {SALE_FILTER}
UNION ALL
SELECT cancel_invoice, sku, '', -quantity, cancel_time, CAST(sale_time AS DATE), 0, customer_id, '', cancel_time
FROM cancel_matches
"""


def match_cancellations(con) -> pd.DataFrame:
    """Pair each cancellation with the most recent earlier sale of the same customer, SKU
    and quantity that no other cancellation has taken (last in, first out). A sale and a
    cancellation at the same instant count as sale first. Unpaired cancellations are dropped."""
    rows, key, stack = [], None, []
    for kind, invoice, customer, sku, qty, t in con.execute(EVENTS_SQL).fetchall():
        if (customer, sku, qty) != key:
            key, stack = (customer, sku, qty), []
        if kind == 0:
            stack.append((invoice, t))
        elif stack:
            sale_invoice, sale_time = stack.pop()
            rows.append((invoice, customer, sku, qty, t, sale_invoice, sale_time))
    cols = ["cancel_invoice", "customer_id", "sku", "quantity", "cancel_time", "sale_invoice", "sale_time"]
    return pd.DataFrame(rows, columns=cols).astype(
        {"cancel_invoice": str, "customer_id": "float64", "sku": str, "quantity": "int64",
         "cancel_time": "datetime64[ns]", "sale_invoice": str, "sale_time": "datetime64[ns]"})


DAILY_SQL = """
CREATE OR REPLACE TABLE daily_sku AS
SELECT sku, sale_date, SUM(quantity) AS units
FROM sales_clean
GROUP BY sku, sale_date
"""


def build_db(raw: Path = RAW, db: Path = DB) -> dict:
    """Build the DuckDB file and return row counts before/after cleaning."""
    db = Path(db)
    if db.exists():
        db.unlink()
    con = duckdb.connect(str(db))
    con.execute("CREATE TABLE raw_sales AS SELECT * FROM read_parquet(?)", [str(raw)])
    matches = match_cancellations(con)
    con.register("cancel_matches_df", matches)
    con.execute("CREATE TABLE cancel_matches AS SELECT * FROM cancel_matches_df")
    con.unregister("cancel_matches_df")
    con.execute(CLEAN_SQL)
    con.execute(DAILY_SQL)
    stats = {
        "raw_rows": con.execute("SELECT COUNT(*) FROM raw_sales").fetchone()[0],
        "clean_rows": con.execute("SELECT COUNT(*) FROM sales_clean").fetchone()[0],
        "skus": con.execute("SELECT COUNT(DISTINCT sku) FROM sales_clean").fetchone()[0],
    }
    con.close()
    return stats


def load_transactions(db: Path = DB, top_n: int = 50, holdout_weeks: int = 24):
    """Transactions for the top_n SKUs by volume in the weeks before the last
    `holdout_weeks` complete Monday-Sunday weeks (validation + test), so the choice of
    SKUs never sees the weeks it is scored on."""
    con = duckdb.connect(str(db), read_only=True)
    df = con.execute(
        """
        WITH cutoff AS (
            SELECT CAST(date_trunc('week', MAX(sale_date) + INTERVAL 1 DAY) AS DATE)
                   - to_weeks(CAST(? AS INTEGER)) AS cut_date
            FROM daily_sku
        )
        SELECT s.sku, s.sale_date AS date, s.transaction_date, s.quantity
        FROM sales_clean s
        JOIN (
            SELECT sku FROM daily_sku
            JOIN cutoff ON daily_sku.sale_date < cutoff.cut_date
            GROUP BY sku
            ORDER BY SUM(units) DESC, sku LIMIT ?
        ) t USING (sku)
        ORDER BY s.sku, s.sale_date, s.transaction_date
        """,
        [holdout_weeks, top_n],
    ).df()
    con.close()
    df["date"] = df["date"].astype("datetime64[ns]")
    df["transaction_date"] = df["transaction_date"].astype("datetime64[ns]")
    return df


def load_descriptions(db: Path = DB) -> dict:
    con = duckdb.connect(str(db), read_only=True)
    rows = con.execute(
        "SELECT sku, arg_max(description, invoice_date) FROM sales_clean GROUP BY sku"
    ).fetchall()
    con.close()
    return dict(rows)


if __name__ == "__main__":
    s = build_db()
    print(f"raw rows {s['raw_rows']:,} -> clean rows {s['clean_rows']:,} ({s['skus']:,} SKUs)")
    sys.exit(0)
