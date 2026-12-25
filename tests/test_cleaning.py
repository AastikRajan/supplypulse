import duckdb
import pandas as pd

from supplypulse import ingest


def _raw(rows):
    cols = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price",
            "Customer ID", "Country"]
    return pd.DataFrame(rows, columns=cols)


def test_cleaning_rules(tmp_path):
    t = pd.Timestamp("2011-01-01 10:00")
    rows = [
        ("1", "85123A", "keep", 5, t, 2.0, 1, "UK"),
        ("2", "85123A", "zero qty", 0, t, 2.0, 1, "UK"),
        ("3", "85123A", "neg qty", -2, t, 2.0, 1, "UK"),
        ("4", "85123A", "zero price", 1, t, 0.0, 1, "UK"),
        ("5", "POST", "postage", 1, t, 2.0, 1, "UK"),
        ("6", "BANK CHARGES", "fees", 1, t, 2.0, 1, "UK"),
        ("7", "M", "manual", 1, t, 2.0, 1, "UK"),
        ("8", "22000", "sold then reversed", 10, t, 2.0, 2, "UK"),
        ("C9", "22000", "cancellation", -10, t + pd.Timedelta(hours=1), 2.0, 2, "UK"),
        ("C10", "85123A", "cancel unmatched", -1, t, 2.0, 1, "UK"),
    ]
    raw = tmp_path / "raw.parquet"
    _raw(rows).astype({"Customer ID": "Int64"}).to_parquet(raw)
    db = tmp_path / "t.duckdb"
    stats = ingest.build_db(raw, db)
    con = duckdb.connect(str(db))
    kept = con.execute("SELECT invoice, sku FROM sales_clean ORDER BY invoice").df()
    assert kept["invoice"].tolist() == ["1", "8", "C9"]
    assert stats["raw_rows"] == 10 and stats["clean_rows"] == 3


def test_one_cancellation_deletes_only_one_sale(tmp_path):
    t = pd.Timestamp("2011-01-01 10:00")
    rows = [
        ("1", "85123A", "sale 1", 10, t, 2.0, 1, "UK"),
        ("2", "85123A", "sale 2", 10, t + pd.Timedelta(hours=1), 2.0, 1, "UK"),
        ("C3", "85123A", "cancel 1", -10, t + pd.Timedelta(hours=2), 2.0, 1, "UK"),
    ]
    raw = tmp_path / "raw.parquet"
    _raw(rows).astype({"Customer ID": "Int64"}).to_parquet(raw)
    db = tmp_path / "t.duckdb"
    stats = ingest.build_db(raw, db)
    con = duckdb.connect(str(db))
    # We output the matched cancellation instead of dropping the sale, so we expect both '1', '2' and 'C3'
    # but the quantity of C3 is -10 and sale 2 is 10. We check the sum of quantity for sale 1 is 10, sale 2 and C3 sum to 0.
    res = con.execute("SELECT sum(quantity) FROM sales_clean").fetchone()[0]
    assert res == 10
    
    # Check that '2' and 'C3' exist and C3's date is mapped to 2's date
    kept = con.execute("SELECT invoice, quantity, sale_date, transaction_date FROM sales_clean ORDER BY invoice").df()
    assert kept["invoice"].tolist() == ["1", "2", "C3"]
    assert kept[kept.invoice == "C3"]["quantity"].iloc[0] == -10
    assert kept[kept.invoice == "C3"]["sale_date"].iloc[0] == kept[kept.invoice == "2"]["sale_date"].iloc[0]


def test_cancellation_between_sales_reverses_the_latest_earlier_sale(tmp_path):
    rows = [
        ("1", "85123A", "sale 1", 10, pd.Timestamp("2011-01-03 10:00"), 2.0, 1, "UK"),
        ("2", "85123A", "sale 2", 10, pd.Timestamp("2011-01-04 10:00"), 2.0, 1, "UK"),
        ("C3", "85123A", "cancel", -10, pd.Timestamp("2011-01-05 10:00"), 2.0, 1, "UK"),
        ("4", "85123A", "sale 3", 10, pd.Timestamp("2011-01-06 10:00"), 2.0, 1, "UK"),
        ("C5", "22000", "cancel before any sale", -3, pd.Timestamp("2011-01-03 09:00"), 2.0, 1, "UK"),
        ("6", "22000", "later sale", 3, pd.Timestamp("2011-01-04 09:00"), 2.0, 1, "UK"),
    ]
    raw = tmp_path / "raw.parquet"
    _raw(rows).astype({"Customer ID": "Int64"}).to_parquet(raw)
    db = tmp_path / "t.duckdb"
    ingest.build_db(raw, db)
    con = duckdb.connect(str(db))
    kept = con.execute("SELECT invoice, quantity, sale_date FROM sales_clean ORDER BY invoice").df()
    assert kept["invoice"].tolist() == ["1", "2", "4", "6", "C3"]
    c3 = kept[kept.invoice == "C3"].iloc[0]
    assert c3["quantity"] == -10
    assert str(c3["sale_date"])[:10] == "2011-01-04"


def test_top_skus_are_chosen_before_the_holdout_weeks(tmp_path):
    days = pd.date_range("2011-01-03", "2011-07-31", freq="D")
    rows = [(f"{i}", "22001", "steady", 5, d + pd.Timedelta(hours=10), 1.0, 1, "UK") for i, d in enumerate(days)]
    late = days[days >= pd.Timestamp("2011-06-20")]
    rows += [(f"L{i}", "22000", "late surge", 500, d + pd.Timedelta(hours=11), 1.0, 2, "UK") for i, d in enumerate(late)]
    raw = tmp_path / "raw.parquet"
    _raw(rows).astype({"Customer ID": "Int64"}).to_parquet(raw)
    db = tmp_path / "t.duckdb"
    ingest.build_db(raw, db)
    assert set(ingest.load_transactions(db, top_n=1, holdout_weeks=6)["sku"]) == {"22001"}
    assert set(ingest.load_transactions(db, top_n=1, holdout_weeks=1)["sku"]) == {"22000"}
