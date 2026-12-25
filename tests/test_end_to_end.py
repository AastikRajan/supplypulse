import time

import pandas as pd

from supplypulse import forecast, ingest, inventory


def test_small_sample_end_to_end(tmp_path):
    t0 = time.time()
    raw = pd.read_parquet(ingest.RAW).sample(80_000, random_state=42)
    sample = tmp_path / "sample.parquet"
    raw.to_parquet(sample)
    db = tmp_path / "s.duckdb"
    ingest.build_db(sample, db)
    out = tmp_path / "reports"
    res = forecast.run(db, top_n=4, val_weeks=3, test_weeks=3, out_dir=out, daily=False)
    assert set(res["preds"]["model"]) == set(forecast.MODELS)
    assert res["preds"]["pred"].ge(0).all()
    assert res["overall"]["model"].str.startswith("selected").any()
    assert (out / "backtest.md").exists()
    plan = res["next"]["model"].iloc[0]
    table = inventory.reorder_table(res["next"], inventory.error_std(res["preds"], plan))
    assert (table["reorder_qty"] >= 0).all() and len(table) == 4
    assert time.time() - t0 < 60


def test_daily_secondary_view_runs():
    import numpy as np
    from supplypulse import daily
    rng = np.random.default_rng(0)
    idx = pd.date_range("2011-01-01", periods=200, freq="D", name="date")
    wide = pd.DataFrame(rng.poisson(4, (200, 2)).astype(float), index=idx, columns=["a", "b"])
    transactions = wide.stack().reset_index()
    transactions.columns = ["date", "sku", "quantity"]
    transactions["transaction_date"] = transactions["date"]
    preds, table = daily.run_daily(transactions, weeks=2)
    assert set(table["model"]) == {"seasonal_naive", "holt_winters", "gbm"}
    assert preds["date"].min() == idx[-14]
