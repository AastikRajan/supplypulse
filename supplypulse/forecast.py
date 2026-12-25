"""Weekly forecasting and backtest.

Weekly units per SKU is the planning grain. Every origin forecasts the next week using
earlier weeks only. Models: seasonal naive (same week last year), 4-week moving average,
damped-trend exponential smoothing, TSB (intermittent demand), a global gradient boosting
model and a simple average ensemble. The per-SKU model is chosen on a validation window
that ends before the test window starts, then scored on the test window.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from . import daily as daily_view
from . import features as F
from . import ingest
from . import metrics as M

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
SEASON = 52  # weeks
STEP = 7     # days per period
BASE_MODELS = ["seasonal_naive", "ma4", "ets_damped", "tsb", "gbm"]
ENSEMBLE_OF = ["ets_damped", "tsb", "gbm"]
MODELS = BASE_MODELS + ["ensemble"]


def seasonal_naive(hist: pd.DataFrame, origin) -> pd.Series:
    """Same week last year; last week if there is under a year of history."""
    return hist.iloc[-SEASON] if len(hist) >= SEASON else hist.iloc[-1]


def ma4(hist: pd.DataFrame, origin) -> pd.Series:
    return hist.iloc[-4:].mean()


def ets_damped(hist: pd.DataFrame, origin) -> pd.Series:
    """Exponential smoothing with a damped trend on the last two years of weeks."""
    out, fallback = {}, ma4(hist, origin)
    for sku in hist.columns:
        y = hist[sku].iloc[-104:].values.astype(float)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fc = float(ExponentialSmoothing(y, trend="add", damped_trend=True).fit().forecast(1)[0])
            out[sku] = max(fc, 0.0) if np.isfinite(fc) else fallback[sku]
        except Exception:
            out[sku] = fallback[sku]
    return pd.Series(out)


def tsb_path(y: np.ndarray, alpha: float, beta: float):
    """TSB (Teunter-Syntetos-Babai). Returns one-step in-sample forecasts and the next one.

    p is the smoothed probability of any demand (updated every period), z the smoothed
    size of a non-zero week (updated only when demand occurs). Forecast = p * z.
    """
    nz = y[y > 0]
    p = float((y > 0).mean())
    z = float(nz.mean()) if len(nz) else 0.0
    fit = np.empty(len(y))
    for t, v in enumerate(y):
        fit[t] = p * z
        p += beta * ((v > 0) - p)
        if v > 0:
            z += alpha * (v - z)
    return fit, p * z


def tsb(hist: pd.DataFrame, origin) -> pd.Series:
    """TSB with alpha and beta picked per SKU by in-sample one-step MAE."""
    grid = [0.1, 0.2, 0.3, 0.5]
    out = {}
    for sku in hist.columns:
        y = hist[sku].iloc[-104:].values.astype(float)
        best = min(((np.abs(tsb_path(y, a, b)[0][8:] - y[8:]).mean(), a, b)
                    for a in grid for b in grid), key=lambda r: r[0])
        out[sku] = tsb_path(y, best[1], best[2])[1]
    return pd.Series(out)


def gbm(hist: pd.DataFrame, origin) -> pd.Series:
    """One global boosted model on weekly lag features, trained on weeks before origin."""
    ext = F.extend(hist, 1, STEP)
    feat = F.make_weekly_features(ext)
    train = feat[feat["date"] < origin].dropna(subset=F.WEEKLY_FEATURES + ["units"])
    model = HistGradientBoostingRegressor(
        loss="poisson", max_iter=150, learning_rate=0.05, max_depth=4, min_samples_leaf=20,
        random_state=0, categorical_features=[F.WEEKLY_FEATURES.index("sku_code")])
    model.fit(train[F.WEEKLY_FEATURES], train["units"])
    test = feat[feat["date"] == origin].set_index("sku")
    pred = np.clip(model.predict(test[F.WEEKLY_FEATURES]), 0, None)
    return pd.Series(pred, index=test.index)[hist.columns]


MODEL_FUNCS = {"seasonal_naive": seasonal_naive, "ma4": ma4, "ets_damped": ets_damped,
               "tsb": tsb, "gbm": gbm}


def predict_all(hist: pd.DataFrame, origin) -> dict:
    """Every model's one-week-ahead forecast (Series by SKU), plus the ensemble."""
    preds = {name: fn(hist, origin) for name, fn in MODEL_FUNCS.items()}
    preds["ensemble"] = pd.concat([preds[m] for m in ENSEMBLE_OF], axis=1).mean(axis=1)
    return preds


def backtest(transactions: pd.DataFrame, val_weeks: int = 12, test_weeks: int = 12) -> pd.DataFrame:
    """Rolling one-week-ahead origins over validation then test weeks (long frame)."""
    # Create the global wide frame to get origins and actuals
    daily = transactions.groupby(["date", "sku"])["quantity"].sum().reset_index().rename(columns={"quantity": "units"})
    wide = F.to_weekly(F.to_wide(daily))
    n = val_weeks + test_weeks
    origins = wide.index[-n:]
    rows = []
    for i, origin in enumerate(origins):
        # history from transactions known before the origin
        tx = transactions[transactions["transaction_date"] <= origin]
        h_daily = tx.groupby(["date", "sku"])["quantity"].sum().reset_index().rename(columns={"quantity": "units"})
        h_wide = F.to_weekly(F.to_wide(h_daily))
        # Ensure we have all SKUs even if some have no history
        for s in wide.columns:
            if s not in h_wide.columns:
                h_wide[s] = 0.0
        h_wide = h_wide.reindex(columns=wide.columns)
        # Ensure we have the same dates up to origin - STEP, filling missing ones with 0
        expected_idx = wide.index[wide.index <= origin - pd.Timedelta(days=STEP)]
        h_wide = h_wide.reindex(expected_idx).fillna(0.0)
        
        hist = h_wide
        window = "validation" if i < val_weeks else "test"
        for name, pred in predict_all(hist, origin).items():
            rows.append(pd.DataFrame({
                "date": origin, "sku": wide.columns, "model": name,
                "pred": pred.reindex(wide.columns).values,
                "actual": wide.loc[origin].values, "window": window}))
    return pd.concat(rows, ignore_index=True)


def select_models(preds: pd.DataFrame) -> pd.DataFrame:
    """Best model per SKU using validation-window rows only (lowest absolute error).

    SKUs with no validation demand get the ensemble.
    """
    val = preds[preds["window"] == "validation"]
    err = (val["actual"] - val["pred"]).abs().groupby([val["sku"], val["model"]]).sum()
    best = {}
    for sku, e in err.groupby(level=0):
        e = e.droplevel(0)
        best[sku] = e.reindex(MODELS).idxmin()
    skus = sorted(preds["sku"].unique())
    vol = val[val["model"] == "ensemble"].groupby("sku")["actual"].sum()
    return pd.DataFrame({"sku": skus,
                         "model": [best.get(s, "ensemble") if vol.get(s, 0) > 0 else "ensemble"
                                   for s in skus]})


def apply_selection(preds: pd.DataFrame, chosen: pd.DataFrame) -> pd.DataFrame:
    """Rows of the chosen model for each SKU (all windows)."""
    return preds.merge(chosen, on=["sku", "model"])


def score(preds: pd.DataFrame, chosen: pd.DataFrame, scales: pd.Series):
    """(test summary by model incl. the validation-selected row, per-SKU test metrics)."""
    test = preds[preds["window"] == "test"]
    val = preds[preds["window"] == "validation"]
    val_wape = {m: M.wape(g.actual, g.pred) for m, g in val.groupby("model")}
    rows = [{"model": m, **M.summarise(g, scales), "val_wape": val_wape[m]}
            for m, g in test.groupby("model")]
    sel_val = apply_selection(val, chosen)
    rows.append({"model": "selected per SKU (validation)",
                 **M.summarise(apply_selection(test, chosen), scales),
                 "val_wape": M.wape(sel_val.actual, sel_val.pred)})
    overall = pd.DataFrame(rows).sort_values("wape").reset_index(drop=True)
    per = pd.DataFrame([
        {"sku": s, "model": m, "wape": M.wape(g.actual, g.pred), "bias": M.bias(g.actual, g.pred)}
        for (s, m), g in test.groupby(["sku", "model"])])
    return overall, per


def forecast_next(transactions: pd.DataFrame, chosen: pd.DataFrame) -> pd.DataFrame:
    """Next-week forecast per SKU from its chosen model, using all complete weeks."""
    daily = transactions.groupby(["date", "sku"])["quantity"].sum().reset_index().rename(columns={"quantity": "units"})
    wide = F.to_weekly(F.to_wide(daily))
    origin = wide.index.max() + pd.Timedelta(days=STEP)
    
    tx = transactions[transactions["transaction_date"] <= origin]
    h_daily = tx.groupby(["date", "sku"])["quantity"].sum().reset_index().rename(columns={"quantity": "units"})
    h_wide = F.to_weekly(F.to_wide(h_daily))
    for s in wide.columns:
        if s not in h_wide.columns:
            h_wide[s] = 0.0
    h_wide = h_wide.reindex(columns=wide.columns)
    expected_idx = wide.index[wide.index <= origin - pd.Timedelta(days=STEP)]
    h_wide = h_wide.reindex(expected_idx).fillna(0.0)
    
    preds = predict_all(h_wide, origin)
    return pd.DataFrame([{"sku": r.sku, "week": origin, "model": r.model,
                          "forecast": float(preds[r.model][r.sku])}
                         for r in chosen.itertuples()])


def write_report(overall, chosen, daily_table, meta, path: Path) -> None:
    counts = chosen["model"].value_counts()
    lines = [
        "# Backtest results", "",
        f"Weekly units per SKU, one-week-ahead forecasts, {meta['n_skus']} SKUs (top by volume). "
        f"Rolling origin: {meta['val_weeks']} validation weeks ({meta['val_start']} to {meta['val_end']}) "
        f"used only to choose each SKU's model, then {meta['test_weeks']} test weeks "
        f"({meta['test_start']} to {meta['test_end']}) used for every number below.",
        "Models are refit at every origin using earlier weeks only.", "",
        "## Weekly grain (primary)", "",
        "| Model | Test WAPE | Test bias | Test MASE | Validation WAPE |", "|---|---|---|---|---|",
    ]
    for _, r in overall.iterrows():
        lines.append(f"| {r['model']} | {r['wape']:.1%} | {r['bias']:+.1%} | {r['mase']:.2f} | {r['val_wape']:.1%} |")
    lines += [
        "", "WAPE = sum of absolute errors / sum of actual units (pooled over SKUs). Bias = "
        "(forecast - actual) / actual; positive means over-forecasting. MASE = mean over SKUs of "
        "test MAE divided by that SKU's in-sample seasonal-naive MAE (same week last year, "
        f"history before {meta['test_start']}); below 1 beats the baseline's in-sample error.", "",
        "The last row is the per-SKU pick: each SKU's model was chosen on the validation "
        "weeks and scored on the later test weeks, so it is not optimistic (its validation WAPE "
        "is, by construction). SKUs assigned to each model: "
        + ", ".join(f"{m} {n}" for m, n in counts.items()) + ".", "",
        f"Planning model: `{meta['plan_model']}` has the lowest validation WAPE of the single models, "
        "so it drives the next-week forecast and the reorder table for every SKU.", "",
    ]
    if daily_table is not None:
        lines += [
            "## Daily grain (secondary view)", "",
            f"Same SKUs, 7-day-ahead daily forecasts over the last {meta['test_weeks']} weeks. "
            "MASE is scaled by the in-sample same-weekday naive.", "",
            "| Model | WAPE | Bias | MASE |", "|---|---|---|---|"]
        for _, r in daily_table.iterrows():
            lines.append(f"| {r['model']} | {r['wape']:.1%} | {r['bias']:+.1%} | {r['mase']:.2f} |")
        lines += ["", "Daily demand for one SKU is dominated by a few large orders, which is why the "
                  "weekly grain is the one used for planning.", ""]
    path.write_text("\n".join(lines))


def run(db: Path = ingest.DB, top_n: int = 50, val_weeks: int = 12, test_weeks: int = 12,
        out_dir: Path = REPORTS, daily: bool = True) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    transactions = ingest.load_transactions(db, top_n, holdout_weeks=val_weeks + test_weeks)
    daily_raw = transactions.groupby(["date", "sku"])["quantity"].sum().reset_index().rename(columns={"quantity": "units"})
    wide_d = F.to_wide(daily_raw)
    wide = F.to_weekly(wide_d)
    preds = backtest(transactions, val_weeks, test_weeks)
    chosen = select_models(preds)
    test_start = wide.index[-test_weeks]
    scales = M.mase_scales(wide.loc[: test_start - pd.Timedelta(days=STEP)], SEASON)
    overall, per = score(preds, chosen, scales)
    val_w = preds[preds["window"] == "validation"]
    test_w = preds[preds["window"] == "test"]
    chosen = chosen.merge(
        pd.DataFrame([{"sku": s, "model": m, "val_wape": M.wape(g.actual, g.pred)}
                      for (s, m), g in val_w.groupby(["sku", "model"])]), on=["sku", "model"], how="left"
    ).merge(
        pd.DataFrame([{"sku": s, "model": m, "test_wape": M.wape(g.actual, g.pred),
                       "test_bias": M.bias(g.actual, g.pred)}
                      for (s, m), g in test_w.groupby(["sku", "model"])]), on=["sku", "model"], how="left")
    plan_model = min(MODELS, key=lambda m: overall.set_index("model").loc[m, "val_wape"])
    plan = pd.DataFrame({"sku": chosen["sku"], "model": plan_model})
    nxt = forecast_next(transactions, plan)
    daily_preds = daily_table = None
    if daily:
        daily_preds, daily_table = daily_view.run_daily(transactions, test_weeks, first_origin=test_start)
        daily_preds.to_csv(out_dir / "daily_predictions.csv", index=False)
    preds.to_csv(out_dir / "weekly_predictions.csv", index=False)
    per.to_csv(out_dir / "metrics_by_sku.csv", index=False)
    chosen.to_csv(out_dir / "best_model_by_sku.csv", index=False)
    nxt.to_csv(out_dir / "next_forecast.csv", index=False)
    overall.to_csv(out_dir / "summary_weekly.csv", index=False)
    meta = {"n_skus": wide.shape[1], "val_weeks": val_weeks, "test_weeks": test_weeks,
            "val_start": str(wide.index[-(val_weeks + test_weeks)].date()),
            "val_end": str((wide.index[-test_weeks] - pd.Timedelta(days=1)).date()),
            "test_start": str(test_start.date()),
            "test_end": str((wide.index[-1] + pd.Timedelta(days=6)).date())}
    meta["plan_model"] = plan_model
    write_report(overall, chosen, daily_table, meta, out_dir / "backtest.md")
    return {"overall": overall, "chosen": chosen, "preds": preds, "daily": daily_table,
            "next": nxt, "scales": scales}


if __name__ == "__main__":
    res = run()
    print(res["overall"].to_string(index=False))
    if res["daily"] is not None:
        print(res["daily"].to_string(index=False))
