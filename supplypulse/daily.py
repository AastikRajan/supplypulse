"""Daily-grain backtest (secondary view): seasonal naive vs Holt-Winters vs gradient boosting."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from . import features as F
from . import metrics as M

HORIZON = 7
MODELS = ["seasonal_naive", "holt_winters", "gbm"]


def seasonal_naive(hist: pd.DataFrame, origin: pd.Timestamp, horizon: int = HORIZON) -> pd.DataFrame:
    """Same weekday last week (horizon <= 7)."""
    last = hist.iloc[-7:]
    out = pd.DataFrame({s: last[s].values[:horizon] for s in hist.columns})
    out.index = pd.date_range(origin, periods=horizon)
    return out


def holt_winters(hist: pd.DataFrame, origin: pd.Timestamp, horizon: int = HORIZON) -> pd.DataFrame:
    """Additive weekly-seasonal exponential smoothing, fitted on the last year."""
    idx = pd.date_range(origin, periods=horizon)
    out = {}
    fallback = seasonal_naive(hist, origin, horizon)
    for sku in hist.columns:
        y = hist[sku].iloc[-364:].values.astype(float)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = ExponentialSmoothing(y, trend=None, seasonal="add",
                                           seasonal_periods=7).fit()
                fc = np.asarray(fit.forecast(horizon))
            if not np.isfinite(fc).all():
                raise ValueError
            out[sku] = np.clip(fc, 0, None)
        except Exception:
            out[sku] = fallback[sku].values
    return pd.DataFrame(out, index=idx)


def gbm(hist: pd.DataFrame, origin: pd.Timestamp, horizon: int = HORIZON) -> pd.DataFrame:
    """One global boosted model on lag features, trained only on days before origin."""
    ext = F.extend(hist, horizon)
    feat = F.make_features(ext)
    train = feat[(feat["date"] < origin)].dropna(subset=F.FEATURES + ["units"])
    model = HistGradientBoostingRegressor(
        loss="poisson", max_iter=200, learning_rate=0.05, max_depth=5, random_state=0,
        categorical_features=[F.FEATURES.index("sku_code")],
    )
    model.fit(train[F.FEATURES], train["units"])
    test = feat[(feat["date"] >= origin)].copy()
    test["pred"] = np.clip(model.predict(test[F.FEATURES]), 0, None)
    return test.pivot(index="date", columns="sku", values="pred")[hist.columns]


MODEL_FUNCS = {"seasonal_naive": seasonal_naive, "holt_winters": holt_winters, "gbm": gbm}


def backtest(transactions: pd.DataFrame, weeks: int = 12, horizon: int = HORIZON, first_origin: pd.Timestamp | None = None) -> pd.DataFrame:
    """Forecast `horizon` days ahead from `weeks` weekly origins; long predictions frame."""
    daily = transactions.groupby(["date", "sku"])["quantity"].sum().reset_index().rename(columns={"quantity": "units"})
    wide = F.to_wide(daily)
    last = wide.index.max()
    if first_origin is None:
        first_origin = last - pd.Timedelta(days=weeks * horizon - 1)
    rows = []
    for k in range(weeks):
        origin = first_origin + pd.Timedelta(days=k * horizon)
        tx = transactions[transactions["transaction_date"] <= origin]
        h_daily = tx.groupby(["date", "sku"])["quantity"].sum().reset_index().rename(columns={"quantity": "units"})
        h_wide = F.to_wide(h_daily)
        for s in wide.columns:
            if s not in h_wide.columns:
                h_wide[s] = 0.0
        h_wide = h_wide.reindex(columns=wide.columns)
        expected_idx = wide.index[wide.index <= origin - pd.Timedelta(days=1)]
        h_wide = h_wide.reindex(expected_idx).fillna(0.0)

        hist = h_wide
        actual = wide.loc[origin: origin + pd.Timedelta(days=horizon - 1)]
        for name, fn in MODEL_FUNCS.items():
            pred = fn(hist, origin, horizon).loc[actual.index]
            long = pred.stack().rename("pred").reset_index()
            long.columns = ["date", "sku", "pred"]
            long["actual"] = actual.stack().values
            long["model"] = name
            long["origin"] = origin
            rows.append(long)
    return pd.concat(rows, ignore_index=True)


def run_daily(transactions: pd.DataFrame, weeks: int = 12, first_origin: pd.Timestamp | None = None) -> pd.DataFrame:
    """Daily backtest over the last `weeks` weeks; returns predictions and a summary table."""
    daily = transactions.groupby(["date", "sku"])["quantity"].sum().reset_index().rename(columns={"quantity": "units"})
    wide = F.to_wide(daily)
    preds = backtest(transactions, weeks, first_origin=first_origin)
    scales = M.mase_scales(wide.loc[: preds["date"].min() - pd.Timedelta(days=1)], 7)
    rows = [{"model": m, **M.summarise(g, scales)} for m, g in preds.groupby("model")]
    return preds, pd.DataFrame(rows).sort_values("wape").reset_index(drop=True)
