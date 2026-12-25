"""Forecast accuracy metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def wape(actual, pred) -> float:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    return float(np.abs(actual - pred).sum() / actual.sum()) if actual.sum() > 0 else float("nan")


def bias(actual, pred) -> float:
    """Signed error as a share of actual volume; positive = over-forecast."""
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    return float((pred - actual).sum() / actual.sum()) if actual.sum() > 0 else float("nan")


def mase_scale(y, m: int) -> float:
    """In-sample MAE of the seasonal-naive forecast with period m.

    Falls back to the lag-1 naive when the history is too short for period m.
    """
    y = np.asarray(y, float)
    if len(y) <= m + 8:
        m = 1
    if len(y) <= m:
        return float("nan")
    return float(np.abs(y[m:] - y[:-m]).mean())


def mase_scales(wide: pd.DataFrame, m: int) -> pd.Series:
    return pd.Series({s: mase_scale(wide[s].values, m) for s in wide.columns})


def mase(preds: pd.DataFrame, scales: pd.Series) -> float:
    """Mean over SKUs of MAE / in-sample seasonal-naive MAE (SKUs with scale 0 skipped).

    Below 1 means the model beats the seasonal-naive baseline's typical in-sample error.
    """
    mae = (preds["actual"] - preds["pred"]).abs().groupby(preds["sku"]).mean()
    s = scales.reindex(mae.index)
    ok = s > 0
    return float((mae[ok] / s[ok]).mean()) if ok.any() else float("nan")


def summarise(preds: pd.DataFrame, scales: pd.Series) -> dict:
    return {"wape": wape(preds.actual, preds.pred), "bias": bias(preds.actual, preds.pred),
            "mase": mase(preds, scales)}
