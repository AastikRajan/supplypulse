"""Safety stock and reorder point from forecast error and lead time."""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd


def z_score(service_level: float) -> float:
    return NormalDist().inv_cdf(service_level)


def error_std(preds: pd.DataFrame, model: str) -> pd.Series:
    """Std of weekly forecast error per SKU for one model, over all backtest weeks."""
    sel = preds[preds["model"] == model]
    return (sel["actual"] - sel["pred"]).groupby(sel["sku"]).std().fillna(0.0)


def reorder_table(forecast: pd.DataFrame, err_std: pd.Series, on_hand: pd.Series | dict | None = None,
                  lead_time: int = 7, service_level: float = 0.95, review_days: int = 7) -> pd.DataFrame:
    """One row per SKU.

    `forecast` holds next-week units per SKU (column `forecast`); `err_std` is the std of
    weekly forecast error. Demand is spread evenly over the week.

    safety_stock  = z * sigma_weekly_error * sqrt(lead_time / 7)
    reorder_point = mean_daily_forecast * lead_time + safety_stock
    out_buffer    = z * sigma_weekly_error * sqrt((lead_time + review_days) / 7)
    order_up_to   = mean_daily_forecast * (lead_time + review_days) + out_buffer
    reorder_qty   = max(0, order_up_to - on_hand), rounded up
    at_risk       = on_hand < reorder_point
    """
    z = z_score(service_level)
    daily = forecast.groupby("sku")["forecast"].sum() / 7
    t = pd.DataFrame({"avg_daily_forecast": daily})
    t["error_std_week"] = err_std.reindex(t.index).fillna(0.0)
    t["safety_stock"] = z * t["error_std_week"] * np.sqrt(lead_time / 7)
    t["reorder_point"] = t["avg_daily_forecast"] * lead_time + t["safety_stock"]
    if on_hand is None:
        on_hand = 0.0
    if np.isscalar(on_hand):
        oh = pd.Series(float(on_hand), index=t.index)
    else:
        oh = pd.Series(on_hand, dtype=float)
    t["on_hand"] = oh.reindex(t.index).fillna(0.0).clip(lower=0)
    out_buffer = z * t["error_std_week"] * np.sqrt((lead_time + review_days) / 7)
    order_up_to = t["avg_daily_forecast"] * (lead_time + review_days) + out_buffer
    t["reorder_qty"] = np.ceil((order_up_to - t["on_hand"]).clip(lower=0)).astype(int)
    t["at_risk"] = t["on_hand"] < t["reorder_point"]
    t["days_of_cover"] = np.where(t["avg_daily_forecast"] > 0,
                                  t["on_hand"] / t["avg_daily_forecast"].replace(0, np.nan), np.inf)
    return t.reset_index()
