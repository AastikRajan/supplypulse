"""Daily SKU panel and lag features.

Every feature for target day t is built from data up to t - MIN_LAG only, so a
7-day-ahead forecast can be made from one origin without recursive prediction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_LAG = 7
LAGS = (7, 14, 28)
FEATURES = ["lag_7", "lag_14", "lag_28", "roll_mean_7", "roll_mean_28",
            "dow", "month", "sku_code"]


def to_wide(daily: pd.DataFrame) -> pd.DataFrame:
    """Long (sku, date, units) -> dense date x sku frame, missing days filled with 0."""
    wide = daily.pivot_table(index="date", columns="sku", values="units", aggfunc="sum")
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="D")
    return wide.reindex(full).fillna(0.0).rename_axis("date")


def extend(wide: pd.DataFrame, periods: int, step_days: int = 1) -> pd.DataFrame:
    """Append `periods` empty (NaN) future rows so features can be built for them."""
    step = pd.Timedelta(days=step_days)
    idx = pd.date_range(wide.index.min(), wide.index.max() + periods * step, freq=f"{step_days}D")
    return wide.reindex(idx).rename_axis("date")


def to_weekly(wide_daily: pd.DataFrame) -> pd.DataFrame:
    """Weekly units (weeks run Monday-Sunday, indexed by Monday). Partial weeks are dropped."""
    weeks = wide_daily.index.to_period("W-SUN")
    full = wide_daily.groupby(weeks).size() == 7
    weekly = wide_daily.groupby(weeks).sum()[full]
    weekly.index = weekly.index.start_time
    return weekly.rename_axis("date")


def make_features(wide: pd.DataFrame) -> pd.DataFrame:
    """Long feature table with one row per (date, sku). `units` is the target."""
    lagged = {f"lag_{k}": wide.shift(k) for k in LAGS}
    base = wide.shift(MIN_LAG)
    lagged["roll_mean_7"] = base.rolling(7).mean()
    lagged["roll_mean_28"] = base.rolling(28).mean()
    parts = []
    for name, frame in {**lagged, "units": wide}.items():
        parts.append(frame.stack(future_stack=True).rename(name))
    df = pd.concat(parts, axis=1).reset_index()
    df.columns = ["date", "sku", *df.columns[2:]]
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    codes = {s: i for i, s in enumerate(wide.columns)}
    df["sku_code"] = df["sku"].map(codes)
    return df


WEEKLY_FEATURES = ["lag_1", "lag_2", "lag_3", "lag_4", "roll_mean_4", "roll_mean_8",
                   "month", "sku_code"]


def make_weekly_features(wide: pd.DataFrame) -> pd.DataFrame:
    """Weekly feature table. Features for week t use only weeks up to t - 1."""
    frames = {f"lag_{k}": wide.shift(k) for k in (1, 2, 3, 4)}
    past = wide.shift(1)
    frames["roll_mean_4"] = past.rolling(4).mean()
    frames["roll_mean_8"] = past.rolling(8).mean()
    frames["units"] = wide
    df = pd.concat([f.stack(future_stack=True).rename(n) for n, f in frames.items()], axis=1)
    df = df.reset_index()
    df.columns = ["date", "sku", *df.columns[2:]]
    df["month"] = df["date"].dt.month
    df["sku_code"] = df["sku"].map({s: i for i, s in enumerate(wide.columns)})
    return df
