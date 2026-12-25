import numpy as np
import pandas as pd

from supplypulse import features as F
from supplypulse import forecast


def _wide(n=120, seed=0, freq="D"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2010-01-04", periods=n, freq=freq, name="date")
    return pd.DataFrame(rng.poisson(5, (n, 3)).astype(float), index=idx, columns=list("abc"))


def test_daily_features_use_only_past_days():
    wide = _wide()
    base = F.make_features(wide)
    t = wide.index[80]
    altered = wide.copy()
    altered.loc[t - pd.Timedelta(days=6):] += 1000  # anything from t-6 on may not matter
    new = F.make_features(altered)
    cols = ["lag_7", "lag_14", "lag_28", "roll_mean_7", "roll_mean_28"]
    pd.testing.assert_frame_equal(base[base.date == t].set_index("sku")[cols],
                                  new[new.date == t].set_index("sku")[cols])


def test_weekly_features_use_only_past_weeks():
    wide = _wide(80, freq="7D")
    base = F.make_weekly_features(wide)
    t = wide.index[50]
    altered = wide.copy()
    altered.loc[t:] += 1000  # week t itself and later must not leak into week t's features
    new = F.make_weekly_features(altered)
    cols = ["lag_1", "lag_2", "lag_3", "lag_4", "roll_mean_4", "roll_mean_8"]
    pd.testing.assert_frame_equal(base[base.date == t].set_index("sku")[cols],
                                  new[new.date == t].set_index("sku")[cols])


def test_weekly_lags_are_correct():
    wide = _wide(80, freq="7D")
    feat = F.make_weekly_features(wide)
    r = feat[(feat.sku == "a") & (feat.date == wide.index[30])].iloc[0]
    assert r["lag_1"] == wide["a"].iloc[29] and r["lag_4"] == wide["a"].iloc[26]


def test_to_weekly_drops_partial_weeks():
    idx = pd.date_range("2011-01-05", "2011-01-26", freq="D")  # Wed .. Wed
    daily = pd.DataFrame({"a": 1.0}, index=idx)
    weekly = F.to_weekly(daily)
    assert list(weekly.index) == [pd.Timestamp("2011-01-10"), pd.Timestamp("2011-01-17")]
    assert (weekly["a"] == 7).all()


def test_forecasts_ignore_the_future():
    """Models see only `hist`; changing any later week cannot change the forecast."""
    wide = _wide(110, freq="7D")
    daily = wide.stack().reset_index()
    daily.columns = ["date", "sku", "quantity"]
    daily["transaction_date"] = daily["date"]
    
    # Run backtest, record predictions
    first = forecast.backtest(daily, val_weeks=4, test_weeks=3)
    
    # Perturb transactions AFTER the first test origin
    origin = wide.index[110 - 7]
    changed = daily.copy()
    changed.loc[changed["transaction_date"] > origin, "quantity"] += 500
    
    second = forecast.backtest(changed, val_weeks=4, test_weeks=3)
    
    pd.testing.assert_frame_equal(
        first[first["date"] <= origin].reset_index(drop=True),
        second[second["date"] <= origin].reset_index(drop=True)
    )


def test_model_selection_uses_validation_only():
    wide = _wide(110, freq="7D")
    daily = wide.stack().reset_index()
    daily.columns = ["date", "sku", "quantity"]
    daily["transaction_date"] = daily["date"]
    preds = forecast.backtest(daily, val_weeks=4, test_weeks=3)
    chosen = forecast.select_models(preds)
    tampered = preds.copy()
    tampered.loc[tampered["window"] == "test", "pred"] = 1e6
    pd.testing.assert_frame_equal(chosen, forecast.select_models(tampered))


def test_late_cancellation_does_not_rewrite_earlier_forecasts():
    """A cancellation booked after an origin cannot change that origin's forecast, but later ones use it."""
    wide = _wide(110, freq="7D")
    daily = wide.stack().reset_index()
    daily.columns = ["date", "sku", "quantity"]
    daily["transaction_date"] = daily["date"]
    first = forecast.backtest(daily, val_weeks=4, test_weeks=3)
    origins = sorted(first["date"].unique())
    o = origins[0]
    sale_day = wide.index[wide.index < o - pd.Timedelta(days=7)][-1]
    cancel = pd.DataFrame({"date": [sale_day], "sku": ["a"], "quantity": [-wide.loc[sale_day, "a"]],
                           "transaction_date": [o + pd.Timedelta(days=3)]})
    second = forecast.backtest(pd.concat([daily, cancel], ignore_index=True), val_weeks=4, test_weeks=3)
    pd.testing.assert_frame_equal(first[first["date"] == o].reset_index(drop=True),
                                  second[second["date"] == o].reset_index(drop=True))
    last = origins[-1]
    before = first[(first["date"] == last) & (first["sku"] == "a")]["pred"].to_numpy()
    after = second[(second["date"] == last) & (second["sku"] == "a")]["pred"].to_numpy()
    assert not np.allclose(before, after)
