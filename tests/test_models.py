import numpy as np
import pandas as pd

from supplypulse import forecast, metrics as M


def test_tsb_constant_demand_and_zero_demand():
    fit, nxt = forecast.tsb_path(np.full(40, 10.0), 0.3, 0.1)
    assert abs(nxt - 10.0) < 1e-6
    assert forecast.tsb_path(np.zeros(40), 0.3, 0.1)[1] == 0.0


def test_tsb_intermittent_forecast_between_zero_and_size():
    y = np.array([0, 0, 8, 0, 0, 0, 8, 0, 0, 8] * 6, float)
    _, nxt = forecast.tsb_path(y, 0.2, 0.2)
    assert 0 < nxt < 8


def test_metrics_known_values():
    a, p = np.array([10.0, 10.0]), np.array([8.0, 14.0])
    assert np.isclose(M.wape(a, p), 6 / 20)
    assert np.isclose(M.bias(a, p), 2 / 20)
    y = np.arange(20, dtype=float)  # naive lag-1 error is always 1
    assert M.mase_scale(y, 52) == 1.0
    preds = pd.DataFrame({"sku": ["a", "a"], "actual": [4.0, 4.0], "pred": [3.0, 5.0]})
    assert np.isclose(M.mase(preds, pd.Series({"a": 2.0})), 0.5)


def test_ensemble_is_mean_of_members():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2010-01-04", periods=110, freq="7D", name="date")
    wide = pd.DataFrame(rng.poisson(6, (110, 2)).astype(float), index=idx, columns=["a", "b"])
    p = forecast.predict_all(wide.iloc[:100], idx[100])
    expected = sum(p[m] for m in forecast.ENSEMBLE_OF) / len(forecast.ENSEMBLE_OF)
    pd.testing.assert_series_equal(p["ensemble"], expected, check_names=False)
    assert all((p[m] >= 0).all() for m in p)
