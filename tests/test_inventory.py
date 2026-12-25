import numpy as np
import pandas as pd

from supplypulse import inventory


def _fc():
    return pd.DataFrame({"sku": ["a", "b"], "forecast": [70.0, 0.0]})  # units next week


def test_reorder_qty_never_negative():
    err = pd.Series({"a": 3.0, "b": 0.0})
    for on_hand in (0, 50, 10_000):
        t = inventory.reorder_table(_fc(), err, {"a": on_hand, "b": on_hand})
        assert (t["reorder_qty"] >= 0).all()


def test_safety_stock_and_reorder_point():
    err = pd.Series({"a": 4.0, "b": 0.0})
    t = inventory.reorder_table(_fc(), err, {"a": 0, "b": 0}, lead_time=9, service_level=0.95)
    a = t.set_index("sku").loc["a"]
    z = inventory.z_score(0.95)
    assert np.isclose(a["safety_stock"], z * 4.0 * 3.0 / np.sqrt(7))
    assert np.isclose(a["reorder_point"], 90 + a["safety_stock"])


def test_stockout_flag():
    err = pd.Series({"a": 2.0, "b": 0.0})
    t = inventory.reorder_table(_fc(), err, {"a": 1, "b": 1000}).set_index("sku")
    assert t.loc["a", "at_risk"] and not t.loc["b", "at_risk"]
    assert t.loc["b", "reorder_qty"] == 0


def test_higher_service_level_means_more_safety_stock():
    err = pd.Series({"a": 5.0, "b": 1.0})
    lo = inventory.reorder_table(_fc(), err, service_level=0.90)["safety_stock"]
    hi = inventory.reorder_table(_fc(), err, service_level=0.99)["safety_stock"]
    assert (hi[[0]] > lo[[0]]).all()
