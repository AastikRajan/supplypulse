"""SupplyPulse dashboard: `streamlit run app.py` (after `make backtest`)."""
from pathlib import Path

import pandas as pd
import streamlit as st

from supplypulse import features as F
from supplypulse import forecast, ingest, inventory
from supplypulse import metrics as M

REPORTS = Path(__file__).parent / "reports"
st.set_page_config(page_title="SupplyPulse", layout="wide")

if not (REPORTS / "next_forecast.csv").exists() or not ingest.DB.exists():
    st.error("Run `make db backtest` first to build the database and backtest outputs.")
    st.stop()


@st.cache_data
def load():
    tx = ingest.load_transactions(ingest.DB)
    daily = (tx.groupby(["sku", "date"])["quantity"].sum()
             .reset_index().rename(columns={"quantity": "units"}))
    return (daily, ingest.load_descriptions(),
            pd.read_csv(REPORTS / "weekly_predictions.csv", parse_dates=["date"]),
            pd.read_csv(REPORTS / "summary_weekly.csv"),
            pd.read_csv(REPORTS / "best_model_by_sku.csv"),
            pd.read_csv(REPORTS / "next_forecast.csv", parse_dates=["week"]),
            pd.read_csv(REPORTS / "daily_predictions.csv", parse_dates=["date"]))


daily, desc, preds, summary, best, nxt, dpreds = load()
plan_model = nxt["model"].iloc[0]
page = st.sidebar.radio("Page", ["SKU forecast", "Reorder table"])

if page == "SKU forecast":
    st.title("SKU forecast and backtest (weekly units)")
    skus = sorted(best["sku"])
    sku = st.selectbox("SKU", skus, format_func=lambda s: f"{s}  {desc.get(s, '')}")
    row = best[best.sku == sku].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Planning model", plan_model)
    c2.metric("Model picked on validation", row["model"])
    tw = preds[(preds.sku == sku) & (preds.model == plan_model) & (preds.window == "test")]
    c3.metric("Test WAPE (planning model)", f"{M.wape(tw.actual, tw.pred):.1%}")
    c4.metric("Test bias", f"{M.bias(tw.actual, tw.pred):+.1%}")
    hist = F.to_weekly(F.to_wide(daily[daily.sku == sku]))[sku].tail(40)
    show = st.multiselect("Models to plot", forecast.MODELS, default=[plan_model])
    bt = preds[(preds.sku == sku) & preds.model.isin(show)].pivot_table(
        index="date", columns="model", values="pred")
    f = nxt[nxt.sku == sku].set_index("week")["forecast"].rename("next week")
    st.line_chart(pd.concat([hist.rename("actual"), bt, f], axis=1, sort=True))
    st.subheader("Test-window accuracy, all models (all SKUs pooled)")
    st.dataframe(summary.round(3), hide_index=True)
    if st.checkbox("Show daily view (secondary)"):
        d = dpreds[dpreds.sku == sku].pivot_table(index="date", columns="model", values="pred")
        act = daily[daily.sku == sku].set_index("date")["units"].rename("actual")
        st.line_chart(pd.concat([act.loc[d.index.min():], d], axis=1, sort=True))
else:
    st.title("Reorder table")
    lead = st.sidebar.number_input("Lead time (days)", 1, 60, 7)
    service = st.sidebar.slider("Service level", 0.80, 0.999, 0.95)
    review = st.sidebar.number_input("Review period (days)", 1, 60, 7)
    default = pd.DataFrame({"sku": sorted(best["sku"]), "on_hand": 0})
    st.write("Enter units on hand (edit the column):")
    stock = st.data_editor(default, hide_index=True, disabled=["sku"], width="stretch")
    err = inventory.error_std(preds, plan_model)
    table = inventory.reorder_table(nxt, err, stock.set_index("sku")["on_hand"],
                                    lead, service, review)
    table.insert(1, "description", table["sku"].map(desc))
    st.metric("SKUs at risk of stock-out", int(table["at_risk"].sum()))
    show = table.sort_values(["at_risk", "reorder_qty"], ascending=False).round(1)
    st.dataframe(show.style.apply(
        lambda r: ["background-color: #ffd6d6" if r["at_risk"] else "" for _ in r], axis=1),
        hide_index=True, width="stretch")
