"""Figure for the README: weekly test-window forecast vs actual, pooled over the 50 SKUs."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("reports/weekly_predictions.csv", parse_dates=["date"])
t = df[df.window == "test"]
actual = t[t.model == "tsb"].groupby("date").actual.sum()
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(actual.index, actual.values, "k-o", label="actual")
for m, c in [("tsb", "tab:blue"), ("seasonal_naive", "tab:red")]:
    p = t[t.model == m].groupby("date").pred.sum()
    ax.plot(p.index, p.values, "--", color=c, label=m)
ax.set_title("Test weeks, 50 SKUs pooled: weekly units, one week ahead")
ax.set_ylabel("units")
ax.legend()
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig("reports/forecast_vs_actual.png", dpi=120)
