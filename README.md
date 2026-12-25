# SupplyPulse

Demand forecasting and reorder planning for a product distributor, built on real
wholesale transactions.

For each product a distributor has to guess how much will sell before the next delivery, and
how much extra stock covers the error in that guess. SupplyPulse cleans the transaction
history, forecasts weekly demand for the top 50 products (SKUs), compares six forecasting
methods on weeks they have not seen, and turns the forecast error into safety stock, reorder
points and reorder quantities.

**Result.** On 12 test weeks the chosen method (TSB, made for irregular demand) has a forecast
error (WAPE, total absolute error over total units) of 51.1%. Repeating the same week of last
year gives 99.1%; a plain 4-week average gives 54.8%, so most of the gain is available from a
simple method.

## Data

UCI Machine Learning Repository, "Online Retail II" (dataset 502),
https://doi.org/10.24432/C5CG6D. 1,067,371 invoice lines from a UK online wholesaler,
2009-12-01 to 2011-12-09. Licence: CC BY 4.0. The copy in `data/` is the original converted to
parquet.

## Pipeline

1. `supplypulse/ingest.py` loads the parquet into DuckDB and cleans it in SQL: keeps sale
   lines with positive quantity and price and a product code (five digits plus an optional
   letter suffix; drops POST, M, BANK CHARGES, DOT, gift vouchers, ...). Each cancellation
   (`C` invoice) is matched one-to-one to the most recent earlier sale of the same customer,
   SKU and quantity that no other cancellation has taken, and kept as a negative line on
   that sale's date, booked at the cancellation's time; unmatched cancellations are dropped.
   Result (`make db`): 1,043,186 clean lines, 4,707 SKUs.
2. `supplypulse/features.py` builds daily units for the top 50 SKUs by volume, zero-filled,
   then weekly units (Monday-Sunday, partial weeks dropped). Weekly features: lags 1-4,
   rolling means (4, 8), month. Daily features: lags 7/14/28, rolling means, weekday, month.
   Features for a period use only earlier periods.
3. `supplypulse/forecast.py` is the main backtest, at **weekly grain**, one week ahead,
   refit at every weekly origin on earlier weeks only. Models: seasonal naive (same week last
   year), 4-week moving average, damped-trend exponential smoothing, **TSB** (an
   intermittent-demand method in the Croston family), a global gradient boosting model
   (Poisson loss) and an **ensemble** (mean of exponential smoothing, TSB and boosting).
   The per-SKU model is chosen on 12 validation weeks and scored on the 12 test weeks after
   them. Metrics: WAPE, bias and MASE. `supplypulse/daily.py` keeps the daily-grain
   backtest as a secondary view.
4. `supplypulse/inventory.py`: safety stock = z x weekly forecast-error std x sqrt(lead time / 7);
   reorder point = mean daily forecast x lead time + safety stock; reorder quantity =
   max(0, order-up-to level - on hand). Defaults: 7-day lead time, 95% service level.
5. `app.py`: Streamlit app with a weekly SKU forecast and backtest page (daily view behind a
   checkbox) and a reorder table page (on hand is editable; SKUs below their reorder point
   are flagged).

## Run it

```
make install db backtest test    # or: make all
make app                         # streamlit run app.py
```

## Results

Weekly units, one week ahead, 50 SKUs. Model choice uses the 12 validation weeks
(2011-06-20 to 2011-09-11); every accuracy number is from the 12 test weeks
(2011-09-12 to 2011-12-04). Full output in `reports/backtest.md`.

| Model | Test WAPE | Test bias | Test MASE | Validation WAPE |
|---|---|---|---|---|
| tsb | 51.1% | -7.4% | 0.71 | 58.9% |
| ensemble | 53.2% | +1.5% | 0.72 | 64.0% |
| ets_damped | 53.9% | -0.7% | 0.74 | 68.5% |
| ma4 | 54.8% | -4.9% | 0.77 | 63.2% |
| selected per SKU (validation) | 56.3% | +1.8% | 0.75 | 55.1% |
| gbm | 59.1% | +12.6% | 0.79 | 68.2% |
| seasonal_naive | 99.1% | +50.1% | 1.23 | 95.5% |

MASE is scaled by each SKU's in-sample seasonal-naive error (same week last year), so under 1
beats that baseline. WAPE is pooled over SKUs; bias is positive when over-forecasting.

![test weeks](reports/forecast_vs_actual.png)

Figure: `python make_figure.py`. TSB tracks the level; seasonal naive over-shoots.

What the numbers say:

- TSB has the lowest WAPE of the single models on both the validation and the test weeks, so it is
  the planning model behind the next-week forecast and the reorder table. Choosing it on validation and
  scoring it on test gives 51.1%, versus 99.1% for the seasonal-naive baseline.
- Choosing a model per SKU from 12 weeks of history does not pay off: 56.3% on the test weeks
  against 55.1% on the validation weeks it was picked on. Twelve noisy weeks are too little to
  separate the models SKU by SKU, so the single validated model wins.
- Daily view (secondary), same SKUs and test weeks, 7-day-ahead: Holt-Winters 90.2% WAPE,
  gradient boosting 100.3%, seasonal naive 112.3%. Single-SKU daily demand is dominated by a few
  large orders; the weekly grain is the one a buyer plans at.

Pytest: 21 tests pass (`python -m pytest -q`). The library versions are not
pinned: with newer ones a re-run gave the same TSB and baseline numbers, while the boosting, ensemble and
per-SKU rows moved by up to 0.8 points. The ranking stayed the same.

## Choices made

- The gradient boosting model uses Poisson loss on raw units. A log-units version scored a
  lower daily WAPE but under-forecast heavily, which is the wrong error for stock planning.
- A matched cancellation reverses its sale only from the cancellation's time on, so a forecast
  made before it still sees the sale. Without the matching, two cancelled sales (80,995 and
  74,215 units) would dominate the top SKUs.
- Seasonal naive uses a 52-week period. With only about two years of history this baseline
  copies last year's noise, which is why it scores worst; it is still the reference for MASE.
- Safety stock uses the standard deviation of the planning model's weekly backtest error
  (validation and test weeks) and assumes a fixed lead time. The reorder table spreads the
  next-week forecast evenly over seven days.

## Limits and next steps

- Twelve validation and twelve test weeks are short and the test window is the Q4 peak. A longer
  history would allow yearly seasonality in the models and a more stable per-SKU choice.
- Only the top 50 SKUs; the long tail is much more intermittent and needs the same TSB
  treatment plus a check on how it behaves at low volume.
- Prices, promotions and customer-level effects are not used.
- Lead time variability, order costs and holding costs are not modelled; there is no
  economic order quantity.

## Licence

The code is under the MIT licence. The data in `data/` are under CC BY 4.0 (Chen, D., 2012, Online Retail II,
UCI Machine Learning Repository).

Built with AI coding agents (Claude Code, Jules) under my direction.
