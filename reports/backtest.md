# Backtest results

Weekly units per SKU, one-week-ahead forecasts, 50 SKUs (top by volume). Rolling origin: 12 validation weeks (2011-06-20 to 2011-09-11) used only to choose each SKU's model, then 12 test weeks (2011-09-12 to 2011-12-04) used for every number below.
Models are refit at every origin using earlier weeks only.

## Weekly grain (primary)

| Model | Test WAPE | Test bias | Test MASE | Validation WAPE |
|---|---|---|---|---|
| tsb | 51.1% | -7.4% | 0.71 | 58.9% |
| ensemble | 53.2% | +1.5% | 0.72 | 64.0% |
| ets_damped | 53.9% | -0.7% | 0.74 | 68.5% |
| ma4 | 54.8% | -4.9% | 0.77 | 63.2% |
| selected per SKU (validation) | 56.3% | +1.8% | 0.75 | 55.1% |
| gbm | 59.1% | +12.6% | 0.79 | 68.2% |
| seasonal_naive | 99.1% | +50.1% | 1.23 | 95.5% |

WAPE = sum of absolute errors / sum of actual units (pooled over SKUs). Bias = (forecast - actual) / actual; positive means over-forecasting. MASE = mean over SKUs of test MAE divided by that SKU's in-sample seasonal-naive MAE (same week last year, history before 2011-09-12); below 1 beats the baseline's in-sample error.

The last row is the per-SKU pick: each SKU's model was chosen on the validation weeks and scored on the later test weeks, so it is not optimistic (its validation WAPE is, by construction). SKUs assigned to each model: ma4 11, tsb 10, gbm 9, ets_damped 9, ensemble 8, seasonal_naive 3.

Planning model: `tsb` has the lowest validation WAPE of the single models, so it drives the next-week forecast and the reorder table for every SKU.

## Daily grain (secondary view)

Same SKUs, 7-day-ahead daily forecasts over the last 12 weeks. MASE is scaled by the in-sample same-weekday naive.

| Model | WAPE | Bias | MASE |
|---|---|---|---|
| holt_winters | 90.2% | -4.1% | 0.72 |
| gbm | 100.3% | +16.2% | 0.78 |
| seasonal_naive | 112.3% | -1.4% | 0.90 |

Daily demand for one SKU is dominated by a few large orders, which is why the weekly grain is the one used for planning.
