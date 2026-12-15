# Neural Volatility Surface Forecaster

**Can a neural network forecast how the S&P 500 volatility surface moves tomorrow?** This project continues [implied-vol-surface](https://github.com/tomasalarcon10/implied-vol-surface), which built one day's surface from option chains. Here the question is the next day.

Every day from 2016 to 2026, three models forecast tomorrow's implied volatility at five maturities (9 days, 30 days, 3, 6 and 12 months) and tomorrow's tail skew:

1. **A neural network:** an ensemble of small feed-forward nets on a 22-day window.
2. **A HAR model:** a heterogeneous autoregression, the standard volatility benchmark.
3. **A random walk:** tomorrow equals today.

All numbers come from `outputs/metrics.json`.

![Volatility term structure history](outputs/charts/surface_history_3d.png)

## Answer

The test period is 4 January 2016 to 14 December 2026: 2,697 daily forecasts, each made with models refit every January on past data only.

1. **Tomorrow's surface is mostly today's surface.**
   - A typical daily move is 13.1% of the 9-day level and 2.5% of the 1-year level, in log terms.
   - On average no model removes more than about 3% of the random walk's squared error.
   - For the 30-day VIX, the typical miss is about 2 vol points for all three models: 1.98 for the random walk, 1.99 for HAR and 2.05 for the network.
2. **The short end is slightly predictable, and HAR captures it.**
   - At 9 days, HAR removes 3.1% of the random walk's squared error. The difference is significant (Diebold-Mariano t = -2.54).
   - It gets the direction of tomorrow's move right 57% of the time, because short-dated volatility mean-reverts after spikes.
   - From 3 months out, HAR is no better than a random walk.
3. **The neural network does not beat the simple models.**
   - Its out-of-sample R² against the random walk runs from +1.1% at 9 days to -1.9% at 6 months.
   - It is significantly worse than HAR at most maturities: DM t-statistics from 1.30 to 2.25 against HAR.
   - The training procedure chose the strongest regularization offered in every year. In other words, the data pushed the network towards predicting almost no change.
   - The one place it helps is the short end on stressed days (VIX at 25 or more, 379 days): R² 4.9% at 9 days, against 3.4% for HAR.
4. **In crises everybody trails the jumps.**
   - In 2020 both models did worse than the random walk: R² -11.7% for HAR and -7.4% for the network.
   - The jumps in March 2020 were news. No pattern in past volatility announced them.
   - In quieter years HAR gains 3% to 7%.

| Series | Random walk RMSE (log change) | HAR R² vs RW (DM t) | Network R² vs RW (DM t) | HAR R², VIX ≥ 25 | Network R², VIX ≥ 25 | HAR direction hit | Network direction hit |
|---|---|---|---|---|---|---|---|
| 9 days | 13.13% | 3.1% (-2.54) | 1.1% (-1.33) | 3.4% | 4.9% | 57% | 56% |
| 30 days | 8.18% | 1.1% (-0.93) | -1.1% (0.69) | 1.5% | -2.5% | 55% | 54% |
| 3 months | 5.09% | 0.3% (-0.23) | -0.9% (0.57) | 0.2% | -0.6% | 55% | 53% |
| 6 months | 3.62% | -0.0% (0.02) | -1.9% (1.29) | -0.2% | -1.3% | 54% | 52% |
| 1 year | 2.51% | 0.4% (-0.31) | -1.4% (1.07) | 0.8% | -0.3% | 53% | 51% |
| SKEW | 2.56% | -2.9% (1.35) | -0.2% (0.18) | 2.1% | -2.0% | 55% | 52% |

*R² vs RW is 1 minus the model's squared error over the random walk's. DM t is the Diebold-Mariano statistic on squared errors with Newey-West variance; negative values favour the model.*

![R² vs random walk](outputs/charts/r2_vs_random_walk.png)

![R² by year](outputs/charts/r2_by_year.png)

![COVID forecasts](outputs/charts/covid_forecasts.png)

## Data

- **What would be ideal, and why it is not used.** The ideal data would be a daily history of full S&P 500 option chains. That history is sold commercially (OptionMetrics, Cboe DataShop), and Yahoo Finance only serves the current chain, the one used in project 47.
- **What is used instead.** The surface is observed through Cboe's volatility indices, which Cboe computes every day from S&P 500 option prices across strikes:
  - **Term structure:** VIX9D, VIX, VIX3M, VIX6M and VIX1Y, the model-free implied volatility at 9 days, 30 days, 3 months, 6 months and 1 year.
  - **Smile:** the Cboe SKEW index, which measures the price of far out-of-the-money puts, the tail of the smile.
- **Coverage.** The data are daily closes from Yahoo Finance, with SPY for realized volatility. The sample runs from January 2011, when VIX9D starts, to December 2026, 3,947 days with all six series.

## Method

- **Target.** Tomorrow's change in the log of each of the six series.
- **Network inputs.** There are 144 inputs, all known at the close of day t:
  - the last 22 daily log changes of each series;
  - each series' distance from its one-year average;
  - the last five SPY returns;
  - the one-month realized volatility of SPY.
- **Neural network.**
  - Three feed-forward nets with 32 and 16 ReLU units, trained with Adam, early stopping and an L2 penalty. Their forecasts are averaged.
  - The penalty (0.001, 0.1, 1 or 10) is chosen each year on the last 20% of the training data, held out in time order.
  - Inputs and targets are standardized with training-sample statistics.
- **HAR** (Corsi, 2009). For each series, tomorrow's log level is regressed on today's level and its 5-day and 22-day averages.
- **Walk-forward.**
  - For each year from 2016 to 2026, both models are fitted on all days before 1 January of that year.
  - They then forecast each day of that year from data up to the day before.
  - The first five years (2011-2015) are training only.

## Checks

- `tests/test_forecast.py` (pytest, 5 tests):
  - the features do not change when future data change;
  - HAR recovers a known autoregression;
  - the vectorized network forecast equals the step-by-step one;
  - the Diebold-Mariano sign is correct;
  - the headline claims match `outputs/metrics.json`.
- `tests/parity_test.js` (Node + Playwright) checks that `app/engine.js` rebuilds, from the raw daily levels and the exported model weights:
  - the features;
  - the HAR forecasts;
  - the network forecasts.

  It covers 68 test days, 1,536 values, with a worst gap of 5.3e-15. It then opens the app in Chromium, moves the date slider and checks the network forecast shown.

## Limits

- **Proxies, not the full surface.** The Cboe indices are a summary: five points on the term structure plus one skew number. A daily history of full chains could reveal patterns in the smile that this data cannot.
- **A deliberately small network.** It is a feed-forward net on a fixed window, sized to train in seconds. Recurrent or attention models could be tried. However, the result that the regularization always went to its maximum suggests the limit is the signal in the data, not the model's capacity.
- **Statistical accuracy only.** Forecasts are judged on statistical error. Whether a small gain at the short end pays for trading costs in VIX futures or options was not tested.
- This is research, not investment advice.

## Run it

```bash
pip install -r requirements.txt
python src/fetch.py               # Cboe indices and SPY into data/raw (not committed; under a minute)
python src/run.py                 # walk-forward fits, metrics, charts, app (under a minute)
python -m pytest -q tests
python -m playwright install chromium && node tests/parity_test.js
python src/video.py               # optional: outputs/demo.mp4 (needs ffmpeg)
```

The interactive app is `outputs/vol_forecaster.html`, a single file that you open in a browser. Pick any day from 2016 to 2026 and it shows:

- today's and tomorrow's term structure;
- the HAR and network forecasts, computed in the browser from the exported models;
- each model's full out-of-sample record.

| Path | What it holds |
|---|---|
| `src/fetch.py` | Yahoo Finance download of the Cboe indices and SPY |
| `src/forecast.py` | Features, HAR, network ensemble with penalty selection, forecasting functions, Diebold-Mariano test |
| `src/run.py` | Walk-forward loop, metrics, app build |
| `src/charts.py` | Plotly charts (PNG and HTML in `outputs/charts`) |
| `app/engine.js`, `app/index.html` | JavaScript twin of the features and both models, and the app page |
| `outputs/` | Metrics, every fitted model (in `app_data.json`), predictions, app, charts, demo video |

## Development process and use of AI

I built this with Claude (Anthropic) as a pair programmer. I chose the question as the follow-up to project 47, and I ran the data download on my own computer. Claude helped write:

- the walk-forward pipeline;
- the network and HAR code;
- the JavaScript twin;
- the tests, the charts and the demo video.

Two choices came from the results:

- **A principled penalty search.** The first network, with a light penalty, was clearly worse than a random walk. Rather than tune it on the test years, a penalty search on held-out training data was added, and the README reports where that search landed.
- **Reporting the null result.** The finding that a simple HAR beats the network is stated as it is.

## Sources

- Cboe volatility indices (VIX9D, VIX, VIX3M, VIX6M, VIX1Y) and SKEW: https://www.cboe.com/tradable_products/vix/ (data via Yahoo Finance and yfinance, https://github.com/ranaroussi/yfinance)
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. Journal of Financial Econometrics 7(2).
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. Journal of Business and Economic Statistics 13(3).
- Goncalves, S. and Guidolin, M. (2006). Predictable dynamics in the S&P 500 index options implied volatility surface. Journal of Business 79(3).
- Campbell, J. Y. and Thompson, S. B. (2008). Predicting excess stock returns out of sample. Review of Financial Studies 21(4).
- scikit-learn MLPRegressor: https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html
