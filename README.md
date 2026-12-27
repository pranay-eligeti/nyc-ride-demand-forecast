# NYC ride demand forecast

**Question:** how many yellow-taxi pickups will each Manhattan taxi zone record in a given hour, one
hour and one day ahead, and how much does a learned model improve on naive forecasts?

Use case: the kind of short-horizon forecast used to plan vehicle positioning or staffing.

> Recorded **yellow-taxi pickups are a proxy for observed ride activity**. They are not Uber demand,
> not ride requests, and they miss unmet demand.

## Architecture

```mermaid
flowchart LR
    A[TLC monthly parquet, 12 months] --> C[Hourly counts per Manhattan zone]
    B[TLC zone lookup and shapefile] --> C
    B --> G[Simplified zone polygons]
    C --> D[data/derived + provenance.json]
    G --> D
    D --> E[Calendar, lag and geographic features]
    E --> F[Naive baselines, ridge, gradient boosting]
    F -->|select on Jul-Aug| H[Refit Nov-Aug, test Sep-Oct]
    H --> I[results: metrics, predictions, plots]
    I --> J[Streamlit dashboard with zone map]
```

## Data

| Item | Value |
|---|---|
| Source | [NYC TLC trip record data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page): yellow taxi parquet, zone lookup, zone shapefile |
| Months | 2025-11 to 2026-10 (retrieved 2026-12-27 UTC) |
| Rows read | 46,431,943 |
| Kept (Manhattan, inside the file's month) | 40,223,277; 236 stamped outside the month, the rest picked up elsewhere |
| Committed | 8,760 hours x 69 zones of counts, simplified polygons; SHA-256 and every source URL in `data/derived/provenance.json` |

Raw files (about 0.8 GB) are not committed. No trip-level deduplication or fare/distance filtering is
applied: every recorded pickup counts. Timestamps are New York wall-clock time; the repeated hour on
2025-11-02 and the missing hour on 2026-03-08 are excluded as training targets.

## Method

- **Splits (chronological):** train 2025-11-29 to 2026-06-30 (after four weeks of warm-up),
  validation July and August 2026, test September and October 2026.
- **Selection:** settings chosen by validation MAE, then refit on train plus validation and scored on
  the test months.
- **Leakage control:** at horizon *h* a row for hour *t* reads counts up to *t - h* only (tested by
  overwriting later hours). Both horizons are rolling forecasts over the test period.
- **Features:** hour, weekday, weekend, US federal holiday; zone id, centroid and area; recent and
  weekly lags, rolling means, mean of the five nearest zones and Manhattan total.
- **Baselines:** last value (or same hour yesterday at 24 h), same hour last week, mean of the same
  hour over the previous four weeks.
- **Models:** ridge regression (lag and rolling-mean features only) and histogram gradient boosting
  (all features).
- **Metrics:** MAE and RMSE in pickups per zone-hour, and WAPE = sum of absolute errors / sum of
  actual pickups. WAPE stays defined with zero-pickup hours (11.6% of zone-hours), unlike MAPE.

## Results (test: 61 days, 69 zones)

Reproduce with `python run_experiment.py`; raw output is in [`results/metrics.json`](results/metrics.json).

**One hour ahead**

| Method | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Last value | 16.60 | 29.42 | 23.3% |
| Same hour last week | 13.63 | 26.29 | 19.1% |
| Mean of same hour, 4 weeks | 12.89 | 25.41 | 18.1% |
| Ridge | 10.90 | 19.34 | 15.3% |
| **Gradient boosting** | **9.09** | **16.32** | **12.7%** |

**24 hours ahead**

| Method | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Same hour yesterday | 19.36 | 40.08 | 27.1% |
| Same hour last week | 13.63 | 26.29 | 19.1% |
| Mean of same hour, 4 weeks | 12.89 | 25.41 | 18.1% |
| Ridge | 12.42 | 23.80 | 17.4% |
| **Gradient boosting** | **11.13** | **21.65** | **15.6%** |

Against the best baseline, boosting lowers MAE by 3.80 pickups at 1 h (day-bootstrap 95% interval
2.97 to 4.67) and by 1.76 at 24 h (1.23 to 2.31).

Errors are uneven. In the five busiest zones 1 h WAPE is 10% to 14%; the median zone is about 15%;
8 very low-volume zones exceed 50% and two zones recorded no test pickups (their WAPE is
undefined; the maps draw them at the cap). The models under-forecast
on average (-1.0 pickups per zone-hour at 1 h, -4.2 at 24 h): autumn demand was higher than in the
summer months that precede it.

![Actual versus predicted](results/actual_vs_predicted.png)

![Zone map of demand and error](results/zone_map.png)

## Setup and run

Python 3.11. No keys or accounts. The committed derived data is enough for everything except
rebuilding it.

```bash
pip install -r requirements.txt
python -m unittest discover -v      # offline tests
python run_experiment.py            # 255 s measured here on CPU, with other jobs running
streamlit run app.py                # dashboard
python -I fetch_data.py             # optional: download about 0.8 GB and rebuild data/derived
```

`demo.py` is the original standard-library citywide demo (synthetic by default, `--csv` for a local
export). See [DEMO.md](DEMO.md).

## Trade-offs

- One pooled model for all zones: simple and data-efficient, but low-volume zones get little attention.
- Gradient boosting over a neural sequence or graph model: minutes to train on CPU, and lag features
  already capture most of the structure.
- Absolute-scale losses favour busy zones; that matches WAPE but not a per-zone fairness goal.
- A small hyperparameter grid (three boosting losses, two ridge strengths), not a search.

## Limitations

- The bootstrap resamples days as if independent, so the intervals are probably too narrow.
- One year of data and one two-month test window; no rolling-origin backtest, so seasonal
  generalisation is unproven.
- No weather, events, price, transit disruption or supply information.
- Yellow taxi only: excludes green taxi and app-based (for-hire vehicle) trips.
- Point forecasts only, no prediction intervals.
- Offline batch evaluation. TLC publishes files with a delay of about two months, so this data source
  cannot drive a live forecast.

Data: NYC Taxi and Limousine Commission.
