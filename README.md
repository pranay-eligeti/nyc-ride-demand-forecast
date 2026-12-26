# 12 · Hourly yellow-taxi pickup forecasting

**Interview pitch:** Forecast hourly recorded taxi pickups with a transparent, train-only weekday/hour profile and compare it against a prior-week naive forecaster. This measures completed/recorded service volume as a demand proxy, **not Uber ground truth, latent ride requests, or surge pricing**.

## Architecture

```mermaid
flowchart LR
    A[Seeded synthetic pickup rows] --> C[Timestamp parsing and audit]
    B[Local TLC yellow taxi CSV] --> C
    C --> D[Hourly counts, explicit zero hours]
    D --> E[Earlier train window]
    D --> F[Later actuals]
    E --> G[168 weekday-hour means]
    D --> H[Previous-week observed baseline]
    G --> I[Holdout metrics]
    H --> I
    F --> I
    I --> J[Terminal table and bars]
```

## Setup and run

Python 3.11+; verified on **3.14.6**. Standard library only, no install, credentials, internet or external ML service for the sample. From this directory:

```powershell
python -B demo.py --sample
python -B -m unittest discover -v
```

### Optional real NYC TLC ingestion

The [TLC trip-record data page](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) publishes yellow-taxi records (primarily Parquet); for this dependency-free implementation get a **complete local CSV export** from [NYC Open Data's 2024 Yellow Taxi Trip Data](https://data.nyc.gov/Transportation/2024-Yellow-Taxi-Trip-Data/rwwi-khbc/data), or convert downloaded TLC Parquet externally. Only `tpep_pickup_datetime` is required (header case-insensitive; other columns ignored). No direct Parquet reader by design. Use a narrowly scoped, complete time-window export, not a default limited preview; supply its matching time bounds:

```powershell
python -B demo.py --csv yellow_taxi.csv --start 2024-01-08 --split 2024-02-12 --end 2024-02-26
```

The CLI audits invalid/out-of-window rows, counts accepted rows, prints SHA-256 and absolute input path; user-supplied data provenance and completeness are not independently verified. Timestamp handling is naive NYC-local wall-clock time (no DST adjustment); choose windows not spanning daylight-saving transitions. Ends are exclusive, first split hour belongs to test. At least seven training days, at most a 366-day total window. Real file mode does not silently generate a sample on errors.

The default sample generates artificial trip rows from seed 12 with intentionally stable weekday/hour patterns plus noise; no public records or actual company data are embedded.

## Method and actual test evidence

- Aggregate into contiguous hourly buckets; fill hours without observed rows with zero. A zero is not proof of zero demand. Fit 168 weekday/hour means from the first 5 weeks only. Predict each test hour from the frozen profile; never refit with test counts.
- Baseline: predict each hour from its observed count 168 hours earlier. This is a **rolling one-hour-ahead** evaluation, so after the first test week the baseline can use already-observed test-week counts (never current/future values). It is not an open-loop two-week forecast.
- MAE = mean absolute error (pickups/hour); RMSE = root mean squared error; WAPE = total absolute error / total observed pickups. Lower is better; WAPE undefined for zero total actuals.

Measured default synthetic split: 840 train hours (21,989 pickups), 336 test hours (8,497 pickups), 30,486 accepted rows; 6 zero-count hours.

| Predictor | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Prior-week naive | 6.63 | 8.40 | 26.2% |
| Frozen weekday/hour mean | 5.12 | 6.37 | 20.2% |

Computed MAE change: **−22.9%** versus naive. This is evidence for the synthetic pattern only; no real TLC forecast result is claimed. `evidence.txt` contains actual output, including first-day observed/predicted rows and bars.

**8/8 unittest tests passed**, sample demo exited 0 on Python 3.14.6. Tests cover CSV parsing and missing headers, aggregation/zero fill, known metric values, split constraints, train-only profile, prior-week baseline alignment, seed repeatability, and real-format local CSV CLI and hash with a fabricated fixture. No real TLC file was supplied/downloaded; the real dataset has not been benchmarked here.

## Limitations, cost, tradeoffs

- Citywide totals only; no geographic zones or trip costs. Records represent pickups, not requests, rejected rides, available drivers, or unmet demand. Duplicate trip rows and incomplete CSV exports bias counts; no reliable trip ID is assumed, so rows are not deduplicated. Zero fill makes this especially sensitive to partial files or missing hours.
- No holiday, weather, special-event, season, daylight-saving, trend or uncertainty model. The simple profile may fail on changed demand or new regimes. Real next steps: rolling-origin validation, zone-level data-quality checks, stronger baselines and optionally a fitted tree model only after measuring these on real data.
- $0 marginal service/model charges; CPU only. Stream CSV rows in O(rows) time (one additional sequential pass for file hash); keep O(hours) counts plus 168 profile slots. No dataframe, server, paid API, or heavyweight dependency; CSV export/conversion and complete data availability are the real-data costs/tradeoffs. Terminal bars make comparison visible without a frontend or extra installs.

## 30-second demo

1. Run `python -B demo.py --sample` and identify the synthetic source and 5-week/2-week cutoff.
2. Compare both computed MAEs and show a few actual/profile/naive rows. Explain why a 168-hour lag is a valid rolling baseline.
3. Run `python -B -m unittest discover -v`. State that the optional TLC CSV route is schema-tested, not a measured real-world result or Uber prediction.
