"""Calendar, lag and geographic features with an explicit forecast horizon.

For horizon h, the row for target hour t uses only counts from hours <= t - h.
"""
import numpy as np
import pandas as pd

from .data import check_hourly, neighbours

WARMUP = 672  # four weeks of history before the first usable target hour
US_FEDERAL_HOLIDAYS = pd.to_datetime([
    "2025-11-11", "2025-11-27", "2025-12-25", "2026-01-01", "2026-01-19", "2026-02-16",
    "2026-05-25", "2026-06-19", "2026-07-03", "2026-07-04", "2026-09-07", "2026-10-12",
    "2026-11-11"])
LAGS = {1: (1, 2, 3, 24, 168, 336), 24: (24, 48, 168, 336)}


def shift(values, k):
    """values[t - k] along the time axis; NaN where there is no history."""
    out = np.full(values.shape, np.nan, dtype=np.float32)
    out[k:] = values[:-k]
    return out


def trailing_mean(values, window, horizon):
    """Mean of the `window` hours ending at t - horizon."""
    frame = pd.DataFrame(shift(values, horizon))
    return frame.rolling(window, min_periods=window).mean().to_numpy(np.float32)


def feature_names(horizon):
    return (["zone", "x", "y", "area", "hour", "dow", "weekend", "holiday"]
            + [f"lag{k}" for k in LAGS[horizon]]
            + ["mean24", "mean168", "same_hour_4w", "neighbour_lag", "total_lag"])


def build(frame, zones, horizon=1):
    """X of shape (hours, zones, features) as float32. Early rows contain NaN."""
    if horizon not in LAGS:
        raise ValueError(f"Supported horizons: {sorted(LAGS)}")
    check_hourly(frame)
    ids = list(frame.columns)
    if set(ids) - set(zones):
        raise ValueError("Every count column needs zone metadata.")
    values = frame.to_numpy(np.float32)
    hours, n = values.shape
    near = neighbours({i: zones[i] for i in ids})
    position = {zone: j for j, zone in enumerate(ids)}
    latest = shift(values, horizon)

    def per_zone(column):
        return np.broadcast_to(np.asarray(column, np.float32), (hours, n))

    def per_hour(column):
        return np.broadcast_to(np.asarray(column, np.float32)[:, None], (hours, n))

    index = frame.index
    columns = [
        per_zone(np.arange(n)), per_zone([zones[i]["x"] for i in ids]),
        per_zone([zones[i]["y"] for i in ids]), per_zone([zones[i]["area_sqmi"] for i in ids]),
        per_hour(index.hour), per_hour(index.day_of_week), per_hour(index.day_of_week >= 5),
        per_hour(index.normalize().isin(US_FEDERAL_HOLIDAYS)),
        *[shift(values, k) for k in LAGS[horizon]],
        trailing_mean(values, 24, horizon), trailing_mean(values, 168, horizon),
        sum(shift(values, 168 * w) for w in range(1, 5)) / 4,
        np.stack([latest[:, [position[z] for z in near[i]]].mean(axis=1) for i in ids], axis=1)
        if n > 1 else latest,
        per_hour(latest.sum(axis=1)),
    ]
    return np.stack(columns, axis=-1).astype(np.float32)


def baselines(frame, horizon=1):
    """Naive forecasts, each of shape (hours, zones)."""
    values = frame.to_numpy(np.float32)
    return {
        "last_value" if horizon == 1 else "same_hour_yesterday": shift(values, horizon),
        "same_hour_last_week": shift(values, 168),
        "mean_same_hour_4_weeks": sum(shift(values, 168 * w) for w in range(1, 5)) / 4,
    }
