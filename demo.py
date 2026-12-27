"""Forecast hourly recorded NYC yellow-taxi pickups; not ride requests."""
import argparse
import csv
import hashlib
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

HOUR = timedelta(hours=1)
WEEK = 168
PICKUP = "tpep_pickup_datetime"


def local_time(value):
    dt = datetime.fromisoformat(value.strip())
    if dt.tzinfo is not None:
        raise ValueError("Expected timezone-naive NYC local wall-clock time")
    return dt


def hour_count(start, end):
    return (end - start) // HOUR


def validate_window(start, split, end):
    if any(t != t.replace(minute=0, second=0, microsecond=0) for t in (start, split, end)):
        raise ValueError("Window endpoints must be whole local hours.")
    if not start < split < end or hour_count(start, split) < WEEK:
        raise ValueError("Require start < split < end and at least 168 training hours.")
    if hour_count(start, end) > 366 * 24:
        raise ValueError("Use a window of at most 366 days for this MVP.")


def csv_pickups(file):
    reader = csv.DictReader(file)
    names = {name.lower(): name for name in reader.fieldnames or []}
    if PICKUP not in names:
        raise ValueError(f"CSV needs the yellow-taxi column {PICKUP} (case insensitive).")
    for row in reader:
        yield row[names[PICKUP]]


def sample_pickups(start, end, seed=12):
    """Generate fabricated pickup rows with stable weekly patterns and noisy counts."""
    rng = random.Random(seed)
    for i in range(hour_count(start, end)):
        dt = start + i * HOUR
        h = dt.hour
        morning = 32 * math.exp(-((h - 9) / 2.6) ** 2)
        evening = 41 * math.exp(-((h - 18) / 3.0) ** 2)
        level = 12 + morning + evening
        if dt.weekday() >= 5:
            level = 14 + 24 * math.exp(-((h - 15) / 5.0) ** 2)
        count = max(0, round(level + rng.gauss(0, 6)))
        yield from (dt.isoformat() for _ in range(count))


def aggregate(pickups, start, end):
    """Fixed full-hour grid; zero means no observed pickup rows in that hour."""
    counts = [0] * hour_count(start, end)
    audit = Counter(rows=0, invalid=0, outside=0, accepted=0)
    for value in pickups:
        audit["rows"] += 1
        try:
            if not value or len(value.strip()) < 13:
                raise ValueError("Missing time of day")
            dt = local_time(value)
        except (ValueError, TypeError, AttributeError):
            audit["invalid"] += 1
            continue
        if start <= dt < end:
            counts[hour_count(start, dt)] += 1
            audit["accepted"] += 1
        else:
            audit["outside"] += 1
    return counts, audit


def slot(dt):
    return dt.weekday(), dt.hour


def fit_profile(start, train):
    groups = defaultdict(list)
    for i, count in enumerate(train):
        groups[slot(start + i * HOUR)].append(count)
    if len(groups) != WEEK:
        raise ValueError("Training must cover every weekday-hour slot.")
    return {key: sum(values) / len(values) for key, values in groups.items()}


def metrics(actual, predicted):
    if not actual or len(actual) != len(predicted):
        raise ValueError("Need equally sized, nonempty actual/predicted sequences.")
    errors = [a - p for a, p in zip(actual, predicted)]
    return dict(mae=sum(map(abs, errors)) / len(errors),
                rmse=math.sqrt(sum(e * e for e in errors) / len(errors)),
                wape=sum(map(abs, errors)) / sum(actual) if sum(actual) else None)


def evaluate(start, split, counts):
    n = hour_count(start, split)
    if not WEEK <= n < len(counts) or not sum(counts[:n]) or not sum(counts[n:]):
        raise ValueError("Need 168+ training hours and nonzero pickup counts in each period.")
    profile = fit_profile(start, counts[:n])
    actual = counts[n:]
    model = [profile[slot(start + i * HOUR)] for i in range(n, len(counts))]
    # Rolling one-hour-ahead baseline: prior week's observation is already known.
    naive = [counts[i - WEEK] for i in range(n, len(counts))]
    return actual, model, naive, metrics(actual, model), metrics(actual, naive)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--sample", action="store_true", help="Synthetic pickups (default)")
    source.add_argument("--csv", type=Path, help="Local complete TLC yellow-taxi CSV export")
    p.add_argument("--start", help="Inclusive local hour")
    p.add_argument("--split", help="First test hour")
    p.add_argument("--end", help="Exclusive local hour")
    args = p.parse_args()
    try:
        if args.csv and not all((args.start, args.split, args.end)):
            raise ValueError("For a real CSV, explicitly provide its complete start, split, and end window.")
        start, split, end = map(local_time, (args.start or "2024-01-08", args.split or "2024-02-12", args.end or "2024-02-26"))
        validate_window(start, split, end)
        if args.csv:
            with args.csv.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            with args.csv.open(encoding="utf-8-sig", newline="") as file:
                counts, audit = aggregate(csv_pickups(file), start, end)
            provenance = f"User-supplied TLC-format CSV: {args.csv.resolve()}\nSHA256: {digest} (origin/completeness not verified)"
        else:
            counts, audit = aggregate(sample_pickups(start, end), start, end)
            provenance = "SYNTHETIC yellow-taxi-like pickups (seed=12; no real trips)"
        actual, model, naive, m, b = evaluate(start, split, counts)
    except (OSError, ValueError, OverflowError, csv.Error) as exc:
        p.exit(2, f"Error: {exc}\n")
    n = hour_count(start, split)
    print(provenance)
    print(f"Hourly window [{start}, {end}); split {split} (NYC local wall clock)")
    print(f"Train: {n} hours, {sum(counts[:n])} pickups; test: {len(actual)} hours, {sum(actual)} pickups")
    print(f"Row audit: {dict(audit)}; zero-count hours: {counts.count(0)} (verify source completeness)")
    print("Predictor                   MAE    RMSE    WAPE")
    for label, score in (("Prior-week naive", b), ("Train weekday/hour mean", m)):
        print(f"{label:<25} {score['mae']:>6.2f} {score['rmse']:>7.2f} {score['wape']:>7.1%}")
    if b["mae"]:
        print(f"MAE change vs naive: {(m['mae']/b['mae'] - 1):+.1%} (negative is better)")
    print("First test day, every 3h (bars = observed pickups; scaled to day peak):")
    peak = max(1, max(actual[:24]))
    print("Hour             Actual Profile Naive | actual count bar")
    for i in range(0, min(24, len(actual)), 3):
        print(f"{split + i * HOUR:%Y-%m-%d %H}  {actual[i]:>5} {model[i]:>7.1f} {naive[i]:>5} | {'#' * round(20*actual[i]/peak)}")
    print("Recorded pickups proxy for service volume, not unmet demand or Uber ground truth.")


if __name__ == "__main__":
    main()
