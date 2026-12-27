"""TLC sources, hourly aggregation, zone geometry and derived-file integrity."""
import gzip
import hashlib
import io
import json

import numpy as np
import pandas as pd

BASE = "https://d37ci6vzurychx.cloudfront.net"
PAGE = "https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page"
MONTHS = [str(p) for p in pd.period_range("2025-11", "2026-10", freq="M")]
TIME_COLUMN = "tpep_pickup_datetime"
ZONE_COLUMN = "PULocationID"
# US daylight saving: the 01:00 hour repeats in November and 02:00 does not exist in March.
DST_HOURS = ("2025-11-02 01:00:00", "2026-03-08 02:00:00")


def trip_url(month):
    return f"{BASE}/trip-data/yellow_tripdata_{month}.parquet"


ZONE_URLS = {"taxi_zones.zip": f"{BASE}/misc/taxi_zones.zip",
             "taxi_zone_lookup.csv": f"{BASE}/misc/taxi_zone_lookup.csv"}


def hourly_index(months=None):
    months = months or MONTHS
    start = pd.Period(months[0], "M").start_time
    end = (pd.Period(months[-1], "M") + 1).start_time
    return pd.date_range(start, end, freq="h", inclusive="left")


def manhattan_zone_ids(lookup):
    needed = {"LocationID", "Borough", "Zone"}
    if not needed.issubset(lookup.columns):
        raise ValueError("Zone lookup needs columns LocationID, Borough, Zone.")
    return sorted(int(i) for i in lookup.loc[lookup["Borough"] == "Manhattan", "LocationID"])


def aggregate_month(times, zones, month, zone_ids):
    """Count pickups per (hour, zone) for one monthly file.

    Returns (matrix of shape hours x zones, audit). Rows stamped outside the
    file's month, with no timestamp, or outside the zone list are counted and dropped.
    """
    period = pd.Period(month, "M")
    hours = hourly_index([month])
    times = np.asarray(times, dtype="datetime64[us]")
    zones = np.asarray(zones, dtype=float)
    start = np.datetime64(period.start_time, "us")
    missing = np.isnat(times)
    inside = ~missing & (times >= start) & (times < np.datetime64((period + 1).start_time, "us"))
    lookup = np.full(max(zone_ids) + 1, -1)
    lookup[zone_ids] = np.arange(len(zone_ids))
    known = np.isfinite(zones) & (zones >= 0) & (zones <= max(zone_ids))
    column = np.where(known, lookup[np.where(known, zones, 0).astype(int)], -1)
    keep = inside & (column >= 0)
    hour = ((times[keep] - start) // np.timedelta64(1, "h")).astype(int)
    flat = np.bincount(hour * len(zone_ids) + column[keep], minlength=len(hours) * len(zone_ids))
    audit = dict(rows=int(len(times)), missing_time=int(missing.sum()),
                 outside_month=int((~missing & ~inside).sum()),
                 other_zone=int((inside & (column < 0)).sum()), kept=int(keep.sum()))
    return flat.reshape(len(hours), len(zone_ids)), audit


def sha256_file(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_csv_gz(frame, path):
    """Byte-reproducible gzip CSV (no timestamp in the header). Returns SHA-256."""
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as handle:
        handle.write(frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    path.write_bytes(buffer.getvalue())
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def load_derived(folder):
    """Committed hourly counts and zones, verified against provenance.json."""
    provenance = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    for name, info in provenance["derived_files"].items():
        if sha256_file(folder / name) != info["sha256"]:
            raise ValueError(f"{name} does not match the hash recorded in provenance.json")
    frame = pd.read_csv(folder / "hourly_pickups.csv.gz", parse_dates=["hour"])
    frame = frame.set_index("hour")
    frame.columns = [int(c) for c in frame.columns]
    zones = {int(z["id"]): z for z in
             json.loads((folder / "manhattan_zones.json").read_text(encoding="utf-8"))["zones"]}
    check_hourly(frame)
    return frame, zones, provenance


def check_hourly(frame):
    if not isinstance(frame.index, pd.DatetimeIndex) or len(frame) < 2:
        raise ValueError("Need an hourly DatetimeIndex.")
    if not (frame.index[1:] - frame.index[:-1] == pd.Timedelta(hours=1)).all():
        raise ValueError("Hours must be contiguous, sorted and unique.")
    values = frame.to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Counts must be finite and non-negative.")


# Geometry (coordinates stay in the shapefile's projected CRS, EPSG:2263, US feet)
def ring_area_centroid(ring):
    x, y = np.asarray(ring, float).T
    cross = x[:-1] * y[1:] - x[1:] * y[:-1]
    area = cross.sum() / 2
    if area == 0:
        return 0.0, float(x.mean()), float(y.mean())
    cx = ((x[:-1] + x[1:]) * cross).sum() / (6 * area)
    cy = ((y[:-1] + y[1:]) * cross).sum() / (6 * area)
    return float(area), float(cx), float(cy)


def simplify(points, tolerance):
    """Douglas-Peucker line simplification (iterative)."""
    points = np.asarray(points, float)
    if len(points) <= 4:
        return points
    keep = np.zeros(len(points), bool)
    keep[[0, -1]] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        segment = points[b] - points[a]
        rel = points[a + 1:b] - points[a]
        length = np.hypot(*segment)
        if length == 0:
            distance = np.hypot(rel[:, 0], rel[:, 1])
        else:
            distance = np.abs(segment[0] * rel[:, 1] - segment[1] * rel[:, 0]) / length
        i = int(distance.argmax())
        if distance[i] > tolerance:
            mid = a + 1 + i
            keep[mid] = True
            stack += [(a, mid), (mid, b)]
    return points[keep]


def zone_record(zone_id, name, service_zone, parts, tolerance=40.0):
    """parts: closed rings. Shapefile outer rings are clockwise, holes counter-clockwise."""
    stats = [ring_area_centroid(r) for r in parts]
    total = sum(s[0] for s in stats)
    if total == 0:
        raise ValueError(f"Zone {zone_id} has zero area.")
    rings = []
    for ring in parts:
        slim = simplify(ring, tolerance)
        if len(slim) >= 4:
            rings.append(np.round(slim).astype(int).tolist())
    return dict(id=int(zone_id), name=name, service_zone=service_zone,
                area_sqmi=round(abs(total) / 27878400.0, 4),
                x=round(sum(a * cx for a, cx, _ in stats) / total),
                y=round(sum(a * cy for a, _, cy in stats) / total),
                rings=rings)


def neighbours(zones, k=5):
    """Ids of the k nearest zones by centroid distance, for each zone."""
    ids = sorted(zones)
    xy = np.array([[zones[i]["x"], zones[i]["y"]] for i in ids], float)
    distance = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    np.fill_diagonal(distance, np.inf)
    k = min(k, len(ids) - 1)
    return {zone: [ids[j] for j in np.argsort(distance[n], kind="stable")[:k]]
            for n, zone in enumerate(ids)}
