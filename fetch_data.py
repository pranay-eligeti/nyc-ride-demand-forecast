"""Download TLC yellow-taxi months and zone files, then write small derived files.

Raw downloads stay under data/raw/ (git-ignored, about 0.9 GB). Needs pyshp
once, to read the official shapefile (pip install pyshp).

    python -I fetch_data.py
"""
import json
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # -I leaves the script folder off the import path

import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from demand import data as D  # noqa: E402

RAW = ROOT / "data" / "raw"
TRIPS, ARCHIVE, SHAPES = RAW / "trips", RAW / "zones_download", RAW / "zones_shapefile"
DERIVED = ROOT / "data" / "derived"
MAX_BYTES = 200_000_000
SHAPE_SUFFIXES = {".shp", ".shx", ".dbf", ".prj"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def download(url, path, log):
    """Fetch once; reuse the file if its recorded hash still matches."""
    entry = log.get(path.name)
    if path.exists() and entry and D.sha256_file(path) == entry["sha256"]:
        return entry
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    request = Request(url, headers={"User-Agent": "nyc-ride-demand-forecast/1.0"})
    with urlopen(request, timeout=300) as response, part.open("wb") as out:
        expected, size = int(response.headers.get("Content-Length", 0)), 0
        while chunk := response.read(1 << 20):
            size += len(chunk)
            if size > MAX_BYTES:
                raise SystemExit(f"{url} is larger than the {MAX_BYTES} byte cap")
            out.write(chunk)
    if expected and size != expected:
        raise SystemExit(f"{url}: got {size} of {expected} bytes")
    part.replace(path)
    log[path.name] = dict(url=url, bytes=size, sha256=D.sha256_file(path), retrieved_utc=now())
    print(f"downloaded {path.name} ({size / 1e6:.1f} MB)")
    time.sleep(1.0)
    return log[path.name]


def extract_shapefile(archive):
    """Copy only the shapefile parts, under fixed names, so no archive path is trusted."""
    SHAPES.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            name = Path(info.filename)
            if name.stem == "taxi_zones" and name.suffix.lower() in SHAPE_SUFFIXES:
                if info.file_size > 50_000_000:
                    raise SystemExit("Unexpectedly large member in the zone archive")
                (SHAPES / f"taxi_zones{name.suffix.lower()}").write_bytes(z.read(info))


def build_zones(lookup):
    import shapefile  # pyshp; only needed here

    wanted = D.manhattan_zone_ids(lookup)
    names = lookup.set_index("LocationID")
    reader = shapefile.Reader(str(SHAPES / "taxi_zones.shp"))
    parts, mismatched = {}, []
    for item in reader.iterShapeRecords():
        record = item.record.as_dict()
        # OBJECTID is the lookup table's key; any disagreement with the shapefile's own
        # LocationID column is recorded in provenance.json.
        zone_id = int(record["OBJECTID"])
        if int(record["LocationID"]) != zone_id:
            mismatched.append(dict(objectid=zone_id, locationid=int(record["LocationID"]),
                                   zone=record["zone"]))
        if zone_id not in wanted:
            continue
        if record["zone"] != names.loc[zone_id, "Zone"]:
            print(f"note: zone {zone_id} name differs: {record['zone']!r} vs lookup")
        bounds = list(item.shape.parts) + [len(item.shape.points)]
        parts[zone_id] = [item.shape.points[a:b] for a, b in zip(bounds, bounds[1:])]
    missing = sorted(set(wanted) - set(parts))
    if missing:
        raise SystemExit(f"Zones without geometry: {missing}")
    zones = [D.zone_record(i, names.loc[i, "Zone"], names.loc[i, "service_zone"], parts[i])
             for i in wanted]
    return zones, mismatched


def main():
    log_path = RAW / "downloads.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    RAW.mkdir(parents=True, exist_ok=True)
    sources = [(D.ZONE_URLS["taxi_zone_lookup.csv"], ARCHIVE / "taxi_zone_lookup.csv"),
               (D.ZONE_URLS["taxi_zones.zip"], ARCHIVE / "taxi_zones.zip")]
    sources += [(D.trip_url(m), TRIPS / f"yellow_tripdata_{m}.parquet") for m in D.MONTHS]
    for url, path in sources:
        download(url, path, log)
        log_path.write_text(json.dumps(log, indent=1))

    lookup = pd.read_csv(ARCHIVE / "taxi_zone_lookup.csv")
    zone_ids = D.manhattan_zone_ids(lookup)
    extract_shapefile(ARCHIVE / "taxi_zones.zip")
    zones, mismatched = build_zones(lookup)

    frames, audits = [], {}
    for month in D.MONTHS:
        table = pq.read_table(TRIPS / f"yellow_tripdata_{month}.parquet",
                              columns=[D.TIME_COLUMN, D.ZONE_COLUMN])
        matrix, audits[month] = D.aggregate_month(
            table[D.TIME_COLUMN].to_numpy(), table[D.ZONE_COLUMN].to_numpy(), month, zone_ids)
        del table
        frame = pd.DataFrame(matrix, columns=[str(i) for i in zone_ids])
        frame.insert(0, "hour", D.hourly_index([month]).strftime("%Y-%m-%d %H:%M:%S"))
        frames.append(frame)
        print(month, audits[month])

    DERIVED.mkdir(parents=True, exist_ok=True)
    hourly = pd.concat(frames, ignore_index=True)
    geo_path = DERIVED / "manhattan_zones.json"
    geo_path.write_text(json.dumps(dict(crs="EPSG:2263 (US feet)", zones=zones),
                                   separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    derived = {
        "hourly_pickups.csv.gz": dict(
            sha256=D.write_csv_gz(hourly, DERIVED / "hourly_pickups.csv.gz"), rows=len(hourly),
            zones=len(zone_ids), pickups=int(hourly.iloc[:, 1:].to_numpy().sum())),
        "manhattan_zones.json": dict(sha256=D.sha256_file(geo_path), rows=len(zones)),
    }
    provenance = dict(
        source="NYC Taxi and Limousine Commission trip record data (yellow taxi), zone lookup and shapefile",
        source_page=D.PAGE,
        query="Monthly parquet files; columns tpep_pickup_datetime, PULocationID; Manhattan zones only",
        retrieved_utc=max(v["retrieved_utc"] for v in log.values()),
        months=D.MONTHS,
        raw_files=[dict(file=name, **{k: v[k] for k in ("url", "bytes", "sha256", "retrieved_utc")})
                   for name, v in sorted(log.items())],
        monthly_audit=audits,
        shapefile_locationid_mismatches=mismatched,
        derived_files=derived,
    )
    (DERIVED / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n",
                                             encoding="utf-8", newline="\n")
    print(json.dumps(derived, indent=1))


if __name__ == "__main__":
    main()
