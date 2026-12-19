#!/usr/bin/env python3
"""TrafficMinds - NYC TLC trip records (Parquet) -> simulator trips CSV.

Takes the taxi trips of one time window in one borough, places every pickup / drop-off zone on
the simulator grid (via data/taxi_zone_centroids.csv) and writes the CSV read by --trips:

    depart,origin_row,origin_col,dest_row,dest_col
    # Manhattan, yellow taxi 2024-01-15 08:00-08:30, grid 26x15, tools/tlc_to_trips.py ...
    0,10,4,3,12

depart = seconds since the start of the window. Row 0 is the northern edge of the borough,
column 0 the western edge. The comment line comes AFTER the header: the simulator only skips
a header on line 1.

    python3 tools/tlc_to_trips.py --input data/raw/yellow_tripdata_2024-01.parquet \
            --date 2024-01-15 --start 08:00 --minutes 60 --borough Manhattan \
            --out data/trips_manhattan_0800.csv
"""
import argparse
import datetime as dt
import math
import os
import shlex
import sys

try:
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
except ImportError as e:
    sys.exit(f"error: {e.name} is not installed (pip install -r tools/requirements.txt)")

# Pickup time column per TLC file type, tried in this order.
PICKUP_COLUMNS = [("tpep_pickup_datetime", "yellow taxi"),
                  ("lpep_pickup_datetime", "green taxi"),
                  ("pickup_datetime", "for-hire vehicle")]
HEADER = "depart,origin_row,origin_col,dest_row,dest_col"


def die(msg):
    sys.exit("error: " + msg)


def parse_args():
    ap = argparse.ArgumentParser(description="NYC TLC trip records -> TrafficMinds trips CSV")
    ap.add_argument("--input", required=True, help="TLC trip file (.parquet)")
    ap.add_argument("--centroids", default="data/taxi_zone_centroids.csv",
                    help="zone centroids from tools/make_zone_centroids.py (default: %(default)s)")
    ap.add_argument("--date", required=True, help="day of the window, YYYY-MM-DD")
    ap.add_argument("--start", default="08:00", help="window start, HH:MM (default: %(default)s)")
    ap.add_argument("--minutes", type=int, default=60, help="window length in minutes (default: %(default)s)")
    ap.add_argument("--borough", default="Manhattan",
                    help='keep trips that start AND end in this borough, or "all" (default: %(default)s)')
    ap.add_argument("--rows", type=int, help="grid rows (default: suggested from the borough's shape)")
    ap.add_argument("--cols", type=int, help="grid columns (default: suggested from the borough's shape)")
    ap.add_argument("--junctions", type=int, default=400,
                    help="about how many junctions the suggested grid has (default: %(default)s)")
    ap.add_argument("--sample", type=float, default=1.0,
                    help="<1 keeps a random fraction of the trips, >1 adds copies with shifted "
                         "departures (default: %(default)s)")
    ap.add_argument("--jitter", type=int, default=60,
                    help="copies made by --sample > 1 depart up to this many seconds earlier or "
                         "later (default: %(default)s)")
    ap.add_argument("--seed", type=int, default=42, help="random seed for --sample (default: %(default)s)")
    ap.add_argument("--out", default="data/trips.csv", help="output trips CSV (default: %(default)s)")
    a = ap.parse_args()

    try:
        a.t0 = dt.datetime.strptime(f"{a.date} {a.start}", "%Y-%m-%d %H:%M")
    except ValueError:
        die(f"--date must look like 2024-01-15 and --start like 08:00 (got '{a.date}' '{a.start}')")
    if a.minutes < 1:
        die("--minutes must be >= 1")
    if a.sample <= 0:
        die("--sample must be > 0")
    if a.jitter < 0:
        die("--jitter must be >= 0")
    if a.junctions < 4:
        die("--junctions must be >= 4")
    for name in ("rows", "cols"):
        v = getattr(a, name)
        if v is not None and v < 1:
            die(f"--{name} must be >= 1")
    return a


def read_tlc(path):
    """Reads only the pickup time and the two zone columns. Returns (DataFrame, file kind)."""
    if not os.path.isfile(path):
        die(f"trip file not found: {path}\n"
            "       download it from https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page")
    try:
        names = pq.ParquetFile(path).schema_arrow.names
    except Exception as e:
        die(f"cannot read {path} as Parquet: {e}")

    lower = {n.lower(): n for n in names}
    time_col = kind = None
    for c, k in PICKUP_COLUMNS:
        if c in lower:
            time_col, kind = lower[c], k
            break
    pu, do = lower.get("pulocationid"), lower.get("dolocationid")
    missing = []
    if time_col is None:
        missing.append("tpep_pickup_datetime or lpep_pickup_datetime")
    if pu is None:
        missing.append("PULocationID")
    if do is None:
        missing.append("DOLocationID")
    if missing:
        die(f"{path} has no {', '.join(missing)} column(s).\n"
            f"       columns found: {', '.join(names)}")

    df = pq.read_table(path, columns=[time_col, pu, do]).to_pandas()
    df.columns = ["pickup", "pu", "do"]
    t = pd.to_datetime(df["pickup"], errors="coerce")
    if getattr(t.dt, "tz", None) is not None:  # TLC times are local; drop a time zone if present
        t = t.dt.tz_convert("America/New_York").dt.tz_localize(None)
    df["pickup"] = t
    df["pu"] = pd.to_numeric(df["pu"], errors="coerce")
    df["do"] = pd.to_numeric(df["do"], errors="coerce")
    return df, kind


def read_centroids(path):
    if not os.path.isfile(path):
        die(f"centroids file not found: {path}\n"
            "       make it once with: python3 tools/make_zone_centroids.py "
            "--shapefile data/raw/taxi_zones.zip")
    z = pd.read_csv(path)
    missing = [c for c in ("location_id", "borough", "x", "y") if c not in z.columns]
    if missing:
        die(f"{path} has no {', '.join(missing)} column(s) (make it with tools/make_zone_centroids.py)")
    z = z.dropna(subset=["location_id", "x", "y"])
    z["location_id"] = z["location_id"].astype(int)
    z["borough"] = z["borough"].astype(str).str.strip()
    return z.set_index("location_id")


def suggest_grid(width, height, rows, cols, target):
    """Fills in rows / cols that were not given so the grid keeps the borough's aspect ratio."""
    aspect = width / height if width > 0 and height > 0 else 1.0  # cols / rows
    if rows is None and cols is None:
        rows = max(1, round(math.sqrt(target / aspect)))
        cols = max(1, round(target / rows))
    elif rows is None:
        rows = max(1, round(cols / aspect))
    elif cols is None:
        cols = max(1, round(rows * aspect))
    return rows, cols


def to_cells(v, lo, span, n):
    """Scales v in [lo, lo+span] onto 0..n-1."""
    if span <= 0 or n == 1:
        return np.zeros(len(v), dtype=np.int64)
    return np.clip(np.rint((v - lo) / span * (n - 1)), 0, n - 1).astype(np.int64)


def apply_sample(trips, sample, jitter, window_s, seed):
    rng = np.random.default_rng(seed)
    if sample == 1.0:
        return trips
    if sample < 1.0:
        return trips[rng.random(len(trips)) < sample]

    def shifted(t):
        t = t.copy()
        t["depart"] = np.clip(t["depart"] + rng.integers(-jitter, jitter + 1, len(t)), 0, window_s - 1)
        return t

    whole, frac = int(sample), sample - int(sample)
    pieces = [trips] + [shifted(trips) for _ in range(whole - 1)]
    if frac > 0:
        pieces.append(shifted(trips[rng.random(len(trips)) < frac]))
    return pd.concat(pieces, ignore_index=True)


def main():
    a = parse_args()
    zones = read_centroids(a.centroids)
    df, kind = read_tlc(a.input)
    n_read = len(df)
    window_s = a.minutes * 60
    t0 = pd.Timestamp(a.t0)
    t1 = t0 + pd.Timedelta(minutes=a.minutes)
    end_label = t1.strftime("%H:%M") if t1.date() == t0.date() else t1.strftime("%Y-%m-%d %H:%M")

    # 1. time window
    w = df[(df["pickup"] >= t0) & (df["pickup"] < t1)]
    n_window = len(w)
    if n_window == 0:
        months = df["pickup"].dropna().dt.to_period("M")
        hint = f" Most trips in this file are from {months.mode().iloc[0]}." if len(months) else ""
        die(f"no trips between {t0:%Y-%m-%d %H:%M} and {end_label} in {a.input}.{hint}")

    # 2. zones with a known position (264 / 265 and empty IDs have none)
    known = w["pu"].isin(zones.index) & w["do"].isin(zones.index)
    n_unknown = int((~known).sum())
    w = w[known].astype({"pu": "int64", "do": "int64"})  # zone IDs may be read as float

    # 3. borough: both ends inside it
    boroughs = sorted(zones["borough"].unique())
    if a.borough.lower() == "all":
        bz = zones
        borough_name = "All boroughs"
    else:
        bz = zones[zones["borough"].str.lower() == a.borough.lower()]
        if bz.empty:
            die(f"unknown borough '{a.borough}'. Choose one of: {', '.join(boroughs)}, or all")
        borough_name = bz["borough"].iloc[0]
    w = w[w["pu"].isin(bz.index) & w["do"].isin(bz.index)]
    n_borough = len(w)
    if n_borough == 0:
        die(f"none of the {n_window} trips in the window start and end in {borough_name}")

    # 4. grid from the bounding box of the borough's zone centroids (all its zones, so the
    #    mapping does not depend on the window)
    xmin, xmax = bz["x"].min(), bz["x"].max()
    ymin, ymax = bz["y"].min(), bz["y"].max()
    rows, cols = suggest_grid(xmax - xmin, ymax - ymin, a.rows, a.cols, a.junctions)
    suggested = a.rows is None or a.cols is None

    ox, oy = zones.loc[w["pu"], "x"].to_numpy(), zones.loc[w["pu"], "y"].to_numpy()
    dx, dy = zones.loc[w["do"], "x"].to_numpy(), zones.loc[w["do"], "y"].to_numpy()
    trips = pd.DataFrame({
        "depart": np.floor((w["pickup"] - t0).dt.total_seconds().to_numpy()).astype(np.int64),
        "origin_row": to_cells(ymax - oy, 0.0, ymax - ymin, rows),   # north = row 0
        "origin_col": to_cells(ox, xmin, xmax - xmin, cols),         # west  = col 0
        "dest_row": to_cells(ymax - dy, 0.0, ymax - ymin, rows),
        "dest_col": to_cells(dx, xmin, xmax - xmin, cols),
    })

    # 5. same cell -> the simulator would drop them anyway
    same = (trips["origin_row"] == trips["dest_row"]) & (trips["origin_col"] == trips["dest_col"])
    n_same = int(same.sum())
    trips = trips[~same]
    if trips.empty:
        die(f"every trip starts and ends in the same cell of the {rows}x{cols} grid; use more rows/cols")

    # 6. sample, sort, write
    trips = apply_sample(trips, a.sample, a.jitter, window_s, a.seed)
    if trips.empty:
        die(f"--sample {a.sample} kept no trips; use a larger fraction")
    trips = trips.sort_values(list(trips.columns), kind="mergesort")

    out_dir = os.path.dirname(a.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    comment = (f"# {borough_name}, {kind} {t0:%Y-%m-%d %H:%M}-{end_label}, grid {rows}x{cols}, "
               f"tools/tlc_to_trips.py --input {os.path.basename(a.input)} --sample {a.sample:g} --seed {a.seed}")
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        f.write(HEADER + "\n")
        f.write(comment + "\n")  # after the header: the simulator only skips a header on line 1
        trips.to_csv(f, header=False, index=False, lineterminator="\n")

    # summary
    duration = (a.minutes + 30) * 60
    busiest = trips.groupby(["origin_row", "origin_col"]).size().sort_values(ascending=False).head(5)
    print(f"{kind} trips, {t0:%Y-%m-%d %H:%M}-{end_label}, {borough_name}")
    print(f"  trips read          {n_read:>10,}")
    print(f"  in window           {n_window:>10,}")
    print(f"  unknown zones       {n_unknown:>10,}  (dropped)")
    print(f"  in borough          {n_borough:>10,}")
    print(f"  same cell           {n_same:>10,}  (dropped)")
    if a.sample != 1.0:
        print(f"  after --sample {a.sample:g}  {len(trips):>8,}")
    print(f"  written             {len(trips):>10,}  -> {a.out}")
    print(f"grid {rows} rows x {cols} cols" + (" (suggested from the borough's shape)" if suggested else ""))
    print("busiest origin cells (row, col): " +
          ", ".join(f"({r},{c}) {n}" for (r, c), n in busiest.items()))
    print("run it with:")
    print(f"  ./bin/tm_omp --rows {rows} --cols {cols} --trips {shlex.quote(a.out)} --duration {duration}")
    if cols < 8:
        print(f"  (tm_mpi needs cols >= number of processes: at most {cols} here)")


if __name__ == "__main__":
    main()
