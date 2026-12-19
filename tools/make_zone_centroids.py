#!/usr/bin/env python3
"""TrafficMinds - NYC taxi zone shapefile -> zone centroids CSV (run once).

Reads the TLC "Taxi Zone Shapefile" (taxi_zones.zip, or the extracted taxi_zones.shp) with
pyshp and writes one area-weighted centroid per LocationID:

    location_id,zone,borough,x,y

x / y are in the shapefile's own units (feet, NY State Plane Long Island, EPSG:2263): x grows
to the east, y grows to the north. tools/tlc_to_trips.py only needs relative positions, so no
projection library is used.

Some LocationIDs have more than one record (e.g. 56, 103); their pieces are merged, weighted by
area. Zone IDs without a shape (264 / 265 = unknown / outside NYC) are not in the shapefile, so
they are not in the CSV either.

    python3 tools/make_zone_centroids.py --shapefile data/raw/taxi_zones.zip \
            --out data/taxi_zone_centroids.csv
"""
import argparse
import csv
import os
import sys
import tempfile
import zipfile

try:
    import shapefile  # pyshp
except ImportError:
    sys.exit("error: pyshp is not installed (pip install -r tools/requirements.txt)")


def ring_area_centroid(pts):
    """Signed area and centroid of one closed ring (shoelace formula)."""
    a = cx = cy = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i][0], pts[i][1]
        x1, y1 = pts[(i + 1) % n][0], pts[(i + 1) % n][1]
        cross = x0 * y1 - x1 * y0
        a += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    a *= 0.5
    if a == 0.0:
        return 0.0, 0.0, 0.0
    return a, cx / (6.0 * a), cy / (6.0 * a)


def shape_area_centroid(shp):
    """Area and centroid of a (multi-part) polygon.

    Shapefile outer rings are clockwise and holes counter-clockwise, so their signed areas have
    opposite signs: summing signed area x centroid over all rings subtracts the holes.
    """
    pts, parts = shp.points, list(shp.parts) + [len(shp.points)]
    area = mx = my = 0.0
    for k in range(len(parts) - 1):
        ring = pts[parts[k]:parts[k + 1]]
        if len(ring) < 3:
            continue
        a, cx, cy = ring_area_centroid(ring)
        area += a
        mx += a * cx
        my += a * cy
    if area == 0.0:
        if not pts:
            return 0.0, None, None
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]  # degenerate: bounding-box centre
        return 0.0, (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    return abs(area), mx / area, my / area


def find_shp(path, tmpdir):
    """Returns the .shp path: path itself, or the one .shp inside a .zip (extracted to tmpdir)."""
    if not os.path.isfile(path):
        sys.exit(f"error: shapefile not found: {path}\n"
                 "       download taxi_zones.zip from "
                 "https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page")
    if not path.lower().endswith(".zip"):
        return path
    try:
        with zipfile.ZipFile(path) as z:
            shps = [n for n in z.namelist() if n.lower().endswith(".shp") and "__macosx" not in n.lower()]
            if len(shps) != 1:
                sys.exit(f"error: expected one .shp file inside {path}, found {len(shps)}")
            z.extractall(tmpdir)
            return os.path.join(tmpdir, shps[0])
    except zipfile.BadZipFile:
        sys.exit(f"error: {path} is not a valid zip file (download it again?)")


def main():
    ap = argparse.ArgumentParser(description="Taxi zone shapefile -> zone centroids CSV")
    ap.add_argument("--shapefile", default="data/raw/taxi_zones.zip",
                    help="taxi_zones.zip or taxi_zones.shp (default: %(default)s)")
    ap.add_argument("--out", default="data/taxi_zone_centroids.csv", help="output CSV (default: %(default)s)")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        shp_path = find_shp(args.shapefile, tmp)
        try:
            reader = shapefile.Reader(shp_path)
        except Exception as e:  # pyshp raises its own error types
            sys.exit(f"error: cannot read shapefile {shp_path}: {e}")

        names = [f[0] for f in reader.fields[1:]]  # fields[0] is the deletion flag
        lower = {n.lower(): n for n in names}
        missing = [n for n in ("locationid", "zone", "borough") if n not in lower]
        if missing:
            sys.exit(f"error: shapefile has no {', '.join(missing)} attribute(s); found: {', '.join(names)}")
        f_id, f_zone, f_boro = lower["locationid"], lower["zone"], lower["borough"]

        zones = {}  # id -> [area, area*x, area*y, zone, borough]
        for sr in reader.iterShapeRecords():
            rec = sr.record.as_dict()
            try:
                lid = int(rec[f_id])
            except (TypeError, ValueError):
                continue
            area, cx, cy = shape_area_centroid(sr.shape)
            if cx is None:
                continue
            w = area if area > 0 else 1e-9  # a degenerate piece still gets a position
            z = zones.setdefault(lid, [0.0, 0.0, 0.0, str(rec[f_zone]).strip(), str(rec[f_boro]).strip()])
            z[0] += w
            z[1] += w * cx
            z[2] += w * cy

    if not zones:
        sys.exit("error: no zones with a shape found in the shapefile")

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["location_id", "zone", "borough", "x", "y"])
        for lid in sorted(zones):
            a, ax, ay, zone, boro = zones[lid]
            w.writerow([lid, zone, boro, f"{ax / a:.1f}", f"{ay / a:.1f}"])

    by_boro = {}
    for z in zones.values():
        by_boro[z[4]] = by_boro.get(z[4], 0) + 1
    print(f"{len(zones)} zones -> {args.out}")
    print("per borough: " + ", ".join(f"{b} {n}" for b, n in sorted(by_boro.items())))


if __name__ == "__main__":
    main()
