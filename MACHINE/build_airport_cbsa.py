#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import duckdb
from pyproj import Transformer
from shapely.geometry import Point, shape
from shapely.prepared import prep


def _normalize_iata(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip().upper()
    return cleaned or None


def _to_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _find_field(fieldnames: list[str], candidates: list[str]) -> str | None:
    lowered = {name.lower(): name for name in fieldnames}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    return None


def _load_airports(path: Path) -> dict[str, dict[str, float | str | None]]:
    if not path.exists():
        raise FileNotFoundError(f"Airports file not found: {path}")

    airports: dict[str, dict[str, float | str | None]] = {}

    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("Airports JSON must be a list of records.")
        for row in data:
            iata = _normalize_iata(row.get("iata"))
            if not iata:
                continue
            airports[iata] = {
                "country": row.get("iso") or row.get("country"),
                "lat": _to_float(row.get("lat")),
                "lon": _to_float(row.get("lon")),
            }
        return airports

    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("Airports CSV has no header.")
        iata_field = _find_field(reader.fieldnames, ["iata"])
        country_field = _find_field(
            reader.fieldnames,
            ["country", "iso", "iso_country", "country_code", "iso2"],
        )
        lat_field = _find_field(reader.fieldnames, ["lat", "latitude"])
        lon_field = _find_field(reader.fieldnames, ["lon", "longitude", "long"])

        if not iata_field or not country_field or not lat_field or not lon_field:
            raise ValueError(
                "Airports CSV must include iata, country/iso, lat, lon columns."
            )

        for row in reader:
            iata = _normalize_iata(row.get(iata_field))
            if not iata:
                continue
            airports[iata] = {
                "country": row.get(country_field),
                "lat": _to_float(row.get(lat_field)),
                "lon": _to_float(row.get(lon_field)),
            }

    return airports


def _load_cbsa_geojson(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(f"CBSA GeoJSON not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    features = data.get("features", [])
    polygons: list[dict[str, object]] = []
    for feature in features:
        props = feature.get("properties", {}) or {}
        geom = feature.get("geometry")
        if not geom:
            continue
        cbsa_code = props.get("GEOID")
        cbsa_name = props.get("NAME")
        if cbsa_code is None or cbsa_name is None:
            continue
        geometry = shape(geom)
        if geometry.is_empty:
            continue
        polygons.append(
            {
                "cbsa_code": str(cbsa_code),
                "cbsa_name": str(cbsa_name),
                "geom": geometry,
                "prep": prep(geometry),
            }
        )

    return polygons


def _load_airport_universe(con: duckdb.DuckDBPyConnection, dom: Path, intl: Path) -> list[str]:
    rows = con.execute(
        """
        SELECT DISTINCT UPPER(airport) AS iata
        FROM (
            SELECT origin AS airport FROM parquet_scan(?)
            UNION ALL
            SELECT dest AS airport FROM parquet_scan(?)
            UNION ALL
            SELECT origin AS airport FROM parquet_scan(?)
            UNION ALL
            SELECT dest AS airport FROM parquet_scan(?)
        )
        WHERE airport IS NOT NULL AND TRIM(airport) != ''
        """.strip(),
        [str(dom), str(dom), str(intl), str(intl)],
    ).fetchall()
    return [row[0] for row in rows]


def _load_domestic_pax(con: duckdb.DuckDBPyConnection, dom: Path) -> dict[str, float]:
    rows = con.execute(
        """
        SELECT UPPER(airport) AS iata, SUM(COALESCE(pax, 0)) AS pax
        FROM (
            SELECT origin AS airport, pax FROM parquet_scan(?)
            UNION ALL
            SELECT dest AS airport, pax FROM parquet_scan(?)
        )
        WHERE airport IS NOT NULL AND TRIM(airport) != ''
        GROUP BY 1
        """.strip(),
        [str(dom), str(dom)],
    ).fetchall()
    return {row[0]: float(row[1]) for row in rows}


def _load_overrides(path: Path, universe: set[str]) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}

    overrides: dict[str, dict[str, str]] = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return overrides
        iata_field = _find_field(reader.fieldnames, ["iata"])
        code_field = _find_field(reader.fieldnames, ["cbsa_code", "geoid"])
        name_field = _find_field(reader.fieldnames, ["cbsa_name", "name"])
        if not iata_field or not code_field or not name_field:
            return overrides

        for row in reader:
            iata = _normalize_iata(row.get(iata_field))
            if not iata or iata not in universe:
                continue
            overrides[iata] = {
                "cbsa_code": str(row.get(code_field) or "").strip(),
                "cbsa_name": str(row.get(name_field) or "").strip(),
            }

    return overrides


def main() -> int:
    parser = argparse.ArgumentParser(description="Build airport → CBSA mapping.")
    parser.add_argument(
        "--airports",
        default="OUT/data/raw/airports/airports.csv",
        help="Airports CSV/JSON with iata,country,lat,lon.",
    )
    parser.add_argument(
        "--cbsa",
        default="IN/Information/CBSA/cbsa.geojson",
        help="CBSA GeoJSON (EPSG:4269).",
    )
    parser.add_argument(
        "--dom",
        default="OUT/data/processed/t100_dom_min.parquet",
        help="Domestic T100 minimal parquet.",
    )
    parser.add_argument(
        "--int",
        default="OUT/data/processed/t100_int_min.parquet",
        help="International T100 minimal parquet.",
    )
    parser.add_argument(
        "--out",
        default="OUT/data/processed/airport_cbsa.parquet",
        help="Output parquet for airport→CBSA mapping.",
    )
    parser.add_argument(
        "--unmapped",
        default="OUT/outputs/tables/unmapped_airports.csv",
        help="Output CSV for unmapped airports.",
    )
    parser.add_argument(
        "--report",
        default="OUT/outputs/logs/cbsa_mapping_report.txt",
        help="Output text report.",
    )
    parser.add_argument(
        "--overrides",
        default="OUT/data/raw/cbsa/airport_cbsa_overrides.csv",
        help="Optional overrides CSV (iata, cbsa_code, cbsa_name).",
    )
    parser.add_argument(
        "--airports-crs",
        default="EPSG:4326",
        help="CRS of airport coordinates (default EPSG:4326).",
    )
    parser.add_argument(
        "--cbsa-crs",
        default="EPSG:4269",
        help="CRS of CBSA polygons (default EPSG:4269).",
    )
    args = parser.parse_args()

    airports_path = Path(args.airports)
    cbsa_path = Path(args.cbsa)
    dom_path = Path(args.dom)
    int_path = Path(args.int)
    out_path = Path(args.out)
    unmapped_path = Path(args.unmapped)
    report_path = Path(args.report)
    overrides_path = Path(args.overrides)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    unmapped_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    airports = _load_airports(airports_path)
    polygons = _load_cbsa_geojson(cbsa_path)

    con = duckdb.connect(database=":memory:")
    universe = _load_airport_universe(con, dom_path, int_path)
    universe_set = set(universe)

    pax_by_airport = _load_domestic_pax(con, dom_path)

    transformer = Transformer.from_crs(args.airports_crs, args.cbsa_crs, always_xy=True)

    missing_in_reference: list[str] = []
    non_us_airports: list[str] = []
    us_airports: dict[str, dict[str, float | str | None]] = {}

    for iata in universe:
        record = airports.get(iata)
        if not record:
            missing_in_reference.append(iata)
            continue
        country = record.get("country")
        if country != "US":
            non_us_airports.append(iata)
            continue
        us_airports[iata] = record

    us_airports_set = set(us_airports.keys())

    mapped: dict[str, dict[str, object]] = {}
    unmapped: dict[str, dict[str, object]] = {}
    missing_coords = 0

    for iata, record in us_airports.items():
        lat = record.get("lat")
        lon = record.get("lon")
        if lat is None or lon is None:
            missing_coords += 1
            unmapped[iata] = {
                "iata": iata,
                "lat": lat,
                "lon": lon,
                "reason": "missing_coords",
            }
            continue

        x, y = transformer.transform(lon, lat)
        point = Point(x, y)

        match = None
        for poly in polygons:
            if poly["prep"].covers(point):
                match = poly
                break

        if match:
            mapped[iata] = {
                "iata": iata,
                "cbsa_code": match["cbsa_code"],
                "cbsa_name": match["cbsa_name"],
                "source": "polygon",
                "lat": float(lat),
                "lon": float(lon),
            }
        else:
            unmapped[iata] = {
                "iata": iata,
                "lat": float(lat),
                "lon": float(lon),
                "reason": "no_cbsa_match",
            }

    overrides = _load_overrides(overrides_path, us_airports_set)
    override_count = 0
    for iata, override in overrides.items():
        record = us_airports.get(iata)
        lat = record.get("lat") if record else None
        lon = record.get("lon") if record else None
        mapped[iata] = {
            "iata": iata,
            "cbsa_code": override["cbsa_code"],
            "cbsa_name": override["cbsa_name"],
            "source": "override",
            "lat": float(lat) if lat is not None else None,
            "lon": float(lon) if lon is not None else None,
        }
        if iata in unmapped:
            unmapped.pop(iata)
        override_count += 1

    if len(mapped) != len(set(mapped.keys())):
        raise SystemExit("Duplicate IATA detected in mapped output.")

    mapping_rows = [
        (
            row["iata"],
            row["cbsa_code"],
            row["cbsa_name"],
            row["source"],
            row["lat"],
            row["lon"],
        )
        for row in sorted(mapped.values(), key=lambda r: r["iata"])
    ]

    con.execute(
        """
        CREATE TABLE mapping (
            iata VARCHAR,
            cbsa_code VARCHAR,
            cbsa_name VARCHAR,
            source VARCHAR,
            lat DOUBLE,
            lon DOUBLE
        )
        """
    )
    if mapping_rows:
        con.executemany("INSERT INTO mapping VALUES (?, ?, ?, ?, ?, ?)", mapping_rows)
    con.execute("COPY mapping TO ? (FORMAT PARQUET)", [str(out_path)])

    unmapped_rows = []
    for iata, info in unmapped.items():
        pax = pax_by_airport.get(iata, 0.0)
        unmapped_rows.append(
            {
                "iata": iata,
                "lat": info.get("lat"),
                "lon": info.get("lon"),
                "pax": pax,
                "reason": info.get("reason"),
            }
        )

    with unmapped_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["iata", "lat", "lon", "pax", "reason"])
        writer.writeheader()
        for row in sorted(unmapped_rows, key=lambda r: (-r["pax"], r["iata"])):
            writer.writerow(row)

    total_pax = sum(pax_by_airport.get(iata, 0.0) for iata in us_airports_set)
    mapped_pax = sum(pax_by_airport.get(iata, 0.0) for iata in mapped.keys())
    pct_covered = (mapped_pax / total_pax * 100.0) if total_pax else 0.0

    top_unmapped = sorted(unmapped_rows, key=lambda r: (-r["pax"], r["iata"]))[:25]

    with report_path.open("w", encoding="utf-8") as f:
        f.write("CBSA mapping report\n")
        f.write(f"Airports input: {airports_path}\n")
        f.write(f"CBSA GeoJSON: {cbsa_path}\n")
        f.write(f"T100 domestic: {dom_path}\n")
        f.write(f"T100 international: {int_path}\n")
        f.write(f"Airports CRS: {args.airports_crs}\n")
        f.write(f"CBSA CRS: {args.cbsa_crs}\n")
        f.write("\nCounts:\n")
        f.write(f"  airport universe (T100): {len(universe_set)}\n")
        f.write(f"  missing in airports reference: {len(missing_in_reference)}\n")
        f.write(f"  non-US airports excluded: {len(non_us_airports)}\n")
        f.write(f"  US airports in universe: {len(us_airports_set)}\n")
        f.write(f"  US airports missing coords: {missing_coords}\n")
        f.write(f"  mapped (polygon): {len([v for v in mapped.values() if v['source'] == 'polygon'])}\n")
        f.write(f"  mapped (override): {override_count}\n")
        f.write(f"  unmapped: {len(unmapped_rows)}\n")
        f.write("\nCoverage:\n")
        f.write(f"  total domestic pax (US airports): {total_pax:,.0f}\n")
        f.write(f"  mapped domestic pax: {mapped_pax:,.0f}\n")
        f.write(f"  pct covered: {pct_covered:.2f}%\n")
        f.write("\nTop 25 unmapped by pax:\n")
        for row in top_unmapped:
            f.write(f"  {row['iata']}: {row['pax']:,.0f} ({row['reason']})\n")

    print(f"Wrote {out_path}")
    print(f"Wrote {unmapped_path}")
    print(f"Wrote {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
