#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import duckdb


def _load_airport_regions_csv(path: Path) -> dict[str, str]:
    airports: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            airport = str(row.get("airport") or row.get("iata") or "").strip().upper()
            region = str(row.get("region") or "").strip().upper()
            if len(airport) != 3 or region not in {"NA", "EU", "OTHER"}:
                continue
            airports.setdefault(airport, region)
    return airports


def _load_airport_regions_json(path: Path) -> dict[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    airports: dict[str, str] = {}
    for row in data:
        iata = row.get("iata")
        continent = row.get("continent")
        if not iata:
            continue
        iata = str(iata).strip().upper()
        if len(iata) != 3:
            continue
        continent = str(continent or "").strip().upper()
        if continent == "NA":
            region = "NA"
        elif continent == "EU":
            region = "EU"
        else:
            region = "OTHER"
        airports.setdefault(iata, region)
    return airports


def _register_airport_regions(con: duckdb.DuckDBPyConnection, airports: dict[str, str]) -> None:
    con.execute("CREATE TEMP TABLE airport_region (airport VARCHAR, region VARCHAR)")
    con.executemany("INSERT INTO airport_region VALUES (?, ?)", list(airports.items()))


def _build_events_table(
    con: duckdb.DuckDBPyConnection,
    *,
    t100_path: Path,
    carrier: str | None,
    min_dep: int,
    min_pax: int,
    lookback: int,
    persistence: int,
    restart_lookback: int,
) -> None:
    carrier_filter_sql = ""
    params: list[object] = [str(t100_path)]
    if carrier:
        carrier_filter_sql = "AND UPPER(TRIM(carrier)) = ?"
        params.append(carrier.upper())

    if restart_lookback > lookback:
        restart_sum_sql = (
            f"SUM(exists) OVER (PARTITION BY carrier, origin, dest "
            f"ORDER BY period ROWS BETWEEN {restart_lookback} PRECEDING "
            f"AND {lookback + 1} PRECEDING) AS restart_sum"
        )
        restart_sum_alias = "restart_sum"
    else:
        restart_sum_sql = "0 AS restart_sum"
        restart_sum_alias = "0"

    query = f"""
    WITH base AS (
      SELECT
        CAST(year AS INTEGER) AS year,
        CAST(month AS INTEGER) AS month,
        UPPER(TRIM(origin)) AS origin,
        UPPER(TRIM(dest)) AS dest,
        UPPER(TRIM(carrier)) AS carrier,
        CAST(pax AS DOUBLE) AS pax,
        CAST(departures AS DOUBLE) AS departures
      FROM parquet_scan(?)
      WHERE origin IS NOT NULL
        AND dest IS NOT NULL
        {carrier_filter_sql}
    ),
    quarterly AS (
      SELECT
        carrier,
        origin,
        dest,
        year,
        CAST((month - 1) // 3 AS INTEGER) AS quarter_index,
        CAST(year * 4 + ((month - 1) // 3) AS INTEGER) AS period,
        SUM(pax) AS pax,
        SUM(departures) AS departures
      FROM base
      GROUP BY 1,2,3,4,5,6
    ),
    regioned AS (
      SELECT
        q.*,
        ao.region AS origin_region,
        ad.region AS dest_region,
        CASE
          WHEN ao.region = 'NA' AND ad.region = 'EU' THEN 'NA->EU'
          WHEN ao.region = 'EU' AND ad.region = 'NA' THEN 'EU->NA'
          ELSE NULL
        END AS direction
      FROM quarterly q
      LEFT JOIN airport_region ao ON ao.airport = q.origin
      LEFT JOIN airport_region ad ON ad.airport = q.dest
      WHERE direction IS NOT NULL
    ),
    routes AS (
      SELECT DISTINCT carrier, origin, dest, direction FROM regioned
    ),
    period_bounds AS (
      SELECT MIN(period) AS min_period, MAX(period) AS max_period FROM regioned
    ),
    periods AS (
      SELECT * FROM generate_series(
        (SELECT min_period FROM period_bounds),
        (SELECT max_period FROM period_bounds)
      ) AS t(period)
    ),
    series AS (
      SELECT
        r.carrier,
        r.origin,
        r.dest,
        r.direction,
        p.period,
        COALESCE(q.pax, 0) AS pax,
        COALESCE(q.departures, 0) AS departures
      FROM routes r
      CROSS JOIN periods p
      LEFT JOIN regioned q
        ON q.carrier = r.carrier
       AND q.origin = r.origin
       AND q.dest = r.dest
       AND q.period = p.period
    ),
    flags AS (
      SELECT
        *,
        CASE WHEN departures >= {min_dep} AND pax >= {min_pax} THEN 1 ELSE 0 END AS exists
      FROM series
    ),
    windowed AS (
      SELECT
        *,
        COUNT(*) OVER (
          PARTITION BY carrier, origin, dest
          ORDER BY period
          ROWS BETWEEN {lookback} PRECEDING AND 1 PRECEDING
        ) AS history_rows,
        SUM(exists) OVER (
          PARTITION BY carrier, origin, dest
          ORDER BY period
          ROWS BETWEEN {lookback} PRECEDING AND 1 PRECEDING
        ) AS lookback_sum,
        COUNT(*) OVER (
          PARTITION BY carrier, origin, dest
          ORDER BY period
          ROWS BETWEEN 1 FOLLOWING AND {persistence} FOLLOWING
        ) AS forward_rows,
        SUM(exists) OVER (
          PARTITION BY carrier, origin, dest
          ORDER BY period
          ROWS BETWEEN 1 FOLLOWING AND {persistence} FOLLOWING
        ) AS forward_sum,
        MIN(CASE WHEN exists = 1 THEN period END) OVER (
          PARTITION BY carrier, origin, dest
        ) AS first_seen_period_id,
        {restart_sum_sql}
      FROM flags
    ),
    launches AS (
      SELECT
        carrier,
        origin AS orig,
        dest,
        direction,
        period AS launch_period_id,
        first_seen_period_id,
        pax AS pax_evidence,
        departures AS dep_evidence,
        CASE
          WHEN departures >= {min_dep * 2} AND pax >= {min_pax * 2} THEN 'HIGH'
          WHEN departures >= {min_dep} AND pax >= {min_pax} THEN 'MED'
          ELSE 'LOW'
        END AS confidence,
        CASE
          WHEN {restart_sum_alias} > 0 THEN 'RESTART'
          ELSE 'NEW'
        END AS event_type
      FROM windowed
      WHERE exists = 1
        AND history_rows = {lookback}
        AND COALESCE(lookback_sum, 0) = 0
        AND forward_rows = {persistence}
        AND COALESCE(forward_sum, 0) = {persistence}
    )
    SELECT
      carrier,
      orig,
      dest,
      direction,
      CONCAT(
        CAST(launch_period_id // 4 AS VARCHAR),
        'Q',
        CAST((launch_period_id % 4) + 1 AS VARCHAR)
      ) AS launch_period,
      CONCAT(
        CAST(first_seen_period_id // 4 AS VARCHAR),
        'Q',
        CAST((first_seen_period_id % 4) + 1 AS VARCHAR)
      ) AS first_seen_period,
      orig || '-' || dest AS market,
      LEAST(orig, dest) || '-' || GREATEST(orig, dest) AS market_sorted,
      event_type,
      dep_evidence,
      pax_evidence,
      confidence
    FROM launches
    ORDER BY launch_period_id, carrier, orig, dest
    """.strip()

    con.execute("CREATE TEMP TABLE route_launch_events AS " + query, params)


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect new transatlantic route launches.")
    parser.add_argument(
        "--t100-int",
        default="OUT/data/processed/t100_int_min.parquet",
        help="International T100 minimal parquet.",
    )
    parser.add_argument(
        "--airport-region",
        default="IN/Information/airport_region.csv",
        help="Airport region lookup (CSV with airport,region).",
    )
    parser.add_argument(
        "--airports-json",
        "--airports",
        dest="airports_json",
        default="IN/Information/airports.json",
        help="Fallback airports JSON for region mapping.",
    )
    parser.add_argument(
        "--out-csv",
        default="OUT/outputs/tables/route_launch_events.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--out-parquet",
        default="OUT/data/processed/route_launch_events.parquet",
        help="Output Parquet path.",
    )
    parser.add_argument("--min-dep", type=int, default=12, help="Minimum departures per quarter.")
    parser.add_argument("--min-pax", type=int, default=1000, help="Minimum passengers per quarter.")
    parser.add_argument("--lookback", type=int, default=8, help="Lookback window in quarters.")
    parser.add_argument("--persistence", type=int, default=1, help="Forward persistence in quarters.")
    parser.add_argument(
        "--restart-lookback",
        type=int,
        default=32,
        help="Historical window (quarters) to flag restarts.",
    )
    parser.add_argument("--carrier", help="Optional carrier filter (e.g., LH).")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    args = parser.parse_args()

    t100_path = Path(args.t100_int)
    airport_region_path = Path(args.airport_region)
    airports_json_path = Path(args.airports_json)
    out_csv = Path(args.out_csv)
    out_parquet = Path(args.out_parquet)

    if not t100_path.exists():
        raise SystemExit(f"Missing input: {t100_path}")
    if not airport_region_path.exists() and not airports_json_path.exists():
        raise SystemExit(
            f"Missing input: {airport_region_path} and {airports_json_path}"
        )

    if (out_csv.exists() or out_parquet.exists()) and not args.overwrite:
        raise SystemExit("Outputs already exist. Re-run with --overwrite to replace them.")

    if airport_region_path.exists():
        airports = _load_airport_regions_csv(airport_region_path)
    else:
        airports = _load_airport_regions_json(airports_json_path)
    if not airports:
        raise SystemExit("No airports loaded from region lookup.")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    _register_airport_regions(con, airports)
    _build_events_table(
        con,
        t100_path=t100_path,
        carrier=args.carrier,
        min_dep=args.min_dep,
        min_pax=args.min_pax,
        lookback=args.lookback,
        persistence=args.persistence,
        restart_lookback=args.restart_lookback,
    )

    count = int(con.execute("SELECT COUNT(*) FROM route_launch_events").fetchone()[0])
    con.execute("COPY route_launch_events TO ? (FORMAT CSV, HEADER TRUE)", [str(out_csv)])
    con.execute("COPY route_launch_events TO ? (FORMAT PARQUET)", [str(out_parquet)])

    print(f"Wrote {out_csv} ({count:,} rows)")
    print(f"Wrote {out_parquet}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
