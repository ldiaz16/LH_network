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
    con.execute("DROP TABLE IF EXISTS airport_region")
    con.execute("CREATE TEMP TABLE airport_region (airport VARCHAR, region VARCHAR)")
    con.executemany("INSERT INTO airport_region VALUES (?, ?)", list(airports.items()))


def _load_airport_allowlist_csv(path: Path) -> dict[str, bool]:
    allowlist: dict[str, bool] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            airport = str(row.get("airport") or row.get("iata") or "").strip().upper()
            if len(airport) != 3:
                continue
            allow_value = row.get("allow")
            airport_type = row.get("airport_type") or row.get("type")
            allow: bool | None = None
            if allow_value is not None:
                allow = str(allow_value).strip().lower() in {"1", "true", "yes", "y"}
            elif airport_type:
                airport_type = str(airport_type).strip().lower()
                allow = airport_type in {"commercial", "cargo"}
            if allow is None:
                continue
            allowlist[airport] = allow
    return allowlist


def _register_airport_allowlist(con: duckdb.DuckDBPyConnection, allowlist: dict[str, bool]) -> None:
    con.execute("DROP TABLE IF EXISTS airport_allowlist")
    con.execute("CREATE TEMP TABLE airport_allowlist (airport VARCHAR, allow BOOLEAN)")
    con.executemany(
        "INSERT INTO airport_allowlist VALUES (?, ?)",
        [(airport, allow) for airport, allow in allowlist.items()],
    )


def _load_carrier_scope_csv(path: Path) -> dict[str, bool]:
    scope: dict[str, bool] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            carrier = str(row.get("carrier") or "").strip().upper()
            if not carrier:
                continue
            raw_scope = row.get("scope") or row.get("in_scope") or row.get("allow")
            if raw_scope is None:
                continue
            raw_scope = str(raw_scope).strip().lower()
            if raw_scope in {"exclude", "out", "no", "false", "0", "review"}:
                scope[carrier] = False
            elif raw_scope in {"core", "include", "in", "yes", "true", "1"}:
                scope[carrier] = True
    return scope


def _register_carrier_scope(con: duckdb.DuckDBPyConnection, scope: dict[str, bool]) -> None:
    con.execute("DROP TABLE IF EXISTS carrier_scope")
    con.execute("CREATE TEMP TABLE carrier_scope (carrier VARCHAR, in_scope BOOLEAN)")
    con.executemany(
        "INSERT INTO carrier_scope VALUES (?, ?)",
        [(carrier, in_scope) for carrier, in_scope in scope.items()],
    )


def _build_route_quarter_facts(
    con: duckdb.DuckDBPyConnection,
    *,
    t100_path: Path,
    airports: dict[str, str],
    allowlist: dict[str, bool] | None,
    carrier_scope: dict[str, bool] | None,
) -> None:
    t100_sql_path = str(t100_path).replace("'", "''")
    _register_airport_regions(con, airports)
    if allowlist is not None:
        _register_airport_allowlist(con, allowlist)
        allowlist_select_sql = "COALESCE(ao.allow, FALSE) AND COALESCE(ad.allow, FALSE) AS allowlist_ok"
        allowlist_join_sql = """
      LEFT JOIN airport_allowlist ao ON ao.airport = q.orig
      LEFT JOIN airport_allowlist ad ON ad.airport = q.dest
        """.rstrip()
    else:
        allowlist_select_sql = "TRUE AS allowlist_ok"
        allowlist_join_sql = ""
    if carrier_scope is not None:
        _register_carrier_scope(con, carrier_scope)
        carrier_select_sql = "COALESCE(cs.in_scope, TRUE) AS carrier_in_scope"
        carrier_join_sql = "LEFT JOIN carrier_scope cs ON cs.carrier = q.carrier"
    else:
        carrier_select_sql = "TRUE AS carrier_in_scope"
        carrier_join_sql = ""

    query = f"""
    WITH base AS (
      SELECT
        CAST(year AS INTEGER) AS year,
        CAST(month AS INTEGER) AS month,
        UPPER(TRIM(origin)) AS orig,
        UPPER(TRIM(dest)) AS dest,
        UPPER(TRIM(carrier)) AS carrier,
        CAST(pax AS DOUBLE) AS pax,
        CAST(seats AS DOUBLE) AS seats,
        CAST(departures AS DOUBLE) AS departures
      FROM parquet_scan('{t100_sql_path}')
      WHERE origin IS NOT NULL
        AND dest IS NOT NULL
        AND carrier IS NOT NULL
    ),
    quarterly AS (
      SELECT
        carrier,
        orig,
        dest,
        year,
        CAST(((month - 1) // 3) + 1 AS INTEGER) AS quarter,
        CAST(year * 4 + ((month - 1) // 3) AS INTEGER) AS period_id,
        SUM(pax) AS pax,
        SUM(seats) AS seats,
        SUM(departures) AS departures
      FROM base
      GROUP BY 1,2,3,4,5,6
    ),
    regioned AS (
      SELECT
        q.*,
        COALESCE(ro.region, 'MISSING') AS orig_region,
        COALESCE(rd.region, 'MISSING') AS dest_region,
        {allowlist_select_sql},
        {carrier_select_sql}
      FROM quarterly q
      LEFT JOIN airport_region ro ON ro.airport = q.orig
      LEFT JOIN airport_region rd ON rd.airport = q.dest
      {allowlist_join_sql}
      {carrier_join_sql}
    ),
    metrics AS (
      SELECT
        *,
        CASE
          WHEN seats > 0 THEN pax / seats
          ELSE NULL
        END AS lf_raw
      FROM regioned
    ),
    final AS (
      SELECT
        *,
        CASE
          WHEN lf_raw IS NULL THEN NULL
          WHEN lf_raw < 0 THEN 0
          WHEN lf_raw > 1 THEN 1
          ELSE lf_raw
        END AS lf_capped,
        CASE
          WHEN seats IS NULL OR seats <= 0 THEN 'SEATS_ZERO'
          WHEN lf_raw < 0 THEN 'LF_NEG'
          WHEN lf_raw > 1.2 THEN 'LF_GT_1_2'
          WHEN lf_raw > 1.0 THEN 'LF_GT_1'
          ELSE 'OK'
        END AS lf_flag
      FROM metrics
    ),
    classified AS (
      SELECT
        *,
        CASE
          WHEN orig_region = 'NA' AND dest_region = 'EU' THEN 'NA->EU'
          WHEN orig_region = 'EU' AND dest_region = 'NA' THEN 'EU->NA'
          ELSE NULL
        END AS direction,
        CASE
          WHEN orig_region = 'NA' AND dest_region = 'EU' THEN TRUE
          WHEN orig_region = 'EU' AND dest_region = 'NA' THEN TRUE
          ELSE FALSE
        END AS is_transatlantic,
        CASE
          WHEN orig_region = 'MISSING' OR dest_region = 'MISSING' THEN TRUE
          ELSE FALSE
        END AS is_region_missing
      FROM final
    )
    SELECT
      carrier,
      orig,
      dest,
      year,
      quarter,
      period_id,
      CONCAT(
        CAST(period_id // 4 AS VARCHAR),
        'Q',
        CAST((period_id % 4) + 1 AS VARCHAR)
      ) AS period,
      pax,
      seats,
      departures,
      lf_raw,
      lf_capped,
      lf_flag,
      lf_capped AS lf,
      orig_region,
      dest_region,
      allowlist_ok,
      carrier_in_scope,
      direction,
      is_transatlantic,
      is_region_missing,
      CASE
        WHEN is_transatlantic AND NOT is_region_missing AND allowlist_ok THEN TRUE
        ELSE FALSE
      END AS in_scope_transatlantic,
      orig || '-' || dest AS market,
      LEAST(orig, dest) || '-' || GREATEST(orig, dest) AS market_sorted
    FROM classified
    ORDER BY period_id, carrier, orig, dest
    """.strip()

    con.execute("CREATE OR REPLACE TEMP TABLE route_quarter_facts AS " + query)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build canonical route-quarter facts table.")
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
        dest="airports_json",
        default="IN/Information/airports.json",
        help="Fallback airports JSON for region mapping.",
    )
    parser.add_argument(
        "--airport-allowlist",
        dest="airport_allowlist",
        default="IN/Information/airport_allowlist.csv",
        help="Optional airport allowlist CSV (airport,allow or airport_type).",
    )
    parser.add_argument(
        "--carrier-scope",
        dest="carrier_scope",
        default="IN/Information/carrier_scope.csv",
        help="Optional carrier scope CSV (carrier,scope).",
    )
    parser.add_argument(
        "--out-parquet",
        default="OUT/data/processed/route_quarter_facts.parquet",
        help="Output Parquet path.",
    )
    parser.add_argument(
        "--out-csv",
        default="OUT/outputs/tables/route_quarter_facts.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Skip CSV output.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    args = parser.parse_args()

    t100_path = Path(args.t100_int)
    airport_region_path = Path(args.airport_region)
    airports_json_path = Path(args.airports_json)
    allowlist_path = Path(args.airport_allowlist)
    carrier_scope_path = Path(args.carrier_scope)
    out_parquet = Path(args.out_parquet)
    out_csv = Path(args.out_csv)
    write_csv = not args.no_csv

    if not t100_path.exists():
        raise SystemExit(f"Missing input: {t100_path}")
    if not airport_region_path.exists() and not airports_json_path.exists():
        raise SystemExit(f"Missing input: {airport_region_path} and {airports_json_path}")

    if not args.overwrite:
        if out_parquet.exists():
            raise SystemExit("Output parquet already exists. Re-run with --overwrite to replace it.")
        if write_csv and out_csv.exists():
            raise SystemExit("Output CSV already exists. Re-run with --overwrite to replace it.")

    if args.overwrite:
        if out_parquet.exists():
            out_parquet.unlink()
        if write_csv and out_csv.exists():
            out_csv.unlink()

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    if write_csv:
        out_csv.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    airports: dict[str, str] = {}
    if airport_region_path.exists():
        airports.update(_load_airport_regions_csv(airport_region_path))
    if airports_json_path.exists():
        fallback = _load_airport_regions_json(airports_json_path)
        for key, value in fallback.items():
            airports.setdefault(key, value)
    if not airports:
        raise SystemExit("No airport region mappings loaded.")
    allowlist: dict[str, bool] | None = None
    if allowlist_path.exists():
        allowlist = _load_airport_allowlist_csv(allowlist_path)
        if not allowlist:
            raise SystemExit(f"No allowlist entries loaded from {allowlist_path}")
    carrier_scope: dict[str, bool] | None = None
    if carrier_scope_path.exists():
        carrier_scope = _load_carrier_scope_csv(carrier_scope_path)
        if not carrier_scope:
            raise SystemExit(f"No carrier scope entries loaded from {carrier_scope_path}")
    _build_route_quarter_facts(
        con,
        t100_path=t100_path,
        airports=airports,
        allowlist=allowlist,
        carrier_scope=carrier_scope,
    )

    count = int(con.execute("SELECT COUNT(*) FROM route_quarter_facts").fetchone()[0])
    con.execute("COPY route_quarter_facts TO ? (FORMAT PARQUET)", [str(out_parquet)])
    if write_csv:
        con.execute("COPY route_quarter_facts TO ? (FORMAT CSV, HEADER TRUE)", [str(out_csv)])

    print(f"Wrote {out_parquet} ({count:,} rows)")
    if write_csv:
        print(f"Wrote {out_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
