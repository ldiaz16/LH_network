#!/usr/bin/env python3
"""Consolidated route data building scripts.

Subcommands:
    facts      Build canonical route-quarter facts table
    launches   Detect new transatlantic route launches
    outcomes   Build route outcomes table with success labels
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import duckdb


# =============================================================================
# SHARED UTILITIES
# =============================================================================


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


# =============================================================================
# FACTS SUBCOMMAND
# =============================================================================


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


def cmd_facts(args: argparse.Namespace) -> int:
    """Build canonical route-quarter facts table."""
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


# =============================================================================
# LAUNCHES SUBCOMMAND
# =============================================================================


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
    WITH regioned AS (
      SELECT
        UPPER(TRIM(carrier)) AS carrier,
        UPPER(TRIM(orig)) AS origin,
        UPPER(TRIM(dest)) AS dest,
        CAST(period_id AS INTEGER) AS period,
        CAST(pax AS DOUBLE) AS pax,
        CAST(departures AS DOUBLE) AS departures,
        CAST(direction AS VARCHAR) AS direction
      FROM parquet_scan(?)
      WHERE carrier_in_scope
        AND in_scope_transatlantic
        {carrier_filter_sql}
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


def cmd_launches(args: argparse.Namespace) -> int:
    """Detect new transatlantic route launches."""
    t100_path = Path(args.t100_int)
    out_csv = Path(args.out_csv)
    out_parquet = Path(args.out_parquet)

    if not t100_path.exists():
        raise SystemExit(f"Missing input: {t100_path}")

    if (out_csv.exists() or out_parquet.exists()) and not args.overwrite:
        raise SystemExit("Outputs already exist. Re-run with --overwrite to replace them.")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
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


# =============================================================================
# OUTCOMES SUBCOMMAND
# =============================================================================


DEFAULT_LABEL_OK_H2_MIN = 5
DEFAULT_LABEL_OK_LF_MIN = 3
DEFAULT_LABEL_TIER_A_H2 = 6
DEFAULT_LABEL_TIER_A_LF = 4


def _load_config(path: Path) -> tuple[dict[str, object], str, str]:
    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Config JSON is invalid: {path}") from exc
    if not isinstance(data, dict):
        raise SystemExit("Config JSON must be an object.")
    config_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    version = str(data.get("version", "unknown"))
    return data, config_hash, version


def _get_int(config: dict[str, object], key: str, default: int) -> int:
    if key not in config:
        return default
    value = config[key]
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"Config value for {key} must be an integer.") from exc


def _build_outcomes_table(
    con: duckdb.DuckDBPyConnection,
    *,
    facts_path: Path,
    launches_path: Path,
    min_dep: int,
    min_pax: int,
    label_ok_h2_min: int,
    label_ok_lf_min: int,
    label_tier_a_h2: int,
    label_tier_a_lf: int,
    config_hash: str,
    config_version: str,
) -> None:
    facts_literal = str(facts_path).replace("'", "''")
    launches_literal = str(launches_path).replace("'", "''")
    config_hash_literal = config_hash.replace("'", "''")
    config_version_literal = config_version.replace("'", "''")

    query = f"""
    WITH launches AS (
      SELECT
        UPPER(TRIM(carrier)) AS carrier,
        UPPER(TRIM(orig)) AS orig,
        UPPER(TRIM(dest)) AS dest,
        CAST(launch_period AS VARCHAR) AS launch_period
        ,
        CASE
          WHEN regexp_matches(launch_period, '^[0-9]{{4}}Q[1-4]$') THEN
            CAST(SUBSTR(launch_period, 1, 4) AS INTEGER) * 4
            + CAST(SUBSTR(launch_period, 6, 1) AS INTEGER) - 1
          ELSE NULL
        END AS launch_period_id
      FROM parquet_scan('{launches_literal}')
    ),
    facts AS (
      SELECT
        UPPER(TRIM(carrier)) AS carrier,
        UPPER(TRIM(orig)) AS orig,
        UPPER(TRIM(dest)) AS dest,
        CAST(year AS INTEGER) AS year,
        CAST(period_id AS INTEGER) AS period_id,
        CAST(pax AS DOUBLE) AS pax,
        CAST(seats AS DOUBLE) AS seats,
        CAST(departures AS DOUBLE) AS departures,
        CAST(lf AS DOUBLE) AS lf
      FROM parquet_scan('{facts_literal}')
      WHERE carrier_in_scope
        AND in_scope_transatlantic
    ),
    carrier_year_lf AS (
      SELECT
        carrier,
        year,
        median(lf) AS carrier_year_median_lf
      FROM facts
      WHERE lf IS NOT NULL
      GROUP BY 1,2
    ),
    series AS (
      SELECT
        l.carrier,
        l.orig,
        l.dest,
        l.launch_period_id,
        l.launch_period,
        CAST(l.launch_period_id // 4 AS INTEGER) AS launch_year,
        t.period_id
      FROM launches l
      CROSS JOIN generate_series(l.launch_period_id + 1, l.launch_period_id + 6) AS t(period_id)
      WHERE l.launch_period_id IS NOT NULL
    ),
    joined AS (
      SELECT
        s.carrier,
        s.orig,
        s.dest,
        s.launch_period_id,
        s.launch_period,
        s.launch_year,
        s.period_id,
        s.period_id - s.launch_period_id AS period_offset,
        f.pax,
        f.seats,
        f.departures,
        f.lf,
        CASE
          WHEN f.period_id IS NULL THEN 0
          ELSE 1
        END AS has_fact,
        CASE
          WHEN COALESCE(f.departures, 0) >= {min_dep}
           AND COALESCE(f.pax, 0) >= {min_pax}
            THEN 1
          ELSE 0
        END AS exists
      FROM series s
      LEFT JOIN facts f
        ON f.carrier = s.carrier
       AND f.orig = s.orig
       AND f.dest = s.dest
       AND f.period_id = s.period_id
    ),
    aggregated AS (
      SELECT
        carrier,
        orig,
        dest,
        launch_period_id,
        launch_period,
        launch_year,
        SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN COALESCE(seats, 0) ELSE 0 END)
          AS sum_seats_h2,
        SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN COALESCE(departures, 0) ELSE 0 END)
          AS sum_dep_h2,
        SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN COALESCE(pax, 0) ELSE 0 END)
          AS sum_pax_h2,
        SUM(CASE WHEN period_offset BETWEEN 1 AND 2 THEN exists ELSE 0 END) AS exists_q1_2,
        SUM(CASE WHEN period_offset BETWEEN 3 AND 6 THEN exists ELSE 0 END) AS exists_q3_6,
        SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN has_fact ELSE 0 END)
          AS h2_quarters_present,
        SUM(CASE WHEN period_offset BETWEEN 3 AND 6 AND lf IS NOT NULL THEN 1 ELSE 0 END)
          AS lf_q3_6_quarters_present,
        CASE
          WHEN MAX(CASE WHEN period_offset IN (5, 6) THEN exists ELSE 0 END) >= 1
            THEN TRUE
          ELSE FALSE
        END AS survive_h2,
        SUM(CASE WHEN period_offset BETWEEN 1 AND 2 THEN COALESCE(departures, 0) ELSE 0 END)
          / 2.0 AS avg_dep_q1_2,
        SUM(CASE WHEN period_offset BETWEEN 3 AND 6 THEN COALESCE(departures, 0) ELSE 0 END)
          / 4.0 AS avg_dep_q3_6,
        AVG(CASE WHEN period_offset BETWEEN 3 AND 6 THEN lf ELSE NULL END) AS avg_lf_q3_6
      FROM joined
      GROUP BY 1,2,3,4,5,6
    ),
    final AS (
      SELECT
        a.*,
        CASE
          WHEN a.avg_dep_q1_2 > 0 THEN a.avg_dep_q3_6 / a.avg_dep_q1_2 - 1
          ELSE NULL
        END AS dep_growth,
        CASE
          WHEN a.h2_quarters_present >= {label_ok_h2_min} THEN TRUE
          ELSE FALSE
        END AS h2_coverage_ok,
        CASE
          WHEN a.lf_q3_6_quarters_present >= {label_ok_lf_min} THEN TRUE
          ELSE FALSE
        END AS lf_quality_ok,
        CASE
          WHEN a.h2_quarters_present >= {label_ok_h2_min}
           AND a.lf_q3_6_quarters_present >= {label_ok_lf_min}
            THEN TRUE
          ELSE FALSE
        END AS label_ok,
        CASE
          WHEN a.h2_quarters_present >= {label_tier_a_h2}
           AND a.lf_q3_6_quarters_present >= {label_tier_a_lf}
            THEN 'A'
          WHEN a.h2_quarters_present >= {label_ok_h2_min}
           AND a.lf_q3_6_quarters_present >= {label_ok_lf_min}
            THEN 'B'
          ELSE 'C'
        END AS label_tier,
        c.carrier_year_median_lf,
        CASE
          WHEN a.survive_h2
           AND a.avg_lf_q3_6 IS NOT NULL
           AND c.carrier_year_median_lf IS NOT NULL
           AND a.avg_lf_q3_6 >= c.carrier_year_median_lf
            THEN TRUE
          ELSE FALSE
        END AS success_h2
      FROM aggregated a
      LEFT JOIN carrier_year_lf c
        ON c.carrier = a.carrier
       AND c.year = a.launch_year
    )
    SELECT
      carrier,
      orig,
      dest,
      launch_period_id,
      launch_period,
      launch_year,
      survive_h2,
      exists_q1_2,
      exists_q3_6,
      h2_quarters_present,
      h2_coverage_ok,
      lf_q3_6_quarters_present,
      lf_quality_ok,
      label_ok,
      label_tier,
      sum_seats_h2,
      sum_dep_h2,
      sum_pax_h2,
      avg_dep_q1_2,
      avg_dep_q3_6,
      dep_growth,
      avg_lf_q3_6,
      carrier_year_median_lf,
      success_h2,
      '{config_hash_literal}' AS config_hash,
      '{config_version_literal}' AS config_version
    FROM final
    ORDER BY launch_period_id, carrier, orig, dest
    """.strip()

    con.execute("CREATE OR REPLACE TEMP TABLE route_outcomes AS " + query)


def _debug_route(
    con: duckdb.DuckDBPyConnection,
    *,
    facts_path: Path,
    launches_path: Path,
    debug_route: str,
    min_dep: int,
    min_pax: int,
) -> None:
    parts = [part.strip() for part in debug_route.split(",")]
    if len(parts) != 4:
        raise SystemExit("Debug route must be carrier,orig,dest,launch_period (e.g., DL,JFK,CDG,2022Q2).")
    carrier, orig, dest, launch_period = parts
    carrier = carrier.upper()
    orig = orig.upper()
    dest = dest.upper()

    launches_literal = str(launches_path).replace("'", "''")
    facts_literal = str(facts_path).replace("'", "''")

    launch_row = con.execute(
        f"""
        SELECT
          UPPER(TRIM(carrier)) AS carrier,
          UPPER(TRIM(orig)) AS orig,
          UPPER(TRIM(dest)) AS dest,
          CAST(launch_period AS VARCHAR) AS launch_period,
          CASE
            WHEN regexp_matches(launch_period, '^[0-9]{{4}}Q[1-4]$') THEN
              CAST(SUBSTR(launch_period, 1, 4) AS INTEGER) * 4
              + CAST(SUBSTR(launch_period, 6, 1) AS INTEGER) - 1
            ELSE NULL
          END AS launch_period_id
        FROM parquet_scan('{launches_literal}')
        WHERE UPPER(TRIM(carrier)) = ?
          AND UPPER(TRIM(orig)) = ?
          AND UPPER(TRIM(dest)) = ?
          AND launch_period = ?
        """.strip(),
        [carrier, orig, dest, launch_period],
    ).fetchone()

    if not launch_row:
        print(f"No launch found for {carrier},{orig},{dest},{launch_period}.")
        return

    if launch_row[4] is None:
        print(f"Launch period {launch_period} is not in YYYYQn format.")
        return
    launch_period_id = int(launch_row[4])
    launch_year = launch_period_id // 4

    median_lf = con.execute(
        f"""
        SELECT median(lf)
        FROM parquet_scan('{facts_literal}')
        WHERE carrier_in_scope
          AND in_scope_transatlantic
          AND UPPER(TRIM(carrier)) = ?
          AND CAST(year AS INTEGER) = ?
          AND lf IS NOT NULL
        """.strip(),
        [carrier, launch_year],
    ).fetchone()[0]

    rows = con.execute(
        f"""
        WITH series AS (
          SELECT * FROM generate_series({launch_period_id - 2}, {launch_period_id + 8})
            AS t(period_id)
        ),
        facts AS (
          SELECT
            CAST(period_id AS INTEGER) AS period_id,
            CAST(pax AS DOUBLE) AS pax,
            CAST(seats AS DOUBLE) AS seats,
            CAST(departures AS DOUBLE) AS departures,
            CAST(lf AS DOUBLE) AS lf
          FROM parquet_scan('{facts_literal}')
          WHERE carrier_in_scope
            AND in_scope_transatlantic
            AND UPPER(TRIM(carrier)) = '{carrier}'
            AND UPPER(TRIM(orig)) = '{orig}'
            AND UPPER(TRIM(dest)) = '{dest}'
        )
        SELECT
          s.period_id,
          CAST(s.period_id // 4 AS INTEGER) AS year,
          CAST((s.period_id % 4) + 1 AS INTEGER) AS quarter,
          COALESCE(f.pax, 0) AS pax,
          COALESCE(f.seats, 0) AS seats,
          COALESCE(f.departures, 0) AS departures,
          f.lf AS lf,
          CASE
            WHEN COALESCE(f.departures, 0) >= {min_dep}
             AND COALESCE(f.pax, 0) >= {min_pax}
              THEN 1
            ELSE 0
          END AS exists
        FROM series s
        LEFT JOIN facts f
          ON f.period_id = s.period_id
        ORDER BY s.period_id
        """.strip()
    ).fetchall()

    print(f"Debug route: {carrier} {orig}-{dest} launch={launch_period} (period_id={launch_period_id})")
    if median_lf is None:
        print("Baseline carrier-year median LF: NULL")
    else:
        print(f"Baseline carrier-year median LF: {median_lf:.3f}")
    print("period,year,quarter,pax,seats,departures,lf,exists")
    exists_l5_l6 = 0
    for period_id, year, quarter, pax, seats, departures, lf, exists in rows:
        if period_id in (launch_period_id + 5, launch_period_id + 6):
            exists_l5_l6 = max(exists_l5_l6, int(exists))
        lf_label = "" if lf is None else f"{lf:.3f}"
        print(
            f"{period_id},{year}Q{quarter},{year},{quarter},"
            f"{pax:g},{seats:g},{departures:g},{lf_label},{exists}"
        )
    print(f"survive_h2 (exists in L+5/L+6): {bool(exists_l5_l6)}")


def cmd_outcomes(args: argparse.Namespace) -> int:
    """Build route outcomes table."""
    facts_path = Path(args.facts)
    launches_path = Path(args.launches)
    out_parquet = Path(args.out_parquet)
    out_csv = Path(args.out_csv)

    config_hash = "none"
    config_version = "unknown"
    if args.config:
        config_path = Path(args.config)
        if not config_path.exists():
            raise SystemExit(f"Missing config: {config_path}")
        config_data, config_hash, config_version = _load_config(config_path)
        args.min_dep = _get_int(config_data, "min_dep", args.min_dep)
        args.min_pax = _get_int(config_data, "min_pax", args.min_pax)
        args.label_ok_h2_min = _get_int(config_data, "label_ok_h2_min", args.label_ok_h2_min)
        args.label_ok_lf_min = _get_int(config_data, "label_ok_lf_min", args.label_ok_lf_min)
        args.label_tier_a_h2 = _get_int(config_data, "label_tier_a_h2", args.label_tier_a_h2)
        args.label_tier_a_lf = _get_int(config_data, "label_tier_a_lf", args.label_tier_a_lf)
    else:
        config_payload = {
            "min_dep": args.min_dep,
            "min_pax": args.min_pax,
            "label_ok_h2_min": args.label_ok_h2_min,
            "label_ok_lf_min": args.label_ok_lf_min,
            "label_tier_a_h2": args.label_tier_a_h2,
            "label_tier_a_lf": args.label_tier_a_lf,
        }
        config_hash = hashlib.sha256(
            json.dumps(config_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]
        config_version = "manual"

    if not facts_path.exists():
        raise SystemExit(f"Missing input: {facts_path}")
    if not launches_path.exists():
        raise SystemExit(f"Missing input: {launches_path}")

    if not args.overwrite:
        if out_parquet.exists():
            raise SystemExit("Output parquet already exists. Re-run with --overwrite to replace it.")
        if out_csv.exists():
            raise SystemExit("Output CSV already exists. Re-run with --overwrite to replace it.")

    if args.overwrite:
        if out_parquet.exists():
            out_parquet.unlink()
        if out_csv.exists():
            out_csv.unlink()

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    _build_outcomes_table(
        con,
        facts_path=facts_path,
        launches_path=launches_path,
        min_dep=args.min_dep,
        min_pax=args.min_pax,
        label_ok_h2_min=args.label_ok_h2_min,
        label_ok_lf_min=args.label_ok_lf_min,
        label_tier_a_h2=args.label_tier_a_h2,
        label_tier_a_lf=args.label_tier_a_lf,
        config_hash=config_hash,
        config_version=config_version,
    )

    count = int(con.execute("SELECT COUNT(*) FROM route_outcomes").fetchone()[0])
    con.execute("COPY route_outcomes TO ? (FORMAT PARQUET)", [str(out_parquet)])
    con.execute("COPY route_outcomes TO ? (FORMAT CSV, HEADER TRUE)", [str(out_csv)])

    print(f"Wrote {out_parquet} ({count:,} rows)")
    print(f"Wrote {out_csv}")

    if args.debug_route:
        _debug_route(
            con,
            facts_path=facts_path,
            launches_path=launches_path,
            debug_route=args.debug_route,
            min_dep=args.min_dep,
            min_pax=args.min_pax,
        )

    return 0


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Consolidated route data building scripts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # facts subcommand
    p_facts = subparsers.add_parser("facts", help="Build canonical route-quarter facts table.")
    p_facts.add_argument(
        "--t100-int",
        default="OUT/data/processed/t100_int_min.parquet",
        help="International T100 minimal parquet.",
    )
    p_facts.add_argument(
        "--airport-region",
        default="IN/Information/airport_region.csv",
        help="Airport region lookup (CSV with airport,region).",
    )
    p_facts.add_argument(
        "--airports-json",
        dest="airports_json",
        default="IN/Information/airports.json",
        help="Fallback airports JSON for region mapping.",
    )
    p_facts.add_argument(
        "--airport-allowlist",
        dest="airport_allowlist",
        default="IN/Information/airport_allowlist.csv",
        help="Optional airport allowlist CSV (airport,allow or airport_type).",
    )
    p_facts.add_argument(
        "--carrier-scope",
        dest="carrier_scope",
        default="IN/Information/carrier_scope.csv",
        help="Optional carrier scope CSV (carrier,scope).",
    )
    p_facts.add_argument(
        "--out-parquet",
        default="OUT/data/processed/route_quarter_facts.parquet",
        help="Output Parquet path.",
    )
    p_facts.add_argument(
        "--out-csv",
        default="OUT/outputs/tables/route_quarter_facts.csv",
        help="Output CSV path.",
    )
    p_facts.add_argument("--no-csv", action="store_true", help="Skip CSV output.")
    p_facts.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    p_facts.set_defaults(func=cmd_facts)

    # launches subcommand
    p_launches = subparsers.add_parser("launches", help="Detect new transatlantic route launches.")
    p_launches.add_argument(
        "--t100-int",
        default="OUT/data/processed/route_quarter_facts.parquet",
        help="Route-quarter facts parquet (canonical).",
    )
    p_launches.add_argument(
        "--out-csv",
        default="OUT/outputs/tables/route_launch_events.csv",
        help="Output CSV path.",
    )
    p_launches.add_argument(
        "--out-parquet",
        default="OUT/data/processed/route_launch_events.parquet",
        help="Output Parquet path.",
    )
    p_launches.add_argument("--min-dep", type=int, default=12, help="Minimum departures per quarter.")
    p_launches.add_argument("--min-pax", type=int, default=1000, help="Minimum passengers per quarter.")
    p_launches.add_argument("--lookback", type=int, default=8, help="Lookback window in quarters.")
    p_launches.add_argument("--persistence", type=int, default=1, help="Forward persistence in quarters.")
    p_launches.add_argument(
        "--restart-lookback",
        type=int,
        default=32,
        help="Historical window (quarters) to flag restarts.",
    )
    p_launches.add_argument("--carrier", help="Optional carrier filter (e.g., LH).")
    p_launches.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    p_launches.set_defaults(func=cmd_launches)

    # outcomes subcommand
    p_outcomes = subparsers.add_parser("outcomes", help="Build route outcomes table with success labels.")
    p_outcomes.add_argument(
        "--facts",
        default="OUT/data/processed/route_quarter_facts.parquet",
        help="Route-quarter facts parquet.",
    )
    p_outcomes.add_argument(
        "--launches",
        default="OUT/data/processed/route_launch_events.parquet",
        help="Route launch events parquet.",
    )
    p_outcomes.add_argument(
        "--out-parquet",
        default="OUT/data/processed/route_outcomes.parquet",
        help="Output Parquet path.",
    )
    p_outcomes.add_argument(
        "--out-csv",
        default="OUT/outputs/tables/route_outcomes.csv",
        help="Output CSV path.",
    )
    p_outcomes.add_argument("--min-dep", type=int, default=12, help="Minimum departures per quarter.")
    p_outcomes.add_argument("--min-pax", type=int, default=1000, help="Minimum passengers per quarter.")
    p_outcomes.add_argument(
        "--label-ok-h2-min",
        type=int,
        default=DEFAULT_LABEL_OK_H2_MIN,
        help="Minimum H2 quarters for label_ok.",
    )
    p_outcomes.add_argument(
        "--label-ok-lf-min",
        type=int,
        default=DEFAULT_LABEL_OK_LF_MIN,
        help="Minimum LF quarters (Q3-Q6) for label_ok.",
    )
    p_outcomes.add_argument(
        "--label-tier-a-h2",
        type=int,
        default=DEFAULT_LABEL_TIER_A_H2,
        help="Minimum H2 quarters for tier A.",
    )
    p_outcomes.add_argument(
        "--label-tier-a-lf",
        type=int,
        default=DEFAULT_LABEL_TIER_A_LF,
        help="Minimum LF quarters (Q3-Q6) for tier A.",
    )
    p_outcomes.add_argument(
        "--config",
        help="Optional JSON config file with thresholds.",
    )
    p_outcomes.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    p_outcomes.add_argument(
        "--debug-route",
        help="Print per-quarter series for carrier,orig,dest,launch_period (e.g., DL,JFK,CDG,2022Q2).",
    )
    p_outcomes.set_defaults(func=cmd_outcomes)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
